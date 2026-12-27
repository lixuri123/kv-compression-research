"""Local RestoreKV+ restore pass. Scoring, eviction and query positions belong to the caller."""

from dataclasses import dataclass
from pathlib import Path
from weakref import ref

import torch
from safetensors.torch import load_file
from transformers import DynamicCache


_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "restore_weights"
_ADAPTER = "restorekv_plus"
_SPECS = {
    "Qwen3-8B": ("qwen3", 36, 12288),
    "Llama-3.1-8B-Instruct": ("llama", 32, 14336),
}


@dataclass(frozen=True)
class Restore:
    model_ref: ref
    model_name: str
    embeddings: torch.Tensor

    @property
    def num_restore_tokens(self):
        return self.embeddings.shape[0]


@torch.inference_mode(False)
def prepare(model, model_name) -> Restore:
    """Attach the local plus adapter once to a dedicated HF inference model, then disable it."""
    name = Path(model_name).name.removeprefix("Meta-")
    cfg = model.config
    spec = (cfg.model_type, cfg.num_hidden_layers, cfg.intermediate_size)
    if _SPECS.get(name) != spec or (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads) != (4096, 32, 8):
        raise ValueError(f"Unsupported RestoreKV+ model or mismatched dimensions: {name}, {spec}")
    directory = _ROOT / name
    embeddings = load_file(directory / "restore_embeddings.safetensors")["restore_embeddings"]
    if embeddings.shape != (8, cfg.hidden_size):
        raise ValueError(f"Unexpected restore embedding shape: {embeddings.shape}")
    if getattr(model, "peft_config", {}):
        if getattr(model, "_restorekv_plus_source", None) != directory or set(model.peft_config) != {_ADAPTER}:
            raise ValueError("RestoreKV+ requires a dedicated base model without other adapters")
    else:
        model.load_adapter(
            str(directory),
            adapter_name=_ADAPTER,
            device_map=getattr(model, "hf_device_map", None) or {"": model.device},
            is_trainable=False,
        )
        model._restorekv_plus_source = directory
    model.disable_adapters()
    model.eval()
    return Restore(ref(model), name, embeddings.to(model.get_input_embeddings().weight))


@torch.inference_mode()
def append(model, cache: DynamicCache, restore: Restore) -> DynamicCache:
    """Append eight positions to a full, unpadded DynamicCache in place. Use after removing score hooks."""
    if restore.model_ref() is not model:
        raise ValueError("This restore handle was prepared for a different model")
    if not isinstance(cache, DynamicCache) or len(cache.layers) != model.config.num_hidden_layers:
        raise ValueError("Expected a prefilled Hugging Face DynamicCache for this model")
    start = cache.get_seq_length()
    batch_size = cache.layers[0].keys.shape[0]
    if not start or any(layer.get_seq_length() != start for layer in cache.layers):
        raise ValueError("RestoreKV+ needs a non-empty, unpruned cache of uniform length")
    positions = torch.arange(start, start + restore.num_restore_tokens, device=restore.embeddings.device)
    try:
        model.set_adapter(_ADAPTER)
        model.enable_adapters()
        model.model(
            inputs_embeds=restore.embeddings.unsqueeze(0).expand(batch_size, -1, -1),
            past_key_values=cache,
            position_ids=positions.unsqueeze(0),
            cache_position=positions,
            use_cache=True,
        )
        if any(layer.get_seq_length() != start + restore.num_restore_tokens for layer in cache.layers):
            raise RuntimeError("RestoreKV+ failed to update all cache layers")
    finally:
        model.disable_adapters()
    return cache
