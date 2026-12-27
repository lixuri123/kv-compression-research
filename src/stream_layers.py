"""FP32 layer-at-a-time materialization for one-pass CPU diagnostics on saved prefixes.

A single pass over a known trajectory needs each transformer layer only once.
Use original read-only safetensors and cast each tensor exactly as in the full
FP32 loader. No training, no model conversion on disk, no approximation.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import safe_open
from transformers import AutoConfig,AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRMSNorm,LlamaRotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer,Qwen3RMSNorm,Qwen3RotaryEmbedding

STRUCT={"llama":(LlamaDecoderLayer,LlamaRMSNorm,LlamaRotaryEmbedding),
        "qwen3":(Qwen3DecoderLayer,Qwen3RMSNorm,Qwen3RotaryEmbedding)}


class Layers:
    def __init__(self,root,config):
        self.root=Path(root)
        self.config=config
        self.map=json.loads((self.root/"model.safetensors.index.json").read_text())["weight_map"]
        readers={}
        for name in set(self.map.values()):
            if Path(name).name!=name or not name.endswith(".safetensors"):raise ValueError("invalid shard")
            readers[name]=safe_open(str(self.root/name),framework="pt",device="cpu")
        self.weights={k:readers[f].get_tensor(k) for k,f in self.map.items()}
        if not all(x.dtype in (torch.float32,torch.bfloat16) for x in self.weights.values()):
            raise TypeError("unsupported dtype")
        if config.tie_word_embeddings or config.model_type not in STRUCT:
            raise ValueError("only registered models")
        self.cls=STRUCT[config.model_type][0]
        self.groups=[]
        rest=set(self.map)-{"model.embed_tokens.weight","model.norm.weight","lm_head.weight"}
        for i in range(config.num_hidden_layers):
            prefix=f"model.layers.{i}."
            group=sorted(k for k in rest if k.startswith(prefix))
            rest.difference_update(group)
            self.groups.append([k[len(prefix):] for k in group])
        if rest:raise ValueError("unexpected weights")

    def __len__(self):return len(self.groups)

    def __iter__(self):
        for i,keys in enumerate(self.groups):
            with torch.device("meta"):
                layer=self.cls(self.config,i)
            params={k:self.weights[f"model.layers.{i}."+k].float() for k in keys}
            layer.load_state_dict(params,strict=True,assign=True)
            layer.requires_grad_(False).eval()
            yield layer
            del params,layer

    def embed(self,ids):
        return torch.nn.functional.embedding(ids,self.weights["model.embed_tokens.weight"]).float()


@torch.inference_mode()
def load(root):
    cfg=AutoConfig.from_pretrained(root,local_files_only=True)
    cfg._attn_implementation="sdpa"
    weights=Layers(root,cfg)
    _,normal,rotary=STRUCT[cfg.model_type]
    norm=normal(cfg.hidden_size,eps=cfg.rms_norm_eps).eval()
    norm.load_state_dict({"weight":weights.weights["model.norm.weight"].float()},strict=True,assign=True)
    head=weights.weights["lm_head.weight"].float()
    rope=rotary(cfg,device=torch.device("cpu")).eval()
    inner=SimpleNamespace(layers=weights,embed_tokens=weights.embed,rotary_emb=rope,norm=norm)
    return SimpleNamespace(config=cfg,model=inner,lm_head=lambda z:torch.nn.functional.linear(z,head))

