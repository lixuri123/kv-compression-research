"""Batch same-length KVgrad replays of a single document with NVIDIA KVPress."""

from types import SimpleNamespace

import torch
from transformers import DynamicCache
from kvpress.presses.kvgrad_press import KVgradPress, frozen_parameters, read_only_cache


def _spans(x, offset, rows, length):
    """View each consecutive span of the same document as a separate row."""
    return x[0, :, offset : offset + rows * length].unflatten(1, (rows, length)).transpose(0, 1)


class _BatchedGrad(KVgradPress):
    def _compute_cross_attention(self, module, hidden_states, keys, kwargs):
        # The actual model saw all keys. Only KVPress's local attribution uses
        # [sinks, corresponding chunk, replay]. Original RoPE stays unchanged.
        rows, q_len = hidden_states.shape[:2]
        local = _spans(keys, self.offset, rows, self.end_idx - self.start_idx)
        reduced = torch.cat((keys[:, :, :self.start_idx], local, keys[:, :, -q_len:]), dim=2)
        return super()._compute_cross_attention(module, hidden_states, reduced, kwargs)

    def _update_scores(self, model, cache, layer_idx, captures):
        # Keep the exact NVIDIA value norm, gradient norm and max-reduction.
        super()._update_scores(model, self.value_windows, layer_idx, captures)

    def score_group(self, model, kv, offset, length, repeat):
        rows = repeat.shape[0]
        self.offset = offset
        self.start_idx = min(offset, self.n_sink)
        self.end_idx = self.start_idx + length
        shared = tuple((k.expand(rows, -1, -1, -1), v.expand(rows, -1, -1, -1)) for k, v in kv)
        cache = DynamicCache.from_legacy_cache(shared)
        self.score_val = kv[0][0].new_zeros(len(kv), rows, kv[0][0].size(1), self.end_idx)
        self.value_windows = SimpleNamespace(layers=[])
        for _, values in shared:
            local = _spans(values, offset, rows, length)
            reduced = torch.cat((values[:, :, :self.start_idx], local), dim=2)
            self.value_windows.layers.append(SimpleNamespace(values=reduced))
        with read_only_cache(cache) as readonly:
            captures = {"attn_weights": {}, "attention_outputs": {}}
            hooks = self._register_gradient_hooks(model, readonly, captures)
            try:
                # Phi is a sum over independent sequences, so no batch scaling.
                self._score_chunk(model, readonly, repeat, captures)
            finally:
                for hook in hooks:
                    hook.remove()
                captures.clear()
        return self.score_val[:, :, :, self.start_idx:].transpose(1, 2).flatten(2)


@torch.inference_mode(False)
@torch.enable_grad()
def kvgrad(model, tok, ids, kv, prefix, suffix, batch_size=4):
    """Return [layers, kv_heads, context_tokens] in original position order.

    A group only joins equal-length probes and equal sink counts. The different
    first prompt and short tail normally form their own groups. No padding.
    """
    if ids.ndim != 2 or ids.shape[0] != 1 or len(prefix) >= ids.shape[1] or batch_size < 1:
        raise ValueError("Expected one nonempty document and a positive batch size")
    if kv[0][0].shape[:3:2] != (1, ids.shape[1]):
        raise ValueError("Expected a matching, complete single-document cache")
    press = _BatchedGrad(compression_ratio=0.95, chunk_size=256)
    press._context_ids = ids
    press.prefix_length = offset = len(prefix)
    press.context_length = ids.shape[1]
    press._suffix_ids = torch.LongTensor([suffix])
    with frozen_parameters(model):
        pairs = press.prepare(model, tok)
        result = press.score_val[:, 0]
        i = 0
        while i < len(pairs):
            context, probe = pairs[i]
            length = context.shape[1]
            probes = [probe]
            i += 1
            while i < len(pairs) and len(probes) < batch_size and offset >= press.n_sink:
                next_context, next_probe = pairs[i]
                if next_context.shape != context.shape or next_probe.shape != probe.shape:
                    break
                probes.append(next_probe)
                i += 1
            end = offset + length * len(probes)
            result[:, :, offset:end] = press.score_group(model, kv, offset, length, torch.cat(probes))
            offset = end
    return result
