import logging
from types import SimpleNamespace

import torch
import pytest
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
from kvpress.presses.kvzip_press import KVzipPress
import query_scores as qs
from packed import as_cache,as_tuple


class Tok:
    def encode(self,txt,*args,return_tensors="pt",**kwargs):
        return torch.tensor([[30+(ord(c)%50) for c in txt[:11]]])


@pytest.mark.parametrize("cls,cfg",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@pytest.mark.parametrize("prefix_n,chunk",[(3,97),(6,39)])
@torch.inference_mode()
def test_tiled_replay_equivalent(cls,cfg,prefix_n,chunk):
    torch.manual_seed(79)
    torch.set_num_threads(2)
    model=cls(cfg(vocab_size=111,hidden_size=64,intermediate_size=144,num_attention_heads=4,
                  num_key_value_heads=2,num_hidden_layers=2,head_dim=16,attn_implementation="sdpa")).eval()
    ids=torch.randint(2,100,(1,87))
    kv=as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values)
    tok=Tok()
    grams=qs.base_grams(model)
    p=KVzipPress(compression_ratio=.95,kvzip_plus_normalization=True,chunk_size=chunk)
    p.prefix_length=prefix_n
    suffix=[61,62]
    p._suffix_ids=torch.LongTensor([suffix])
    p._context_ids=ids
    p._cache=as_cache(kv)
    p.compress_post=lambda model:None
    p._perform_kvzip_compression(model,tok)
    out=qs.reconstruct(model,tok,ids,ids[0,:prefix_n].tolist(),suffix,kv,grams,chunk,17)
    torch.testing.assert_close(out,p.score_val[:,0],atol=2e-7,rtol=1e-5)
    for i,b in enumerate(model.model.layers):
        v=kv[i][1]
        w=p._compute_value_output_norm(b.self_attn,v)
        torch.testing.assert_close(w[0],qs.norms(grams[i],v[0]),atol=1e-6,rtol=1e-5)
    q,aug=qs.gather(model,kv,SimpleNamespace(num_restore_tokens=8),grams,list(range(1,9)))
    assert q.shape==(2,2,87) and aug[0][0].size(2)==95 and (q>0).all()
    assert all(k.shape[2]==87 for k,v in kv)
    assert not any(layer.self_attn._forward_hooks for layer in model.model.layers)

