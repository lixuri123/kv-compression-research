"""CPU regressions for shared probes and score archives."""
import time
import torch
import pytest
import scoring, attic
from packed import as_tuple
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
from rank_store import save_scores,load_scores


class Dummy:
    def encode(self, s, **kw):
        return [10+ord(c)%120 for c in s[:10]]

    def decode(self, ids, **kw):
        return '\n' if ids[0]%4==0 else 'word'


@pytest.mark.parametrize("cls,cfg", [(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@pytest.mark.parametrize("dtype", [torch.float32,torch.bfloat16])
@torch.no_grad()
def test_reuse_matches_single(monkeypatch,cls,cfg,dtype):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    monkeypatch.setattr(scoring,"tensor",lambda x:torch.tensor(x,dtype=torch.long))
    monkeypatch.setattr(scoring,"clock",time.monotonic)
    monkeypatch.setattr(attic,"CHUNK_SIZE",64)
    model=cls(cfg(vocab_size=144,hidden_size=64,intermediate_size=128,num_attention_heads=4,
                  num_key_value_heads=2,num_hidden_layers=3,head_dim=16,attn_implementation="sdpa")).to(dtype=dtype).eval()
    ids=torch.randint(1,130,(1,144))
    p=3
    prefix,doc=ids[0,:p].tolist(),ids[0,p:].tolist()
    kv=as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values)
    before=[(k.clone(),v.clone()) for k,v in kv]
    ratios=[.05,.03,.1,.2,.2001]
    tok=Dummy()
    args=model,tok,doc,kv,prefix,[20,8]
    qa=[38,73,11]
    times={}
    scores=scoring.attic_scores(*args,ratios,qa,timing=times)
    for r in ratios:
        ref=scoring.attic_scores(*args,[r],qa)[r]
        torch.testing.assert_close(scores[r],ref,rtol=0,atol=0)
        assert times[r]>0
    assert scores[.2] is scores[.2001]
    assert not any(block.self_attn._forward_hooks for block in model.model.layers)
    assert all(torch.equal(k,s) and torch.equal(v,t) for (k,v),(s,t) in zip(kv,before))


def test_store(tmp_path):
    p=[3,2]
    doc=[2,6,8,4]
    scores=torch.randn(4,2,6,dtype=torch.bfloat16)
    path=save_scores(tmp_path/'masks'/'test.npz','M',p,doc,[('attic',.05,None,scores,6,0.)])
    assert torch.equal(load_scores(path,'M',p,doc)['attic'],scores)
    with pytest.raises(ValueError):
        load_scores(path,'M',p,doc[::-1])

