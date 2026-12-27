import torch
import math
import pytest
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
from packed import as_cache,as_tuple
from kvpress.presses.kvzip_press import KVzipPress
import query_scores as qs
import replay_moments as rm


class Tokenizer:
    def encode(self,txt,*args,return_tensors="pt",**kwargs):
        return torch.tensor([[30+(ord(c)%50) for c in txt[:11]]])


@pytest.mark.parametrize("cls,cfg",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@torch.inference_mode()
def test_replay_all_scores(cls,cfg):
    torch.manual_seed(440)
    model=cls(cfg(vocab_size=161,hidden_size=256,intermediate_size=320,num_attention_heads=4,
                  num_key_value_heads=2,num_hidden_layers=2,head_dim=128,attn_implementation="sdpa")).eval()
    ids=torch.randint(1,149,(1,89))
    kv=as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values)
    tok=Tokenizer()
    grams=qs.base_grams(model)
    for plus,kind in ((True,"plus"),(False,"max")):
        press=KVzipPress(compression_ratio=.95,kvzip_plus_normalization=plus,chunk_size=42)
        press.prefix_length=6
        press._suffix_ids=torch.LongTensor([[21,22]])
        press._context_ids=ids
        press._cache=as_cache(kv)
        press.compress_post=lambda model:None
        press._perform_kvzip_compression(model,tok)
        out=rm.compute(model,tok,ids,ids[0,:6].tolist(),[21,22],kv,grams,42,23)
        torch.testing.assert_close(out[kind],press.score_val[:,0],rtol=2e-5,atol=1e-6)
        assert torch.all(out["gm"]<=out["max"]) and torch.all(out["gm"]>=out["max"]/2)
        assert torch.all(out["scale"]>=.75) and torch.all(out["scale"]<=1.35)
        assert torch.all(out["fitted"]<=out["residual"]+2e-5)
        assert not any(layer.self_attn._forward_hooks for layer in model.model.layers)


def test_direct_reference_mean():
    torch.manual_seed(551)
    h,g,t,n,d=2,4,19,121,128
    q=torch.randn(h,g,t,d)
    key=torch.randn(h,n+t,d)
    hidden=torch.randn(1,t,150)
    value=torch.rand(h,g,37)
    r=rm.summarize(q,hidden,key,value,26,63,4,7)
    k=torch.cat([key[:,:4],key[:,26:63],key[:,n:]],1)
    dot=(q@k[:,None].transpose(-1,-2))/math.sqrt(d)
    dot[...,-t:].masked_fill_(torch.ones(t,t,dtype=torch.bool).triu(1),-torch.inf)
    a=dot.softmax(-1)[...,4:41]
    torch.testing.assert_close(a.amax(-2).mean(1),r["gm"])
    torch.testing.assert_close((a/hidden[0].norm(dim=-1)[None,None,:,None]).amax(-2).mul(value).mean(1),r["plusgm"])
    assert torch.all(r["balance"]>=r["plusgm"]-1e-6)


def test_ridge_formula_and_zero():
    torch.manual_seed(18)
    x=torch.randn(93,128)
    y=torch.randn_like(x)
    q=torch.randn_like(x)
    x[0]=0;y[0]=0
    z,e1,e2=rm.projection_scale(x,y,q)
    assert z[0]==1 and e1[0]==e2[0]==0
    assert torch.all(e2<=e1+1e-5)
    unit=torch.nn.functional.normalize(q)
    t=(unit*x).sum(-1)
    a=(unit*y).sum(-1)
    r=y.square().mean(-1).clamp_min(1e-16)
    def cost(f):return (t-f*a).square()+r*(f-1)**2
    for f in torch.linspace(.75,1.35,30):assert torch.all(cost(f)+1e-5>=cost(z))
