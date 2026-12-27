import torch
import pytest
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
import cpu_decode as c
from packed import as_cache
from packed import as_tuple


@pytest.mark.parametrize("cls,cfg",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@torch.inference_mode()
def test_cpu_matches_independent_hf(cls,cfg):
    torch.manual_seed(34)
    torch.set_num_threads(2)
    model=cls(cfg(vocab_size=111,hidden_size=64,intermediate_size=96,num_attention_heads=4,
                  num_key_value_heads=2,num_hidden_layers=3,head_dim=16,attn_implementation="sdpa")).eval()
    inputs=torch.randint(2,100,(1,37))
    kv=as_tuple(model.model(input_ids=inputs,use_cache=True).past_key_values)
    dense=torch.stack([torch.stack((k[0],v[0]),dim=-2) for k,v in kv])
    stores=[]
    past=[]
    lengths=[37,18,7,4,3]
    for n in lengths:
        ix=torch.randperm(37)[:n].sort().values
        rows=dense[:,:,ix]
        stores.append(c.Store(rows.reshape(-1,2,16),torch.full((3,2),n),37))
        past.append(as_cache(tuple((k[:,:,ix],v[:,:,ix]) for k,v in kv)))
    pk=c.CPUDecode(stores,9)
    for length in (5,1,2,1):
        start=37+pk.at
        ids=torch.randint(1,100,(len(lengths),length))
        pos=torch.arange(start,start+length)
        out=pk.forward(model,ids)
        logits=[]
        for i,state in enumerate(past):
            logits.append(model(input_ids=ids[i:i+1],past_key_values=state,position_ids=pos[None,:],
                                 use_cache=True).logits[0,-1])
        torch.testing.assert_close(out,torch.stack(logits),rtol=1e-4,atol=5e-6)
    with pytest.raises(ValueError):pk.forward(model,ids)


@torch.inference_mode()
def test_cpu_per_head_prefix_and_no_future():
    torch.manual_seed(57)
    l,h,d=3,2,16
    counts=torch.tensor([[4,15],[2,3],[6,9]])
    x=c.Store(torch.randn(int(counts.sum()),2,d),counts,21)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=111,hidden_size=64,intermediate_size=144,
                  num_attention_heads=4,num_key_value_heads=h,num_hidden_layers=l,head_dim=d,
                  attn_implementation="sdpa")).eval()
    tokens=torch.tensor([[2,3,5,6,1,9]])
    ref=c.CPUDecode([x],6).forward(model,tokens)
    eq=c.CPUDecode([x],6)
    for s in range(6):one=eq.forward(model,tokens[:,s:s+1])
    torch.testing.assert_close(one,ref,rtol=1e-4,atol=5e-6)


@torch.inference_mode()
def test_free_to_forced_matched_history():
    from types import SimpleNamespace
    torch.manual_seed(440)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=111,hidden_size=64,intermediate_size=144,
                  num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,head_dim=16,
                  eos_token_id=109,attn_implementation="sdpa")).eval()
    tok=SimpleNamespace(eos_token_id=109,decode=lambda v,**kw:str(v))
    full=c.Store(torch.randn(40,2,16),torch.full((2,2),10),10)
    other=c.Store(torch.randn(23,2,16),torch.tensor([[7,6],[8,2]]),10)
    pk=c.CPUDecode([full,other,other],13)
    q=[2,3,6,9]
    answers,_=c.generate(model,tok,pk,q,9)
    pk.at=0
    ids=answers[0][1]
    stats=c.prefix_compare(model,pk,q,ids,[0,1,1],block=2)
    assert stats.shape==(3,len(ids),4)
    assert stats[0,:,3].min()==1 and stats[:, :,1].max()==0 and stats[1,:,0].min()>0
    torch.testing.assert_close(stats[1],stats[2])

