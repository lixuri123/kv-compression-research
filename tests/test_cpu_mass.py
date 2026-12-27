from types import SimpleNamespace
import numpy as np
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
import cpu_mass as c
import cpu_decode as d
from mass_plan import ARMS,BUDGETS,TRACE,FREE
from candidates import select


def test_registered_selection_no_budget_change():
    torch.manual_seed(204)
    n=432
    x=dict(rows=torch.randn(4,2,n+8,2,128).bfloat16(),kvzip=torch.rand(4,2,n))
    states,packed=c.make_stores(x)
    masks=torch.from_numpy(np.unpackbits(packed,axis=-1,count=n+8,bitorder="little")).bool()
    for i,a in enumerate(ARMS):
        m=masks[BUDGETS.index(a.keep)]
        assert torch.equal(select(x["kvzip"],8*(round(a.keep*n)-8*(a.keep<1))),m[:,:,:n])
        assert torch.equal(x["rows"][m],states[i].rows)
        assert int(states[i].counts.sum())==8*round(a.keep*n)


@torch.inference_mode()
def test_independent_answer_and_shadow():
    torch.manual_seed(29)
    l,h=2,2
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=300,hidden_size=64,intermediate_size=112,
                     num_attention_heads=4,num_key_value_heads=h,num_hidden_layers=l,
                     head_dim=16,attn_implementation="sdpa",eos_token_id=299)).eval()
    rng=[torch.full((2,2),28),torch.tensor([[15,4],[7,9]]),torch.tensor([[6,11],[5,6]])]
    tok=SimpleNamespace(eos_token_id=299,decode=lambda seq,**kw:str(seq))
    budgets={r:d.Store(torch.randn(int(n.sum()),2,16),n,28+8*(r<1)) for r,n in zip(BUDGETS,rng)}
    inputs=[budgets[a.keep] for a in ARMS]
    q=[9,34,7,2]
    ref=d.CPUDecode([inputs[0]],10).forward(model,torch.tensor([q]))
    outputs,trace=c.emit(model,tok,d.CPUDecode(inputs,10),q,6,ref[0])
    base,_=d.generate(model,tok,d.CPUDecode([inputs[i] for i in [0,4,8]],10),q,6)
    assert [r["arm_index"] for r in outputs]==FREE
    assert [outputs[j]["pred"] for j in [0,4,8]]==[u[0] for u in base]
    assert (trace["tokens"][TRACE]==trace["tokens"][:1]).all()
    assert trace["checks"][:,0].sum()==len(ARMS)*h*l
    assert trace["checks"][:,1:].max()<1e-5
    assert (trace["mass"].sum(-1)<=1+1e-6).all()


def test_teacher_duplicates_count_once():
    logits=torch.randn(len(ARMS),99)
    prefix=torch.tensor([[10,11,10,2]]*len(ARMS))
    r=c.teacher(logits,logits.argmax(1),prefix)
    expected=logits[TRACE].softmax(-1)[:,[2,10,11]].sum(-1)
    torch.testing.assert_close(r[:,2],expected)
    assert r[0,1]==0
