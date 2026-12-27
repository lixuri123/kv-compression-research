import pytest
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
import relay_trial as t
from relay_report import decomposition
import relay_masks as r
from cpu_decode import Store,CPUDecode


def test_attribution():
    v={arm:0. for arm in r.ARMS}
    for i,arm in enumerate(r.CUBE):
        v[arm]=1.+sum(float(bool(i&(1<<j)))*(j+1) for j in range(3))
    d=decomposition(v)
    assert d["gain"]==6 and d["joint"]==0
    assert d["phi_record"]==pytest.approx(1)
    assert d["phi_flank"]==pytest.approx(2)
    assert d["phi_far"]==pytest.approx(3)
    v["large"]+=3
    d=decomposition(v)
    assert d["joint"]==3 and d["phi_record"]==pytest.approx(2)


def test_labels_and_subset():
    class Tokenizer:
        def decode(self,q,**kwargs):
            return "".join(["","A ","345","678,","again ","345","678"][i] for i in q)
    ids=list(range(1,7))+[0]
    mask=t.targets(Tokenizer(),ids,"A 345678,again 345678",["345678","7654321"])
    assert mask.tolist()==[0,1,1,0,0,0,0]
    with pytest.raises(ValueError):t.subjects([4])
    assert len(t.subjects([0,2]))==16


@torch.inference_mode()
def test_readout_prediction_matches_free_input():
    torch.manual_seed(6112)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=53,hidden_size=32,num_attention_heads=4,head_dim=8,
             num_hidden_layers=2,num_key_value_heads=2,intermediate_size=56)).eval()
    prompt=[1,2,3,11];ids=[6,13,48,20,9];marks=np.array([0,0,1,1,2])
    states=[Store(torch.randn(4*n,2,8),torch.full((2,2),n),12) for n in (12,4,9)]
    vals,ix=t.diagnostic(model,states,prompt,ids,marks,2)
    assert ix.tolist()==[0,2,3,4] and vals.shape==(3,4,4)
    ref=CPUDecode(states,17)
    for j,v in enumerate(ids):
        cur=torch.tensor([prompt if j==0 else [ids[j-1]]]).expand(3,-1)
        out=ref.forward(model,cur).log_softmax(-1)
        if j not in ix:continue
        target=out[:,v]
        kl=(out[:1].exp()*(out[:1]-out)).sum(1)
        top=(out.argmax(-1)==v).float()
        gap=target-out[:,torch.arange(53)!=v].max(1).values
        expected=torch.stack((-target,kl,top,gap),-1)
        np.testing.assert_allclose(vals[:,ix.tolist().index(j)],expected.numpy(),atol=1.e-5,rtol=1.e-6)

