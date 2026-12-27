import math
from types import SimpleNamespace

import pytest
import torch
import numpy as np
import precision_stress as stress
import head_precision as hp
from transformers import LlamaConfig,LlamaForCausalLM
from packed import as_tuple
from cpu_replay_bank import collect
from weakref import ref


def test_read_risk_explicit_and_selection():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    lengths=torch.randint(12,46,(6,4))
    x=torch.randn(int(lengths.sum()),2,128)
    q=torch.randn(24,12,128)
    states=[(x,lengths),(x+.02*torch.randn_like(x),lengths),(x+.04*torch.randn_like(x),lengths)]
    risk=hp.source_read_risk(q,states)
    parts=[s[0].split(lengths.flatten().tolist()) for s in states]
    for i in range(24):
        outputs=[]
        for batch in parts:
            a=batch[i][:-8]
            s=q[i]@a[:,0].T/math.sqrt(128)
            outputs.append(s.softmax(1)@a[:,1])
        for j in range(2):
            tmp=(outputs[j+1]-outputs[0]).square().mean()/outputs[0].square().mean()
            torch.testing.assert_close(tmp,risk[i,j],atol=2e-7,rtol=1e-5)
    learned,ctrl=hp.orient(risk,lengths.shape)
    assert torch.equal(learned.int().sum(-1),ctrl.int().sum(-1))
    assert risk.gather(1,learned.long().reshape(-1,1)).sum()<=risk.sum(0).min()+1e-5


def test_complete_stress_arms():
    torch.set_num_threads(2)
    torch.manual_seed(170)
    x=torch.randn(2,3,1319,2,128,dtype=torch.bfloat16)
    q={"learned":torch.randn(6,32,128),"plain":torch.randn(6,32,128)}
    obj=dict(rows=x,kvzip=torch.rand(2,3,1311))
    stores,meta,traces,diagnostic=stress.encode_all(obj,q)
    assert len(stores)==len(stress.TARGETS)==18
    assert all(m["payload"]<=m["cap"] for m in meta if m["arm"]!="64.reference")
    assert (traces['swap_64.learned']!=traces['swap_64.opposite']).all()
    by={d["arm"]:d for d in meta}
    for k in ["v23","learned","shuffle","plain","opposite"]:
        assert by["64."+k]["payload"]==by["64.v32"]["payload"]
        assert np.array_equal(traces["mask_64."+k],traces["mask_64.v32"])
    a=stores[stress.TARGETS.index("64.learned")]
    for i,(left,right) in enumerate(zip(stores[stress.TARGETS.index("64.v32")].rows.split(a.counts.flatten().tolist()),
                                        stores[stress.TARGETS.index("64.v23")].rows.split(a.counts.flatten().tolist()))):
        assert torch.equal(a.rows.split(a.counts.flatten().tolist())[i],
                           right if traces["swap_64.learned"].flat[i] else left)


@torch.inference_mode()
def test_probe_hook_without_user_prompt(monkeypatch):
    torch.manual_seed(128)
    net=LlamaForCausalLM(LlamaConfig(vocab_size=122,hidden_size=128,intermediate_size=168,
                    num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,head_dim=32,
                    attn_implementation="sdpa")).eval()
    src=as_tuple(net.model(torch.randint(1,80,(1,9)),use_cache=True).past_key_values)
    assembled=torch.stack([torch.stack((k[0],v[0]),-2) for k,v in src]).bfloat16()
    def fake(model,state,adapter):
        model.model(input_ids=torch.tensor([list(range(8))]),past_key_values=state,use_cache=True)
        return state
    monkeypatch.setattr(hp.restore,"append",fake)
    from packed import as_cache
    view=fake(net,as_cache(hp.native_kv(assembled)),None)
    allrows=torch.stack([torch.stack((k[0],v[0]),-2) for k,v in as_tuple(view)]).bfloat16()
    queries,gap=hp.calibration(net,SimpleNamespace(num_restore_tokens=8),allrows,list(range(1,9)))
    assert gap==0 and queries["learned"].shape==(4,16,32)
    assert not torch.equal(queries["learned"],queries["plain"])
    assert hp.future(net,allrows,[22,45,19]).shape==(4,6,32)
    assert not any(layer.self_attn._forward_hooks for layer in net.model.layers)

