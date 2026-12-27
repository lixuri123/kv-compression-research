import numpy as np
import torch
import pytest
from overlap import Decision,decide
import policy
from replay_disagreement import echoed_positions,summarize_mask
from gate_report import evaluate,select,task_prior
from devpanel import sample


def test_gate_threshold_and_packing():
    assert Decision(6999,25000).host()=="attic"
    assert Decision(7,25).host()=="kvzip"
    with pytest.raises(ValueError):Decision(0,0)
    x=np.zeros((1,2,101),dtype=bool)
    x[:,:,:14]=True
    y=x.copy()
    y[...,9:14]=False
    y[...,15:20]=True
    assert decide(x,y,0).host()=="kvzip"
    assert decide(x,y,9).host()=="attic"
    assert decide(torch.tensor(x),torch.tensor(y),9)==decide(x,y,9)
    with pytest.raises(ValueError):decide(x,y,101)
    with pytest.raises(ValueError):decide(x.astype(int),y,0)


def test_switch_replays_whole_mask_even_when_tied():
    k=torch.rand(3,4,480,dtype=torch.bfloat16)
    names=["attic.raw.bf16","kvzip.raw.bf16","joint.switch.bf16","joint.reverse.bf16"]
    for a in (k.clone(),1-k):
        masks=[d[2] for d in policy.decisions({"kvzip":k,"attic":a},8,names,prefix=3)]
        choose=decide(masks[1],masks[0],3)
        assert masks[2].equal(masks[0 if choose.use_attic else 1])
        assert masks[3].equal(masks[1 if choose.use_attic else 0])


def test_phrase_membership():
    ids=[1,2,3,4,5,6,7,1,2,3,4,5,6]
    covered=echoed_positions(ids,ids[:6])
    assert np.flatnonzero(~covered).tolist()==[6]
    k=np.zeros((2,1,len(ids)),dtype=bool)
    k[...,6]=True
    a=k.copy()
    a[...,5]=True
    z=summarize_mask(k,a,covered)
    assert z["added_copy_mass"]==1 and z["dropped_copy_mass"]==0
    assert z["iou"]==.5 and z["pick"]=="kvzip"


def test_gate_negative_controls_and_stages():
    rows=[]
    for j,doc in enumerate(sample(5).values()):
        attic=j%2==0
        rows.append(dict(id=doc["id"],task=doc["task"],shared=1 if attic else 8,union=10,
                         pick="attic" if attic else "kvzip",attic=int(attic),kvzip=int(not attic),
                         delta=1 if attic else -1,full=1))
    d=evaluate(rows)
    assert d["两组发现样本"]["n"]==26
    assert d["后续三组"]["n"]==39
    assert d["后续三组"]["route"]==100 and d["后续三组"]["reverse"]==0
    assert d["扩大验证"]["ready"]==0
    assert d["后续三组"]["within_task_shuffle"]<80
    rows[0]["pick"]="kvzip"
    with pytest.raises(ValueError):evaluate(rows)
