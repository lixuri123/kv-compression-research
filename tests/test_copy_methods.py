import numpy as np
import torch
import copy_methods as r
import pytest


def test_no_prior_knowledge():
    a=torch.tensor([[0.,0.,.4,.8,.6,.8,.2],[0.,0.,.2,.3,.6,.1,.5]])
    w=r.weights(a,[1,2,3,4,5],2)
    assert all((d[:2]==1).all() and d.min()>=1 and d.max()<=2 for d in w.values())
    assert torch.equal(w["gain"][2:].sort().values,w["shift"][2:].sort().values)
    np.testing.assert_allclose(w["gain"],1+(a[1].neg().exp()-a[0].neg().exp()).clamp_min(0))
    assert w["gain"][-1]==1 and w["inverse"][-1]==2
    with pytest.raises(ValueError):r.weights(a[:,:3],[1,2,3,4],2)


def test_frames():
    prefix=list(range(8));suffix=list(range(10,18))
    seq=prefix+[42]+suffix+prefix+[43]+suffix
    tri,x=r.local_scores(seq)
    assert x[8]==x[25]==1. and x.sum()==2
    assert tri[8]==1. and tri[1]==.5


def test_storage():
    torch.manual_seed(871)
    l,h,n=2,2,2120
    s=torch.rand(l,h,n)
    rows=torch.randn(l,h,n+8,2,128).bfloat16()
    scale=torch.rand(l,h,n)*.3+.9
    w=r.weights(torch.rand(2,n)*3,(torch.randint(0,20,(n-7,))).tolist(),7)
    states,meta,masks=r.prepare(rows,s,scale,w)
    assert len(states)==len(r.ARMS)==len(meta)==23
    assert all(p["payload"]<=p["limit"] for p in meta)
    for b in (64,128):
        assert len({(d["payload"],d["slots"]) for d in meta if d["arm"].startswith(str(b))})==1
        assert meta[r.ARMS.index(f"{b}.peak.gain")]["swapped"]>0
    assert np.array_equal(masks[r.ARMS.index("128.norm.gain")-1],masks[r.ARMS.index("128.peak.gain")-1])
    assert not torch.equal(states[r.ARMS.index("128.norm.gain")].rows,states[r.ARMS.index("128.peak.gain")].rows)

