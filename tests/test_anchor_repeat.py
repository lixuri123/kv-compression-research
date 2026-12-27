import pytest
import torch
import numpy as np
import anchor_repeat as a
from vector_codec import Encoder


def test_plan_restrictions():
    docs=a.rep.jobs()
    assert len({d["id"] for d in docs})==39 and {d["split"] for d in docs}=={"dev"}
    with pytest.raises(ValueError):a.dest(a.bank.MODELS[0],dict(split="test",id="qa_1-012"))
    assert len(a.ARMS)==len(set(a.ARMS))==31
    assert all(x in a.ARMS and y in a.ARMS for x,y in a.PRIMARY+a.OTHER)


def test_paired():
    n=2112
    torch.manual_seed(912)
    x=torch.randn(1,2,n+8,2,128).bfloat16()
    s=torch.rand(1,2,n)
    xkv={"rows":x,"kvzip":s}
    states,stats,masks=a.prepare(xkv)
    assert len(states)==len(stats)==31 and len(masks)==30
    def idx(k):return a.ARMS.index(k)
    for factor in (64,128):
        tag=str(factor)+"."
        old=idx(tag+"exact22")
        limit=a.pilot.cap(n,2,factor)
        check=Encoder(x,s,2,2,8,limit).image()
        assert check.size==stats[old]["size"]
        assert torch.equal(states[old].rows,check.rows()[0])
        assert np.array_equal(masks[old-1],masks[idx(tag+"same")-1])
        assert stats[old]["size"]>stats[idx(tag+"same")]["size"]
        normal=idx(tag+"both4")
        assert stats[old]["slots"]<stats[normal]["slots"]
        for k in ("dual","norm","sphere","sphere_raw"):
            j=idx(tag+k)
            assert np.array_equal(masks[j-1],masks[normal-1])
            assert stats[j]["size"]==stats[normal]["size"]<=limit
            assert stats[j]["sha"]!=stats[normal]["sha"]
        assert not np.array_equal(masks[idx(tag+"noise_a")-1],masks[idx(tag+"noise_b")-1])

