import torch
import numpy as np
import pytest
import copy_report as c


def test_span_slice():
    torch.manual_seed(511)
    mask=torch.rand(3,4,53)>.54
    bits=np.packbits(mask.numpy(),axis=-1,bitorder="little")
    for start,stop in [(6,11),(8,23),(1,8),(13,53)]:
        x=mask[...,start:stop]
        cov,minimum,complete=c.metrics(bits,start,stop)
        assert cov==pytest.approx(float(x.float().mean()))
        assert minimum==int(x.sum((0,1)).min())
        assert complete==int(x.all(-1).sum())


def test_bootstrap():
    details=[];spans=[]
    for i in ("327","012"):
        for j in range(13):
            k=f"t{j}-{i}"
            for arm in c.t.ARMS:
                s=1. if arm in c.t.rules.PRIMARY else .9
                details.append(dict(arm=arm,id=k,score=s,strict=s,storage=.008,position=.04,swap_fraction=.03))
                if j<8 and arm!="full":
                    spans.append(dict(arm=arm,id=k,coverage=.08,minimum=3))
    lines,table,pairs,ci=c.view("Qwen3-8B",details,spans)
    assert len(table)==23 and len(ci)==2
    for candidate in c.t.rules.PRIMARY:
        assert ci[candidate]["against_best"]["gain_pp"]==pytest.approx(10.)
        assert ci[candidate]["against_best"]["block_ci"]==pytest.approx([10.,10.])
    assert len(pairs)==60

