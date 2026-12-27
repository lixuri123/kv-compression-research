import json
import torch
import pytest
import candidates
import pilot


def test_local_and_no_wrap():
    t=torch.zeros(1,1,20)
    t[...,0]=t[...,19]=1
    assert not candidates.rerank(t,"bridge")[...,1:19].any()
    t[...,6]=t[...,11]=2
    v=candidates.rerank(t,"bridge")
    assert v[...,7:11].min() > 0
    assert v[...,5]==0


@pytest.mark.parametrize("n,l,h",[(180,3,2),(321,4,3),(4096,8,8)])
def test_budget_equal(n,l,h):
    torch.manual_seed(n)
    s=torch.rand(l,h,n).bfloat16()
    saved=s.clone()
    slots=l*h*round(n*.05)
    for name,m in candidates.masks(s,slots,pilot.METHODS):
        assert m.shape==s.shape and m.sum()==slots
        assert m[...,:4].all()
    assert torch.equal(saved,s)


def test_untouched_dev_only():
    examples=pilot.sample()
    assert len(examples)==65 and all(r["split"]=="dev" for r in examples.values())
    assert len(set(r["task"] for r in examples.values()))==13


def test_zero_scores():
    s=torch.zeros(6,8,250)
    for _,m in candidates.masks(s,6*8*12,pilot.METHODS):
        assert m[..., :4].all() and m.sum()==6*8*12

