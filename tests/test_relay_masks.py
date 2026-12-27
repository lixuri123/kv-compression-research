import torch
from relay_masks import match,split_region,design,subset,prepare,ARMS
from cpu_decode import Store
import pytest


def target(lo):
    return ("a","b",dict(record=(lo,lo+6),key=(lo+1,lo+2),value=(lo+3,lo+5)))


def test_shape():
    a,b,c,k,v=split_region(60,[target(8),target(18)])
    assert a.sum()==12 and b.sum()==24 and c.sum()==24
    assert torch.all(a.int()+b.int()+c.int()==1)
    assert k.sum()==2 and v.sum()==4
    assert ((~k|a)&(~v|a)).all()
    with pytest.raises(ValueError):split_region(9,[target(8)])


def test_count():
    scores=torch.tensor([[[0.,.1,.4,.3,.2,.8,.7,.6]]])
    record=torch.tensor([False,False,True,True,False,False,False,False])
    m,n=match(torch.ones_like(scores).bool(),record,scores)
    assert m.sum()==n.sum()==2
    assert n[0,0,4] and not (m&n).any()
    m,n=match(torch.ones_like(scores).bool(),~record,scores)
    assert m.sum()==n.sum()==2
    assert m[0,0,:2].all()


def test_controls_and_subset():
    s=torch.rand((3,2,54))
    small=s<.12;small[...,:4]=True
    large=s<.71;large[...,:4]=True
    arms,meta=design(small,large,s,[target(8),target(18)])
    assert torch.equal(arms["record"]|arms["rest"],large)
    assert torch.equal(arms["record"]&arms["rest"],small)
    assert torch.equal(arms["sham_out"].sum(-1),arms["match_out"].sum(-1))
    assert meta["record_rows"]>=meta["matched"]
    x=torch.randn(3,2,62,2,12)
    pad=lambda z:torch.nn.functional.pad(z,(0,8),value=True)
    store=Store(x[pad(large)],large.sum(-1)+8,62)
    for team in arms.values():
        result=subset(store,large,team)
        assert torch.equal(result.rows,x[pad(team)])


def test_real_code_format():
    torch.manual_seed(7)
    n=2280
    x={"kvzip":torch.rand(2,3,n),"rows":torch.randn(2,3,n+8,2,128).bfloat16()}
    stores,masks,meta=prepare(x,[target(8)])
    assert masks.shape==(len(ARMS)-1,2,3,285)
    assert meta["rows"][ARMS.index("large")]-meta["rows"][ARMS.index("small")]==meta["added"]
    assert all(v.start==n+8 for v in stores[1:])

