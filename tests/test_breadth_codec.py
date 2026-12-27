import numpy as np
import torch
import pytest
import breadth_codec as b
import anchor_codec as orig
from candidates import select
from precision_stress import cap


def case():
    torch.manual_seed(1137)
    l,h,n=2,3,2597
    rows=torch.randn(l,h,n+8,2,128).bfloat16()
    score=torch.rand(l,h,n)
    score[0,0]=0
    return rows,score,cap(n,l*h,128)


@pytest.mark.parametrize("m,bytes_expected",[(2,16),(3,26),(4,32)])
def test_alphabet(m,bytes_expected):
    one=torch.randint(m,(109,128),dtype=torch.uint8)
    one[0].fill_(m-1);one[1].zero_()
    stream=b.pack(one,m)
    assert stream.shape==(109,bytes_expected)
    assert torch.equal(b.unpack(stream,m),one)
    if m==3:
        assert stream[0,0]==242 and stream[0,-1]==26
        for i,val in ((0,243),(-1,27)):
            broken=stream.clone()
            broken[1,i]=val
            with pytest.raises(ValueError):b.unpack(broken,m)
    for rule in ("norm","ls","dual"):
        codes,y=b.codes(torch.zeros(9,128),m,rule)
        assert not y.count_nonzero()


@pytest.mark.parametrize("rule",["ls","norm","dual"])
def test_reference(rule):
    kv,s,cap=case()
    ref,mask=orig.encode(kv,s,orig.Layout(),cap,rule)
    m=mask.clone()
    m[...,:4]=False
    ctx=b.Prepared(kv,s)
    raw=ctx.create(m,torch.ones(int(m.sum()),dtype=torch.bool),((4,4),(4,4)),rule,cap)
    y,count,off=b.open_stream(raw)
    z,d=ref.rows()
    assert len(raw)==ref.size
    assert torch.equal(y,z) and torch.equal(count,d)
    assert off==s.size(-1)+8


@pytest.mark.parametrize("kinds",[((4,4),(2,2)),((3,3),(2,4)),((4,2),(2,4)),((2,2),(2,2))])
def test_mixed(kinds):
    kv,s,cap=case()
    mix=b.Prepared(kv,s)
    mask=select(s,469)
    mask[...,:4]=False
    high=torch.rand(int(mask.sum()))>.4
    out=mix.create(mask,high,kinds,"norm",cap)
    y,count,off=b.open_stream(out)
    assert len(out)==64+6*(4+512+132*12)+b.price(kinds[0])*int(high.sum())+b.price(kinds[1])*int((~high).sum())<=cap
    assert off==s.size(-1)+8
    assert torch.equal(count,mask.sum(-1)+12)
    actual=y.split(count.flatten().tolist())
    choose=torch.zeros_like(mask)
    choose[mask]=high
    for i,part in enumerate(actual):
        h,j=divmod(i,3)
        source=kv[h,j]
        sel=torch.cat([source[:4],source[:-8][choose[h,j]],source[:-8][mask[h,j]&~choose[h,j]],source[-8:]])
        assert part.size()==sel.size()
        assert (part.float()-sel.float()).square().mean()<.55
    for broken in (out[:15],out[:-1],out+b"x",bytes(64)+out[64:],out[:64]+b"\xff\xff"+out[66:]):
        with pytest.raises(ValueError):b.open_stream(broken)

