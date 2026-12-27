import pytest
import torch
import anchor_codec as ac
from vector_codec import Encoder
from precision_stress import cap


def source(n=2088):
    torch.manual_seed(8913)
    x=torch.randn(3,2,n+8,2,128).bfloat16()
    s=torch.rand(3,2,n)
    s[0,0]=0
    return x,s,cap(n,6,64)


@pytest.mark.parametrize("extra",[8,0])
@pytest.mark.parametrize("bits",[(2,2),(3,2),(4,3)])
def test_original_layout_control(extra,bits):
    x,s,limit=source()
    cfg=ac.Layout(16,16 if extra else 0,*bits)
    img,mask=ac.encode(x,s,cfg,limit)
    enc=Encoder(x[:,:,:s.size(-1)+extra],s,*bits,extra,limit)
    ref=enc.image()
    assert ref.size==img.size
    assert torch.equal(enc.mask,mask)
    assert all(torch.equal(a,b) for a,b in zip(ref.rows(),img.rows()))
    assert img.lengths[0,0]==0


@pytest.mark.parametrize("cfg",[ac.Layout(),ac.Layout(16,4),ac.Layout(4,0),ac.Layout(2,2),ac.Layout(4,4,3,2)])
def test_self_contained(cfg):
    x,s,limit=source()
    image,mask=ac.encode(x,s,cfg,limit)
    raw=image.serialize()
    y=ac.Image.parse(raw)
    assert y.serialize()==raw
    assert y.size==len(raw)==64+6*(4+512+4*cfg.fixed(cfg.sinks)+cfg.tail*cfg.fixed(cfg.restore))+int(y.lengths.sum())*cfg.price
    assert 0<=limit-len(raw)<cfg.price
    for p in [y.lengths,y.centers,*y.sinks,*y.tail,*y.ordinary]:
        assert p.untyped_storage().data_ptr()==y.raw.data_ptr()
    rows,counts=y.rows()
    full=x[torch.nn.functional.pad(mask,(0,8),value=bool(cfg.tail))]
    assert rows.size()==full.size() and (counts==mask.sum(-1)+cfg.tail).all()
    assert (rows.float()-full.float()).square().mean()<.2
    with pytest.raises(ValueError):ac.Image.parse(raw[:-1])
    with pytest.raises(ValueError):ac.Image.parse(raw+b'0')
    bad=bytearray(raw);bad[64:68]=(1<<31).to_bytes(4,"little")
    with pytest.raises(ValueError):ac.Image.parse(bad)


def test_key_corrections_and_matched():
    x,s,c=source()
    policy=ac.Layout()
    original=ac.Layout(16,16)
    count=original.slots(s.shape,c)
    ref,m=ac.encode(x,s,original,c)
    compact,z=ac.encode(x,s,policy,c,restrict=count)
    assert torch.equal(m,z) and compact.size<ref.size
    assert all(torch.equal(a,b) for a,b in zip(ref.ordinary,compact.ordinary))
    norm,k=ac.encode(x,s,policy,c,"norm",count)
    dual,j=ac.encode(x,s,policy,c,"dual",count)
    assert torch.equal(k,m) and torch.equal(j,k)
    for i in [0,2,3]:
        assert torch.equal(norm.ordinary[i],dual.ordinary[i])
        assert torch.equal(norm.ordinary[i],compact.ordinary[i])
    low=compact.ordinary[1];mid=norm.ordinary[1];high=dual.ordinary[1]
    assert torch.all(low<=mid) and torch.all(mid<=high)
    assert torch.equal(dual.rows()[0][:,1],ref.rows()[0][:,1]) is False
    for idx in range(3):
        x[idx].zero_()
    zero,_=ac.encode(x,s,policy,c,"dual")
    assert zero.rows()[0].count_nonzero()==0

