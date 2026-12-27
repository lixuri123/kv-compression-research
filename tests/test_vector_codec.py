import torch
import pytest
from vector_codec import Encoder,VectorImage,levels,slot_bytes,cost,geometry,encode_matrix,decode_matrix
from codec import rotation


def test_centroids_and_gain_fit():
    torch.set_num_threads(2)
    torch.manual_seed(174)
    x=torch.randn(300,128)
    x[0].zero_()
    ref=torch.tensor([.45278,1.51042])
    torch.testing.assert_close(levels(2)[2:],ref,atol=.0001,rtol=.0001)
    errs=[]
    for b in (2,3,4):
        assert len(levels(b))==2**b and torch.equal(levels(b),-levels(b).flip(0))
        code,gain=encode_matrix(x@rotation(x.device),b)
        d=decode_matrix(code,gain,b)
        assert d[0].abs().max()==0
        errs.append((x-d).square().mean().item())
    assert .15>errs[0]>errs[1]>errs[2]


@pytest.mark.parametrize("k,v",[(3,2),(2,2),(4,4),(3,3)])
@pytest.mark.parametrize("tail",[8,0])
def test_stream_recovery_mixed_or_uniform(k,v,tail):
    torch.manual_seed(980)
    torch.set_num_threads(2)
    l,h,n=3,2,1003
    x=torch.randn(l,h,n+tail,2,128).bfloat16()
    y=torch.rand(l,h,n)
    y[0,0]=0
    cap=l*h*n*512//64
    p=Encoder(x,y,k,v,tail,cap)
    switch=torch.tensor([[True,False],[False,False],[True,True]]) if v!=k else torch.zeros(l,h,dtype=torch.bool)
    img=p.image(switch)
    raw=img.serialize()
    assert len(raw)==img.size<=cap
    assert img.size==cost(l*h,tail)+slot_bytes(k,v)*geometry(y.shape,k,v,tail,cap)
    obj=VectorImage.parse(raw)
    assert all(torch.equal(a,b) for a,b in zip(img.parts(),obj.parts(),strict=True))
    d,c=obj.rows()
    assert torch.equal(c,p.mask.sum(-1)+tail)
    assert torch.equal(obj.counts<0,switch)
    assert c[0,0]==4+tail
    # Independent by-head reference. No use of the encoded orientation layout.
    rows=[]
    for i in range(l):
        for j in range(h):
            src=x[i,j]
            normal=src[4:n][p.mask[i,j,4:]]
            center=src[4:n].float().mean(0).bfloat16().float()
            rows.append(src[:4])
            if normal.size(0):
                dims=(v,k) if switch[i,j] else (k,v)
                cols=[]
                for col,bits in enumerate(dims):
                    mat=(normal[:,col].float()-center[col])@rotation(torch.device("cpu"))
                    codes,gain=encode_matrix(mat,bits)
                    cols.append((decode_matrix(codes,gain,bits)+center[col]).bfloat16())
                rows.append(torch.stack(cols,dim=1))
            rows.append(src[n:])
    assert torch.equal(torch.cat(rows),d)
    with pytest.raises(ValueError):VectorImage.parse(raw[:-1])
    with pytest.raises(ValueError):VectorImage.parse(raw+b"x")
    if k==v:
        with pytest.raises(ValueError):p.image(True)
    else:
        for flag in (True,False):
            fixed=p.image(flag)
            assert len(fixed.serialize())==len(raw)
            out,lengths=VectorImage.parse(fixed.serialize()).rows()
            assert torch.equal(c,lengths)
            assert torch.isfinite(out).all()

