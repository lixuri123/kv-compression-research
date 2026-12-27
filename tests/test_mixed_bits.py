import pytest
import torch
import codec
import mixed_bits as mix
from candidates import select


@pytest.mark.parametrize("n",[517,1032])
def test_dual_roundtrip_and_independent_rows(n):
    torch.manual_seed(170)
    torch.set_num_threads(2)
    l,h,extra=2,3,8
    cap=min(n*l*h*512//20,round(n*.05)*l*h*512)
    dense=torch.randn(l,h,n+extra,2,128,dtype=torch.bfloat16)
    k=codec.Spec().slots(n,l,h,extra,cap)
    importance=torch.rand(l,h,n)
    conflict=torch.rand(l,h,n)
    mask=select(importance,k+l*h*4)
    uniform=codec.encode(dense,mask,extra,codec.Spec(),cap)
    result={}
    for mode,image,high,info in mix.images(dense,mask,extra,cap,importance,conflict):
        data=image.serialize()
        assert len(data)==image.size<=uniform.size<=cap
        assert uniform.size-image.size==(k%5)*32
        fresh=mix.DualImage.parse(data)
        x,ct=fresh.rows()
        assert torch.equal(ct,mask.sum(-1)+8)
        assert len(x)==mask.sum()+8*l*h
        assert high.sum()==k//5
        assert fresh.counts[...,0].sum()==high.sum()==info["high"]
        # Independent row-by-row depacking reference, ordinary source order
        # inside high and low subgroups. Original positions are never read by parse().
        at=0
        expected=[]
        for g in range(l*h):
            source=dense.reshape(l*h,n+extra,2,128)[g]
            center=source[4:n].float().mean(0).bfloat16().float()
            src=source[4:n][mask.view(l*h,n)[g,4:]]
            highbits=high[at:at+len(src)]
            at+=len(src)
            expected.append(source[:4])
            for pick,bits in ((highbits,8),(~highbits,3)):
                if not pick.any():continue
                parts=[]
                for col in (0,1):
                    vec=src[pick,col].float()-center[col]
                    raw=codec.compress_vectors(vec,bits,col==0)
                    rec=codec.expand_vectors(*raw,bits,col==0)
                    parts.append((rec+center[col]).bfloat16())
                expected.append(torch.stack(parts,1))
            expected.append(source[n:])
        assert at==k and torch.equal(torch.cat(expected),x)
        result[mode]=high
        with pytest.raises(ValueError):mix.DualImage.parse(data[:-1])
        with pytest.raises(ValueError):mix.DualImage.parse(data+b"x")
    assert set(result)==set(mix.MODES)
    assert not torch.equal(result["dispute"],result["agreement"])
    assert not torch.equal(result["rank"],result["risk"])


def test_no_sinks_or_overbudget():
    torch.manual_seed(912)
    s=torch.rand(1,1,434)
    d=torch.randn(1,1,442,2,128,dtype=torch.bfloat16)
    mask=torch.ones_like(s).bool()
    with pytest.raises(ValueError):list(mix.images(d,mask,8,10904,s,s))
    mask[:,:,:4]=False
    with pytest.raises(ValueError):list(mix.images(d,mask,8,10904,s,s))
