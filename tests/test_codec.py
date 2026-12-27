from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import codec
from candidates import select


@pytest.mark.parametrize("bits", [2,3,4,8])
def test_bitpack_exact(bits):
    x=torch.arange(128*16).remainder(1<<bits).to(torch.uint8).reshape(16,128)
    x=torch.cat((x,x.flip([-1]),torch.randint(1<<bits,(64,128),dtype=torch.uint8)))
    y=codec.pack_codes(x,bits)
    assert y.nbytes==bits*x.numel()/8
    assert torch.equal(x,codec.unpack_codes(y,bits))


def test_transform_and_constants():
    h=codec.rotation("cpu")
    torch.testing.assert_close(h@h.T,torch.eye(128),rtol=1e-5,atol=1e-5)
    x=torch.full((1,128),-1.25)
    code,params=codec.compress_vectors(x,3)
    assert not code.any() and torch.equal(x,codec.expand_vectors(code,params,3))


def make(spec,extra,seed=113):
    l,h,n=2,3,480
    gen=torch.Generator().manual_seed(seed)
    x=torch.randn(l,h,n+extra,2,128,generator=gen).bfloat16()
    x[...,0,1]+=6
    scores=torch.rand(l,h,n,generator=gen)
    # Check layers with only sinks and restoration positions as well as unequal head sizes.
    scores[0,0]=0
    cap=l*h*round(.05*n)*512
    m=spec.slots(n,l,h,extra,cap)
    mask=select(scores,m+l*h*4)
    image=codec.encode(x,mask,extra,spec,cap)
    ref=x[torch.nn.functional.pad(mask,(0,extra),value=True)]
    return x,mask,image,ref,cap


@pytest.mark.parametrize("spec",[codec.Spec(),codec.Spec(3,4,True,True,True),
                                 codec.Spec(4,3,False,False,False),codec.Spec(2,2),
                                 codec.Spec(8,8,False,True,False)])
@pytest.mark.parametrize("extra",[0,8])
def test_real_byte_image(spec,extra):
    x,mask,im,ref,cap=make(spec,extra)
    blob=im.serialize()
    assert len(blob)==im.size and 0<=cap-im.size<spec.row_bytes
    reopened=codec.Image.parse(blob)
    assert reopened.serialize()==blob
    x.fill_(float("nan"))
    del x,im,mask
    data,counts=reopened.rows()
    assert counts[0,0].item()==4+extra
    assert torch.isfinite(data).all() and data.shape==ref.shape
    i=0
    for k in counts.flatten().tolist():
        assert torch.equal(data[i:i+4],ref[i:i+4])
        if extra:
            assert torch.equal(data[i+k-extra:i+k],ref[i+k-extra:i+k])
        i+=k
    assert i==len(ref)
    e=(data.float()-ref.float()).square().mean().sqrt()
    assert e< {2:.65,3:.32,4:.16,8:.02}[min(spec.k,spec.v)]
    with pytest.raises(ValueError):
        codec.Image.parse(blob[:-1])
    with pytest.raises(ValueError):
        codec.Image.parse(blob+b"1")


def test_compact_workspace():
    ims=[make(spec,8)[2] for spec in (codec.Spec(),codec.Spec(3,3),codec.Spec(4,2))]
    workspace=codec.materialize(ims,17)
    assert workspace.n==3 and workspace.starts.flatten().tolist()==[488]*3
    i=0
    for b,im in enumerate(ims):
        rows,counts=im.rows()
        current=0
        for l,h in np.ndindex(tuple(counts.shape)):
            k=int(counts[l,h])
            start=int(workspace.cu[l,b*3+h])
            finish=int(workspace.next[l,b*3+h])
            assert finish-start==k
            assert workspace.cu[l,b*3+h+1]-finish==17
            assert torch.equal(workspace.ks[l][start:finish,0],rows[current:current+k,0])
            assert torch.equal(workspace.vs[l][start:finish,0],rows[current:current+k,1])
            current+=k
            i+=k
    assert i*512==workspace.stored_bytes
    assert workspace.reserved_bytes==workspace.stored_bytes+17*2*3*3*512


def test_protected_minimum():
    with pytest.raises(ValueError):
        codec.Spec().slots(60,36,8,8,1)
    with pytest.raises(ValueError):
        codec.Spec(5,3)

