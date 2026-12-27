"""TurboQuant-MSE ordinary rows for a paired same-selector baseline (dimension 128)."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import betainc,gammaln
import torch
from codec import pack_codes,unpack_codes
from anchor_codec import Image,Layout,decode_pair

SALT=174263
KIND=0x544D5345


@lru_cache(maxsize=2)
def orthogonal(seed=SALT):
    x=torch.randn(128,128,dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    q,r=torch.linalg.qr(x)
    return (q*r.diag().sign()[None]).float().contiguous()


@lru_cache(maxsize=8)
def centroids(bits,d=128):
    if bits not in (1,2,3,4):raise ValueError("sphere levels")
    # Unit-vector coordinate has density c*(1-z**2)**((d-3)/2), z in [-1,1].
    a=(d-1)/2
    c=np.exp(gammaln(d/2)-gammaln(a)-.5*np.log(np.pi))
    values=np.linspace(-2.,2.,2**bits)/math.sqrt(d)
    for _ in range(5000):
        cuts=np.r_[-1.,.5*(values[:-1]+values[1:]),1.]
        mass=np.diff(betainc(a,a,(cuts+1)*.5))
        moment=np.diff(-c*(1-cuts**2)**a/(d-1))
        v=moment/mass
        v=(v-v[::-1])/2
        delta=np.max(np.abs(v-values))
        values=v
        if delta<1e-13:break
    else:raise ValueError("Lloyd iterations did not converge")
    return torch.tensor(values,dtype=torch.float32)


def keydata(x,bits):
    norm=x.norm(dim=-1)
    rot=(x/norm[:,None].clamp_min(1e-30))@orthogonal()
    levels=centroids(bits)
    indexes=torch.bucketize(rot,(levels[1:]+levels[:-1])*.5)
    return pack_codes(indexes.byte(),bits),norm.bfloat16()


def unpack(rows,b):
    codes,scales=rows
    y=centroids(b)[unpack_codes(codes,b).long()]*scales.float()[:,None]
    return y@orthogonal().T


def serialize(base,source,mask,center=True):
    # Ordinary KV codec differs. Two previously reserved header entries tag the
    # decoder and rotation seed. The compressed anchor data remain unchanged.
    if base.fields!=Layout() or source.shape[:3]!=(mask.shape[0],mask.shape[1],base.n+8):
        raise ValueError("candidate not eligible")
    img=Image.parse(base.serialize())
    use=mask.clone()
    use[:,:,:4]=False
    if not torch.equal(use.sum(-1),img.lengths):raise ValueError("different mask")
    ids=torch.repeat_interleave(torch.arange(img.centers.shape[0]),img.lengths.flatten().long())
    if not center:img.centers.zero_()
    orig=source[:,:,:base.n][use].float()-img.centers[ids].float()
    for i in (0,1):
        parts=keydata(orig[:,i],2)
        for j in (0,1):img.ordinary[i*2+j].copy_(parts[j])
    fields=img.raw[:64].view(torch.int32)
    fields[12]=KIND
    fields[13]=SALT
    return img.serialize()


def open_rows(stream,dtype=torch.bfloat16):
    buf=bytearray(stream)
    if len(buf)<64:raise ValueError("short sphere packet")
    header=torch.frombuffer(buf,dtype=torch.int32,count=16)
    if header[12]!=KIND or header[13]!=SALT:raise ValueError("wrong sphere decoder")
    header[12:14]=0
    image=Image.parse(buf)
    if image.fields!=Layout():raise ValueError("unsupported dimensions")
    length=image.lengths.reshape(-1).long()
    count=length+12
    start=count.cumsum(0)-count
    y=torch.empty(int(count.sum()),2,128,dtype=dtype)
    y[(start[:,None]+torch.arange(4)).flatten()]=decode_pair(image.sinks,(4,4)).to(dtype)
    y[((start+length+4)[:,None]+torch.arange(8)).flatten()]=decode_pair(image.tail,(4,4)).to(dtype)
    owner=torch.repeat_interleave(torch.arange(len(length)),length)
    index=torch.arange(len(owner))+12*owner+4
    for col in (0,1):
        z=unpack(image.ordinary[2*col:2*col+2],2)
        y[index,col]=(z+image.centers[owner,col].float()).to(dtype)
    return y,count.int().reshape_as(image.lengths)

