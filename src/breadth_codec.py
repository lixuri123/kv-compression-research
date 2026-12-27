"""Actual bit streams for post-RoPE binary, ternary and four-level KV rows.

Each head stores two uint16 counts rather than a per-token precision map.
Ordinary positions are grouped by encoding, which is allowed for causal history.
Labels denote the number of codepoints, not the number of bits.
"""
from functools import lru_cache
import math
import numpy as np
import torch
from codec import pack_codes,unpack_codes,rotation
from vector_codec import levels
from anchor_codec import Layout,fixed_encoder,decode_pair

WIDTH={2:16,3:26,4:32}
MAGIC=0x344b5642
DIM=128
F=Layout()


def price(kind):
    a,b=kind
    return WIDTH[a]+WIDTH[b]+4


def bytes_of(*tensors):
    return b"".join(x.contiguous().view(torch.uint8).numpy().tobytes() for x in tensors)


@lru_cache(maxsize=1)
def ternary():
    # Gaussian Lloyd-Max: nonzero centroid is the mean above half that centroid.
    z=1.
    for _ in range(64):
        z=math.sqrt(2/math.pi)*math.exp(-z*z/8)/math.erfc(z/(2*math.sqrt(2)))
    return torch.tensor([-z,0.,z])


def table(count):
    if count==2:return torch.tensor([-1.,1.])
    if count==3:return ternary()
    if count==4:return levels(2)
    raise ValueError("alphabet")


def pack(x,b):
    if x.dtype!=torch.uint8 or x.ndim!=2 or x.size(-1)!=128 or (x.numel() and int(x.max())>=b):
        raise ValueError("codes")
    if b==4:return pack_codes(x,2)
    if b==2:
        y=x[:,::8].clone()
        for k in range(1,8):y|=x[:,k::8]<<k
        return y
    if b!=3:raise ValueError("alphabet")
    # Five trits per unsigned byte, two zero trits at the very end.
    pad=torch.nn.functional.pad(x,(0,2))
    y=pad[:,::5].clone()
    for k in range(1,5):y+=pad[:,k::5]*3**k
    return y


def unpack(y,b):
    if y.dtype!=torch.uint8 or y.ndim!=2 or y.size(-1)!=WIDTH[b]:raise ValueError("payload")
    if b==4:return unpack_codes(y,2)
    if b==2:return torch.stack([(y>>i)&1 for i in range(8)],-1).flatten(-2)
    if ((y>=243).any() or (y[:,-1]>=27).any()):raise ValueError("invalid trits")
    return trits()[y.long()].flatten(-2)[:,:128]


@lru_cache(maxsize=1)
def trits():
    a=torch.arange(243,dtype=torch.uint8)
    return torch.stack([a//(3**i)%3 for i in range(5)],1)


def codes(z,b,rule):
    """Input in rotated coordinates, shape [vectors,128]."""
    if rule not in ("ls","norm","dual") or z.ndim!=2 or z.size(1)!=DIM:raise ValueError("scaling")
    centers=table(b)
    sq=z.square().sum(-1)
    if b==2:ix=(z>0).byte()
    else:
        unit=z/z.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-16)
        ix=torch.bucketize(unit,(centers[1:]+centers[:-1])*.5).byte()
    dirs=centers[ix.long()]
    dot=(z*dirs).sum(-1)
    norm=dirs.square().sum(-1).clamp_min(1e-30)
    if rule=="ls":gain=dot/norm
    elif rule=="norm":gain=(sq/norm).sqrt()
    else:gain=sq/dot.clamp_min(1e-30)
    scale=gain.bfloat16()
    if not torch.isfinite(scale).all():raise ValueError("scale")
    return pack(ix,b),scale


def ordinary(z,kind,rule):
    if not len(z):return b""
    return bytes_of(*codes(z[:,0],kind[0],rule),*codes(z[:,1],kind[1],"ls"))


def geometry(scores):
    l,h,n=scores.shape
    if not (1<=l<=512 and 1<=h<=128 and 5<=n<=65535):raise ValueError("shape")
    return l,h,n


class Prepared:
    """Share the position-independent center and anchor quantizer between arms."""
    def __init__(self,source,score):
        l,h,n=geometry(score)
        if (source.shape!=(l,h,n+8,2,128) or source.dtype!=torch.bfloat16 or source.device.type!="cpu" or
            score.device.type!="cpu" or not torch.isfinite(score).all()):raise ValueError("sources")
        self.l,self.h,self.n=l,h,n
        self.src=source[:,:,:n]
        self.center=source[:,:,4:n].mean(2,dtype=torch.float32).bfloat16().view(l*h,2,128)
        self.fixed=bytes_of(self.center,*fixed_encoder(source[:,:,:4],4),
                            *fixed_encoder(source[:,:,n:],4))
        self.overhead=64+4*l*h+len(self.fixed)
        if self.overhead!=F.overhead(l*h):raise ValueError("base cost")

    def selected(self,m):
        if m.dtype!=torch.bool or m.shape!=self.src.shape[:3] or m[...,:4].any():
            raise ValueError("ordinary positions only")
        owner=m.flatten().nonzero(as_tuple=True)[0]//self.n
        z=(self.src[m].float()-self.center[owner].float())@rotation(self.src.device)
        return z

    def create(self,mask,high,kinds,rule,cap,rotated=None):
        l,h,n=self.l,self.h,self.n
        a,b=kinds
        if (mask.shape!=(l,h,n) or mask.dtype!=torch.bool or mask[...,:4].any() or
            high.dtype!=torch.bool or high.ndim!=1 or len(high)!=int(mask.sum())):raise ValueError("positions")
        if rotated is None:rotated=self.selected(mask)
        if rotated.shape!=(len(high),2,128):raise ValueError("row mismatch")
        p=int(high.sum());q=len(high)-p
        if self.overhead+price(a)*p+price(b)*q>cap:raise ValueError("budget")
        primary=torch.zeros_like(mask)
        primary[mask]=high
        counts=torch.stack([primary.sum(-1),mask.sum(-1)-primary.sum(-1)],-1).int().numpy()
        if counts.max()>=65536 or counts.min()<0:raise ValueError("count overflow")
        head=torch.tensor([MAGIC,1,l,h,n,DIM,*a,*b,p,q,4,8,4,0],dtype=torch.int32)
        raw=bytes_of(head)+counts.astype("<u2").tobytes()+self.fixed
        raw+=ordinary(rotated[high],a,rule)+ordinary(rotated[~high],b,rule)
        if len(raw)!=self.overhead+price(a)*p+price(b)*q:raise ValueError("length")
        return raw


def open_stream(raw):
    if len(raw)<64:raise ValueError("short")
    packet=torch.frombuffer(bytearray(raw),dtype=torch.uint8)
    pos=0
    def take(kind,*dims):
        nonlocal pos
        high=pos+math.prod(dims)*kind.itemsize
        if high>len(raw):raise ValueError("truncated data")
        t=packet[pos:high].view(kind).reshape(*dims)
        pos=high
        return t
    magic,version,l,h,n,d,ka,va,kb,vb,p,q,lead,end,precision,_=take(torch.int32,16).tolist()
    if ((magic,version,d,lead,end,precision,_)!=(MAGIC,1,128,4,8,4,0) or
        not (1<=l<=512 and 1<=h<=128 and 5<=n<=65535) or
        not all(x in WIDTH for x in (ka,va,kb,vb)) or min(p,q)<0 or not 0<p+q<=(n-4)*l*h):
        raise ValueError("header")
    groups=l*h
    if len(raw)!=F.overhead(groups)+price((ka,va))*p+price((kb,vb))*q:raise ValueError("packed size")
    counts=take(torch.uint16,groups,2).long()
    if counts.sum(0).tolist()!=[p,q] or counts.sum(-1).max()>n-4:raise ValueError("group counts")
    centers=take(torch.bfloat16,groups,2,128)
    size=counts.sum(-1)+12
    starts=size.cumsum(0)-size
    out=torch.empty(int(size.sum()),2,128,dtype=torch.bfloat16)
    def fixed(length,first):
        total=groups*length
        data=[]
        for _ in range(2):data.extend([take(torch.uint8,total,64),take(torch.bfloat16,total)])
        out[(first[:,None]+torch.arange(length)).flatten()]=decode_pair(data,(4,4)).bfloat16()
    fixed(4,starts)
    fixed(8,starts+size-8)
    def block(i,a,b,total):
        if total==0:return
        owner=torch.repeat_interleave(torch.arange(groups),counts[:,i])
        before=counts[:,i].cumsum(0)-counts[:,i]
        idx=starts[owner]+4+torch.arange(total)-before[owner]
        if i:idx+=counts[owner,0]
        for j,bits in enumerate((a,b)):
            packed=take(torch.uint8,total,WIDTH[bits])
            gain=take(torch.bfloat16,total)
            recovered=table(bits)[unpack(packed,bits).long()]*gain.float()[:,None]
            out[idx,j]=(recovered@rotation(out.device).T+centers[owner,j].float()).bfloat16()
    block(0,ka,va,p)
    block(1,kb,vb,q)
    if pos!=len(raw) or not torch.isfinite(out).all():raise ValueError("data integrity")
    return out,size.int().view(l,h),n+8
