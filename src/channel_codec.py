"""Byte-limited 2-bit per-channel keys / per-token values after a common eviction.

Only the grouping and quantizer follow KIVI. We use the same fixed pre-query
positions as the competing methods, and no dense old streaming residual.
"""
import torch
from codec import pack_codes,unpack_codes
from anchor_codec import fixed_encoder,decode_pair

D=128
GROUP=32
MAGIC=0x33484341
PER_ROW=80
PER_GROUP=512


def fixed(lh):
    return 64+lh*(4+12*132)


def selection(scores,limit):
    l,h,n=scores.shape
    spare=limit-fixed(l*h)
    if n<5 or spare<PER_ROW+PER_GROUP:raise ValueError("no room")
    # Stable ordering of ties, including an all-zero suffix. Charge a new set
    # of 128 min/step pairs whenever a head starts another incomplete group.
    z=scores[...,4:].flatten()
    rank=z.argsort(descending=True,stable=True)[:spare//PER_ROW]
    owner=rank//(n-4)
    same=owner.argsort(stable=True)
    count=owner.bincount(minlength=l*h)
    begin=count.cumsum(0)-count
    before=torch.empty_like(same)
    before[same]=torch.arange(len(same))-begin[owner[same]]
    cost=(PER_ROW+PER_GROUP*(before.remainder(GROUP)==0).long()).cumsum(0)
    take=int((cost<=spare).sum())
    if not take:raise ValueError("empty selection")
    mask=torch.zeros_like(z,dtype=torch.bool)
    mask[rank[:take]]=True
    return torch.nn.functional.pad(mask.reshape(l,h,n-4),(4,0),value=True)


def groups(lengths):
    sz=lengths.flatten().long()
    counts=(sz+GROUP-1)//GROUP
    heads=torch.repeat_interleave(torch.arange(len(sz)),sz)
    loc=torch.arange(len(heads))-(sz.cumsum(0)-sz)[heads]
    owner=(counts.cumsum(0)-counts)[heads]+loc//GROUP
    return int(counts.sum()),owner


def minstep(lo,hi):
    return torch.stack((lo,(hi-lo)/3.),-1).bfloat16()


def quant(x,stats):
    z=stats.float()
    return ((x-z[...,0])/z[...,1].clamp_min(1e-30)).round_().clamp_(0,3).byte()


def restore(y,stats):
    z=stats.float()
    return (y.float()*z[...,1]+z[...,0]).bfloat16()


def encode(src,score,limit):
    l,h,n=score.shape
    if src.shape!=(l,h,n+8,2,D) or src.dtype!=torch.bfloat16 or src.device.type!="cpu":
        raise ValueError("unexpected source")
    mask=selection(score,limit)
    take=mask.clone();take[...,:4]=False
    lengths=take.sum(-1,dtype=torch.int32)
    cnt,owner=groups(lengths)
    ordinary=src[:,:,:n][take].float()
    k=ordinary[:,0]
    lo=torch.full((cnt,D),torch.inf)
    hi=-lo
    index=owner[:,None].expand_as(k)
    lo.scatter_reduce_(0,index,k,"amin",include_self=True)
    hi.scatter_reduce_(0,index,k,"amax",include_self=True)
    ks=minstep(lo,hi)
    key=pack_codes(quant(k,ks[owner]),2)
    v=ordinary[:,1].unflatten(1,(4,GROUP))
    vs=minstep(v.amin(-1),v.amax(-1))
    val=pack_codes(quant(v,vs.unsqueeze(-2)).flatten(1),2)
    lead=fixed_encoder(src[:,:,:4],4)
    extra=fixed_encoder(src[:,:,n:],4)
    fields=torch.tensor([MAGIC,1,l,h,n,D,4,8,4,2,2,GROUP,len(owner),cnt,0,0],dtype=torch.int32)
    data=(fields,lengths,*lead,*extra,key,ks,val,vs)
    buf=b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in data)
    if len(buf)!=fixed(l*h)+PER_ROW*len(owner)+PER_GROUP*cnt or len(buf)>limit:
        raise ValueError("capacity")
    return buf,mask


def decode(raw):
    if len(raw)<64:raise ValueError("truncated")
    buf=torch.frombuffer(bytearray(raw),dtype=torch.uint8)
    pos=0
    def next_tensor(dtype,*shape):
        nonlocal pos
        import math
        stop=pos+math.prod(shape)*dtype.itemsize
        if stop>len(raw):raise ValueError("truncated")
        t=buf[pos:stop].view(dtype).reshape(*shape)
        pos=stop
        return t
    magic,ver,l,h,n,d,start,tail,ab,kb,vb,g,m,b,u,w=next_tensor(torch.int32,16).tolist()
    if (magic,ver,d,start,tail,ab,kb,vb,g,u,w)!=(MAGIC,1,D,4,8,4,2,2,GROUP,0,0):raise ValueError("format")
    lh=l*h
    if not (1<=l<=512 and 1<=h<=128 and 5<=n and 1<=b<=m<=lh*(n-4) and
            fixed(lh)+m*PER_ROW+b*PER_GROUP==len(raw)):raise ValueError("size")
    lengths=next_tensor(torch.int32,l,h)
    if lengths.min()<0 or lengths.max()>n-4 or int(lengths.sum())!=m:raise ValueError("counts")
    cnt,owner=groups(lengths)
    if cnt!=b:raise ValueError("key groups")
    counts=lengths.flatten().long()+12
    out=torch.empty(m+12*lh,2,D,dtype=torch.bfloat16)
    begins=counts.cumsum(0)-counts
    for length,first in ((4,begins),(8,begins+counts-8)):
        num=length*lh
        parts=[]
        for _ in range(2):parts.extend((next_tensor(torch.uint8,num,64),next_tensor(torch.bfloat16,num)))
        out[(first[:,None]+torch.arange(length)).flatten()]=decode_pair(parts,(4,4)).bfloat16()
    key=unpack_codes(next_tensor(torch.uint8,m,32),2)
    ks=next_tensor(torch.bfloat16,b,D,2)
    val=unpack_codes(next_tensor(torch.uint8,m,32),2).unflatten(-1,(4,GROUP))
    vs=next_tensor(torch.bfloat16,m,4,2)
    if pos!=len(raw) or ks[...,1].min()<0 or vs[...,1].min()<0:raise ValueError("malformed")
    index=torch.arange(m)+torch.repeat_interleave(torch.arange(lh),lengths.flatten().long())*12+4
    out[index,0]=restore(key,ks[owner])
    out[index,1]=restore(val,vs.unsqueeze(-2)).flatten(-2)
    if not torch.isfinite(out).all():raise ValueError("nonfinite")
    return out,counts.int().view(l,h),n+8
