"""Byte-budgeted storage for query-independent post-RoPE K and V.

The compact object has no link to the original KV, mask, text, positions or scores.
Serving expands to a separate BF16 workspace before FlashAttention. This is a
storage experiment, not a claim about peak decode VRAM or acceleration.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch

DIM = 128
GROUP = 32
SINKS = 4
BPS = DIM * 2 * 2
MAGIC = 0x31434B56
HEADER = 16
BITS = (2, 3, 4, 8)


def pack_codes(x, bits):
    """Pack uint8 lanes into contiguous bytes, independently for each vector."""
    if x.dtype != torch.uint8 or x.shape[-1] % 8 or bits not in BITS:
        raise ValueError((x.shape, x.dtype, bits))
    if bits == 8:
        return x.contiguous()
    if bits == 4:
        return x[..., 0::2] | (x[..., 1::2] << 4)
    if bits == 3:
        low = pack_codes(x & 3, 2)
        high = x[..., 0::8] >> 2
        for i in range(1,8):
            high |= (x[..., i::8] >> 2) << i
        return torch.cat([low,high],dim=-1)
    return (x[..., 0::4] | (x[..., 1::4] << 2) |
            (x[..., 2::4] << 4) | (x[..., 3::4] << 6))


def unpack_codes(x, bits):
    if x.dtype != torch.uint8 or bits not in BITS or x.shape[-1] % bits:
        raise ValueError((x.shape, x.dtype, bits))
    if bits == 8:
        return x
    if bits == 3:
        m = 2*x.shape[-1]//3
        low = unpack_codes(x[...,:m],2)
        high = torch.stack([((x[...,m:] >> i)&1) << 2 for i in range(8)],dim=-1).flatten(-2)
        return low | high
    return torch.stack([(x >> i) & ((1<<bits)-1) for i in range(0,8,bits)],dim=-1).flatten(-2)


@lru_cache(maxsize=8)
def rotation(device):
    # Protocol constant. No document-dependent state. Use FP32 for both transforms.
    h=torch.ones(1,1)
    while h.size(0)<DIM:
        h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    s=torch.randint(0,2,(DIM,1),generator=torch.Generator().manual_seed(113)).float()*2-1
    return (s*h/(DIM**.5)).to(device)


def compress_vectors(x,bits,rotate=False):
    """Store the rounded BF16 min and step used for quantization."""
    x=x.float()
    if rotate:
        x=x @ rotation(x.device)
    v=x.unflatten(-1,(-1,GROUP))
    low=v.amin(-1).bfloat16()
    high=v.amax(-1)
    step=((high-low.float()).clamp_min(0)/((1<<bits)-1)).bfloat16()
    q=((v-low.float().unsqueeze(-1))/step.float().clamp_min(1e-30).unsqueeze(-1))
    q=q.round().clamp_(0,(1<<bits)-1).to(torch.uint8)
    return pack_codes(q.flatten(-2),bits),torch.stack((low,step),dim=-1)


def expand_vectors(codes, params, bits, rotate=False):
    levels=unpack_codes(codes,bits).unflatten(-1,(-1,GROUP)).float()
    lo,step=params.float().unbind(-1)
    vals=(levels*step.unsqueeze(-1)+lo.unsqueeze(-1)).flatten(-2)
    if rotate:
        vals=vals @ rotation(vals.device).T
    return vals


@dataclass(frozen=True)
class Spec:
    k: int=4
    v: int=4
    center: bool=True
    rk: bool=True
    rv: bool=False

    def __post_init__(self):
        if self.k not in BITS or self.v not in BITS:
            raise ValueError("bits")

    @property
    def row_bytes(self):
        return (self.k+self.v)*DIM//8 + 2*2*2*(DIM//GROUP)

    def slots(self, n, l, h, extra, byte_cap):
        # Global budget, not an independently rounded per-head estimate.
        cost=HEADER*4+l*h*(4+BPS*(SINKS+extra+int(self.center)))
        normal=(byte_cap-cost)//self.row_bytes
        if normal<1:
            raise ValueError("insufficient bytes for metadata and protected tokens")
        return min(normal,(n-SINKS)*l*h)


@dataclass
class Image:
    header: torch.Tensor
    counts: torch.Tensor
    exact: torch.Tensor
    center: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    kparam: torch.Tensor
    vparam: torch.Tensor

    def parts(self):
        return tuple(getattr(self,key) for key in self.__dataclass_fields__)

    @property
    def size(self):
        return sum(t.nbytes for t in self.parts())

    def serialize(self):
        return torch.cat([x.contiguous().view(torch.uint8).reshape(-1).cpu() for x in self.parts()]).numpy().tobytes()

    def info(self):
        return self.fields(self.header)

    @staticmethod
    def fields(header):
        magic,n,l,h,extra,qk,qv,center,rk,rv,m,d,g,s,ver,flag=header.tolist()
        if (magic,d,g,s,ver,flag)!=(MAGIC,DIM,GROUP,SINKS,1,0):
            raise ValueError("invalid cache format")
        return n,l,h,extra,Spec(qk,qv,bool(center),bool(rk),bool(rv)),m

    @classmethod
    def parse(cls, data, device="cpu"):
        """Reopen from bytes only. No external per-document side information."""
        buf=torch.frombuffer(bytearray(data),dtype=torch.uint8)
        at=0
        def take(dtype,*size):
            import math
            nonlocal at
            stop=at+math.prod(size)*dtype.itemsize
            if stop>len(buf):
                raise ValueError("short cache")
            x=buf[at:stop].view(dtype).view(*size).clone()
            at=stop
            return x
        header=take(torch.int32,HEADER)
        n,l,h,extra,spec,m=cls.fields(header)
        if min(n,l,h,m)<1 or extra<0 or m>l*h*(n-SINKS):
            raise ValueError("bad dimensions")
        counts=take(torch.int32,l,h)
        if counts.min()<0 or counts.max()>n-SINKS or counts.sum()!=m:
            raise ValueError("invalid row counts")
        arrays=[counts,
                take(torch.bfloat16,l*h,SINKS+extra,2,DIM),
                take(torch.bfloat16,l*h if spec.center else 0,2,DIM),
                take(torch.uint8,m,DIM*spec.k//8),
                take(torch.uint8,m,DIM*spec.v//8)]
        arrays += [take(torch.bfloat16,m,DIM//GROUP,2) for _ in range(2)]
        if at!=len(data):
            raise ValueError("trailing bytes")
        return cls(header, *(t.to(device) for t in arrays))

    def rows(self):
        """Expand without any original positions. K already contains RoPE."""
        n,l,h,extra,spec,m=self.info()
        prot=SINKS+extra
        limits=self.counts.flatten().long()
        ids=torch.repeat_interleave(torch.arange(l*h,device=limits.device),limits,output_size=m)
        out=self.exact.new_empty((m+prot*l*h,2,DIM))
        fixed=torch.arange(prot,device=ids.device).expand(l*h,-1)
        start=(limits+prot).cumsum(0)-(limits+prot)
        x=start[:,None]+fixed+limits[:,None]*(fixed>=SINKS)
        out.index_copy_(0,x.flatten(),self.exact.flatten(0,1))
        target=torch.arange(m,device=ids.device)+prot*ids+SINKS
        for j,(codes,params,bits,rot) in enumerate(((self.k,self.kparam,spec.k,spec.rk),
                                                   (self.v,self.vparam,spec.v,spec.rv))):
            value=expand_vectors(codes,params,bits,rot)
            if spec.center:
                value+=self.center[:,j].index_select(0,ids).float()
            out[:,j].index_copy_(0,target,value.bfloat16())
        return out, self.counts+prot


def as_dense(kv):
    """Concatenate only once for all arms while the source is available."""
    return torch.stack([torch.stack([k[0],v[0]],dim=-2) for k,v in kv])


@torch.no_grad()
def encode(dense, mask, extra, spec, byte_cap):
    l,h,n=mask.shape
    if dense.shape!=(l,h,n+extra,2,DIM) or dense.dtype!=torch.bfloat16 or mask.dtype!=torch.bool:
        raise ValueError("unexpected cache or selection shape")
    normal=mask.clone()
    normal[...,:SINKS]=False
    src=normal.flatten().nonzero(as_tuple=True)[0]
    m=src.numel()
    if m!=spec.slots(n,l,h,extra,byte_cap) or not mask[...,:SINKS].all():
        raise ValueError("incorrect number of selected ordinary or protected rows")
    head=src//n
    flat_src=src+head*extra
    block=dense.view(l*h,n+extra,2,DIM)
    exact=torch.cat([block[:,:SINKS],block[:,n:]],dim=1)
    center=block[:,SINKS:n].mean(1,dtype=torch.float32).bfloat16() if spec.center else block.new_empty((0,2,DIM))
    vec=block.flatten(0,1).index_select(0,flat_src)
    if spec.center:
        vec=vec.float()-center.index_select(0,head).float()
    k,kparam=compress_vectors(vec[:,0],spec.k,spec.rk)
    v,vparam=compress_vectors(vec[:,1],spec.v,spec.rv)
    header=torch.tensor([MAGIC,n,l,h,extra,spec.k,spec.v,int(spec.center),int(spec.rk),int(spec.rv),
                         m,DIM,GROUP,SINKS,1,0],dtype=torch.int32,device="cpu")
    result=Image(header,normal.sum(-1,dtype=torch.int32),exact,center,k,v,kparam,vparam)
    assert result.size<=byte_cap
    if m<(n-SINKS)*l*h:
        assert byte_cap-result.size<spec.row_bytes
    return result


def materialize(images, capacity):
    """BF16 work buffer from compressed images alone, without source KV or masks."""
    from packed import Packed

    if not images or capacity<1:
        raise ValueError("empty cache batch or zero capacity")
    info=[image.info() for image in images]
    n,l,h,extra,_,_=info[0]
    if any(row[:4]!=(n,l,h,extra) for row in info):
        raise ValueError("batch has incompatible geometry")
    device=images[0].counts.device
    batch=len(images)
    p=Packed.__new__(Packed)
    p.n,p.h,p.l,p.d,p.seq=batch,h,l,DIM,n+extra
    p.offset=0
    p.capacity=capacity
    p.starts=torch.full((batch,1),n+extra,dtype=torch.long,device=device)
    p.ks,p.vs=[],[]
    decoded=[im.rows() for im in images]
    p.base=torch.stack([counts for _,counts in decoded],dim=1).reshape(l,batch*h)
    p.cu=torch.nn.functional.pad((p.base+capacity).cumsum(-1,dtype=torch.int32),(1,0))
    p.next=(p.cu[:,:-1]+p.base).long()
    p.top=p.base.amax(-1).tolist()
    partitions=p.base.view(l,batch,h).sum(-1).T.contiguous().tolist()
    split=[x.split(parts) for (x,_),parts in zip(decoded,partitions,strict=True)]
    lengths=p.cu[:,-1].tolist()
    for layer in range(l):
        joined=torch.cat([x[layer] for x in split])
        r=torch.arange(joined.size(0),device=device)
        offsets=torch.repeat_interleave(torch.arange(batch*h,device=device)*capacity,
                                        p.base[layer],output_size=len(r))
        dest=r+offsets
        for side,store in enumerate((p.ks,p.vs)):
            buf=joined.new_empty((lengths[layer],1,DIM))
            buf[:,0].index_copy_(0,dest,joined[:,side])
            store.append(buf)
    p.stored_bytes=sum(x.size(0) for x,_ in decoded)*BPS
    p.reserved_bytes=sum(lengths)*BPS
    p.meta_bytes=sum(x.nbytes for x in (p.cu,p.base,p.next,p.starts))
    return p

