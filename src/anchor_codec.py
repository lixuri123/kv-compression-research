"""Account separately for attention sinks, learned positions and ordinary rows.

The decoder is entirely agnostic to the prefill, scores, task and scale fitting rule.
The image uses a single shared byte buffer. Parts are views; they own no dense rows.
"""
from dataclasses import dataclass
import math
import torch
from candidates import select
from codec import rotation,DIM,BPS,SINKS,unpack_codes
from vector_codec import levels,encode_matrix,slot_bytes

MAGIC=0x334B5641
VERSION=1
FIXED=(2,3,4,16)


@dataclass(frozen=True)
class Layout:
    sinks:int=4
    restore:int=4
    k:int=2
    v:int=2

    def __post_init__(self):
        if self.sinks not in FIXED or self.restore not in FIXED+(0,):
            raise ValueError("protected precision")
        if self.k not in (2,3,4) or self.v not in (2,3,4):raise ValueError("ordinary precision")

    @property
    def tail(self):return 8 if self.restore else 0

    @property
    def price(self):return slot_bytes(self.k,self.v)

    @staticmethod
    def fixed(b):
        if b==16:return BPS
        return slot_bytes(b,b) if b else 0

    def overhead(self,heads):
        return 64+heads*(4+BPS+SINKS*self.fixed(self.sinks)+self.tail*self.fixed(self.restore))

    def slots(self,shape,limit):
        l,h,n=shape
        num=(limit-self.overhead(l*h))//self.price
        if not 0<num<=(n-SINKS)*l*h:raise ValueError("cannot spend this byte budget")
        return num


def encode_pair(pair,index,rule="ls"):
    """Flattened [rows,2,128]. Compute scale alternatives on the same indices."""
    if rule not in ("ls","norm","dual"):raise ValueError("unknown key fit")
    parts=[]
    x=pair.float()@rotation(pair.device)
    for i,b in enumerate(index):
        stream,gain=encode_matrix(x[:,i],b)
        if i==0 and rule!="ls":
            code=levels(b)[unpack_codes(stream,b).long()]
            squared=x[:,i].square().sum(-1)
            if rule=="norm":
                gain=(squared/code.square().sum(-1)).sqrt().bfloat16()
            else:
                # Make the key error orthogonal to the source vector.
                gain=(squared/(x[:,i]*code).sum(-1).clamp_min(1e-30)).bfloat16()
        parts.extend((stream,gain))
    return tuple(parts)


def fixed_encoder(x,b):
    if not b:return ()
    x=x.reshape(-1,2,DIM)
    if b==16:return (x.contiguous(),)
    return encode_pair(x,(b,b))


def decode_pair(parts,index):
    if len(parts)==1:return parts[0].float()
    sides=[]
    for j,b in enumerate(index):
        code,gain=parts[2*j:2*j+2]
        sides.append(levels(b)[unpack_codes(code,b).long()]*gain.float()[:,None])
    return torch.stack(sides,1)@rotation(torch.device("cpu")).T


@dataclass
class Image:
    raw:torch.Tensor
    fields:Layout
    n:int
    lengths:torch.Tensor
    centers:torch.Tensor
    sinks:tuple
    tail:tuple
    ordinary:tuple

    @property
    def size(self):return self.raw.numel()

    def serialize(self):return self.raw.numpy().tobytes()

    @staticmethod
    def parse(buf):
        if isinstance(buf,bytes):buf=bytearray(buf)
        if not isinstance(buf,bytearray) or len(buf)<64:raise ValueError("incomplete input")
        raw=torch.frombuffer(buf,dtype=torch.uint8)
        at=0
        def take(dtype,*shape):
            nonlocal at
            off=at+math.prod(shape)*dtype.itemsize
            if off>len(buf):raise ValueError("stream short")
            out=raw[at:off].view(dtype).reshape(*shape)
            at=off
            return out
        magic,ver,l,h,n,d,lead,b,r,k,v,m,*zero=take(torch.int32,16).tolist()
        if ((magic,ver,d,lead)!=(MAGIC,VERSION,DIM,SINKS) or any(zero)
                or not (1<=l<=512 and 1<=h<=128 and 1<=m<=(n-SINKS)*l*h)):
            raise ValueError("header")
        policy=Layout(b,r,k,v)
        if len(buf)!=policy.overhead(l*h)+m*policy.price:raise ValueError("size")
        counts=take(torch.int32,l,h)
        if int(counts.sum())!=m or int(counts.min())<0 or int(counts.max())>n-SINKS:
            raise ValueError("counts")
        centers=take(torch.bfloat16,l*h,2,d)
        def pair(count,a,b):
            if not count:return ()
            if a==b==16:return (take(torch.bfloat16,count,2,d),)
            blocks=[]
            for j in (a,b):blocks.extend([take(torch.uint8,count,16*j),take(torch.bfloat16,count)])
            return tuple(blocks)
        sinks=pair(l*h*SINKS,b,b)
        tail=pair(l*h*policy.tail,r,r)
        ordinary=pair(m,k,v)
        if at!=len(buf):raise ValueError("trailing bytes")
        return Image(raw,policy,n,counts,centers,sinks,tail,ordinary)

    def rows(self,dtype=torch.bfloat16):
        cfg=self.fields
        lengths=self.lengths.flatten().long()
        group=len(lengths)
        count=lengths+cfg.tail+SINKS
        start=count.cumsum(0)-count
        out=torch.empty(int(count.sum()),2,DIM,dtype=dtype)
        def fixed(stream,b,indices):
            x=decode_pair(stream,(b,b)).to(dtype)
            out.index_copy_(0,indices.flatten(),x)
        fixed(self.sinks,cfg.sinks,start[:,None]+torch.arange(SINKS))
        if cfg.tail:fixed(self.tail,cfg.restore,(start+lengths+SINKS)[:,None]+torch.arange(cfg.tail))
        owner=torch.repeat_interleave(torch.arange(group),lengths)
        base=torch.arange(len(owner))+owner*(cfg.tail+SINKS)+SINKS
        x=decode_pair(self.ordinary,(cfg.k,cfg.v))+self.centers[owner].float()
        out.index_copy_(0,base,x.to(dtype))
        return out,count.int().view_as(self.lengths)


def encode(x,scores,cfg,limit,rule="ls",restrict=None):
    """Always receives the unpruned source, possibly followed by the trained prefix.

    Keeping fewer rows than capacity is restricted to the same-mask negative control.
    """
    l,h,n=scores.shape
    if (x.dtype!=torch.bfloat16 or x.shape not in ((l,h,n+8,2,DIM),(l,h,n,2,DIM))
        or x.shape[2]<n+cfg.tail or x.device.type!="cpu" or scores.device.type!="cpu"):
        raise ValueError("incompatible KV")
    count=cfg.slots(scores.shape,limit)
    if restrict is not None:
        if not 0<restrict<=count:raise ValueError("invalid paired mask size")
        count=restrict
    mask=select(scores,count+l*h*SINKS)
    rows=mask.clone();rows[...,:SINKS]=False
    owner=rows.flatten().nonzero(as_tuple=True)[0]//n
    if len(owner)!=count:raise ValueError("slot count")
    header=torch.tensor([MAGIC,VERSION,l,h,n,DIM,SINKS,cfg.sinks,cfg.restore,cfg.k,cfg.v,count,0,0,0,0],
                        dtype=torch.int32)
    counts=rows.sum(-1,dtype=torch.int32)
    center=x[:,:,SINKS:n].mean(2,dtype=torch.float32).bfloat16().reshape(l*h,2,DIM)
    fixed=fixed_encoder(x[:,:,:SINKS],cfg.sinks)
    tail=fixed_encoder(x[:,:,n:n+cfg.tail],cfg.restore)
    orig=x[:,:,:n][rows].float()-center[owner].float()
    ordinary=encode_pair(orig,(cfg.k,cfg.v),rule)
    parts=[header,counts,center,*fixed,*tail,*ordinary]
    buf=bytearray(b"".join(p.contiguous().view(torch.uint8).numpy().tobytes() for p in parts))
    image=Image.parse(buf)
    if image.size>limit or (restrict is None and limit-image.size>=cfg.price):raise ValueError("capacity")
    return image,mask
