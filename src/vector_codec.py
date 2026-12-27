"""Single scale per vector. Post-RoPE compressed rows use fixed bits per pair.

For a budget of five bits per K/V coordinate pair, assign one more bit
to the key or to the value per KV head. A signed count records that
orientation, with no per-row flag or sparse position list.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import torch
from codec import SINKS, DIM, BPS, rotation, pack_codes, unpack_codes
from candidates import select

MAGIC=0x32564B43
VERSION=1


@lru_cache(maxsize=4)
def levels(bits):
    """Lloyd-Max scalar levels for a zero-mean unit Gaussian, shared globally."""
    if bits not in (2,3,4):raise ValueError("expected 2 to 4 bits")
    n=2**bits
    x=[-2.5+5*(i+.5)/n for i in range(n)]
    def density(t):return math.exp(-.5*t*t)/math.sqrt(2*math.pi)
    def cdf(t):return .5*(1+math.erf(t/math.sqrt(2)))
    for _ in range(2048):
        cuts=[-math.inf]+[(a+b)/2 for a,b in zip(x,x[1:])]+[math.inf]
        y=[(density(a)-density(b))/(cdf(b)-cdf(a)) for a,b in zip(cuts,cuts[1:])]
        diff=max(abs(a-b) for a,b in zip(x,y))
        x=y
        if diff<1e-12:break
    return torch.tensor(x,dtype=torch.float32)


def encode_matrix(rotated,bits):
    # Rows already centered and rotated. Fit a scale to the chosen discrete
    # direction instead of storing four sets of per-group min and max.
    codebook=levels(bits).to(rotated.device)
    threshold=(codebook[1:]+codebook[:-1])*.5
    rms=rotated.square().mean(-1,keepdim=True).sqrt().clamp_min_(1e-16)
    idx=torch.bucketize((rotated/rms).contiguous(),threshold)
    centers=codebook[idx]
    gain=((rotated*centers).sum(-1)/centers.square().sum(-1)).bfloat16()
    return pack_codes(idx.byte(),bits),gain


def decode_matrix(code,gain,bits):
    idx=unpack_codes(code,bits).long()
    z=levels(bits).to(code.device)[idx]*gain.float()[:,None]
    return z@rotation(code.device).T


def slot_bytes(k,v):return 16*(k+v)+4


def cost(lh,extra):return 64+lh*(4+BPS*(SINKS+extra+1))


def geometry(shape,k,v,extra,cap):
    l,h,n=shape
    if k not in (2,3,4) or v not in (2,3,4) or k<v or extra not in (0,8):raise ValueError("bad codec geometry")
    ordinary=(cap-cost(l*h,extra))//slot_bytes(k,v)
    if not 0<ordinary<=(n-SINKS)*l*h:raise ValueError("budget")
    return ordinary


@dataclass
class VectorImage:
    header:torch.Tensor
    # Positive or zero count means high precision K, negative means high precision V.
    counts:torch.Tensor
    exact:torch.Tensor
    centers:torch.Tensor
    blocks:tuple

    def parts(self):return [self.header,self.counts,self.exact,self.centers,*self.blocks]

    @property
    def size(self):return sum(t.nbytes for t in self.parts())

    def serialize(self):
        return b"".join(t.cpu().contiguous().view(torch.uint8).numpy().tobytes() for t in self.parts())

    @staticmethod
    def fields(header):
        magic,version,l,h,n,extra,d,sink,lo,hi,m,*rest=header.tolist()
        if ((magic,version,d,sink)!=(MAGIC,VERSION,DIM,SINKS) or any(rest) or
                not (0<l<=512 and 0<h<=256 and extra in (0,8) and 2<=lo<=hi<=4 and 1<=m<=(n-SINKS)*l*h)):
            raise ValueError("invalid vector format")
        return l,h,n,extra,lo,hi,m

    @classmethod
    def parse(cls,data,device="cpu"):
        buf=torch.frombuffer(bytearray(data),dtype=torch.uint8)
        at=0
        def take(typ,*shape):
            nonlocal at
            stop=at+math.prod(shape)*typ.itemsize
            if stop>len(data):raise ValueError("truncated vector stream")
            val=buf[at:stop].view(typ).reshape(*shape).clone()
            at=stop
            return val
        header=take(torch.int32,16)
        l,h,n,extra,lo,hi,m=cls.fields(header)
        if len(data)!=cost(l*h,extra)+m*slot_bytes(hi,lo):raise ValueError("vector stream length")
        counts=take(torch.int32,l,h)
        ct=counts.long()
        lengths=torch.where(ct<0,-ct-1,ct)
        if lengths.sum()!=m or lengths.max()>n-SINKS or (lo==hi and ct.min()<0):
            raise ValueError("vector stream counts")
        exact=take(torch.bfloat16,l*h,SINKS+extra,2,DIM)
        centers=take(torch.bfloat16,l*h,2,DIM)
        blocks=[]
        for swap in (False,True):
            size=int(lengths[(ct<0)==swap].sum())
            for bits in ((lo,hi) if swap else (hi,lo)):
                blocks.extend([take(torch.uint8,size,16*bits),take(torch.bfloat16,size)])
        if at!=len(data): raise ValueError("vector trailing bytes")
        return cls(header,counts.to(device),exact.to(device),centers.to(device),tuple(t.to(device) for t in blocks))

    def rows(self):
        l,h,n,extra,lo,hi,m=self.fields(self.header)
        count=self.counts.flatten().long()
        swapped=count<0
        length=torch.where(swapped,-count-1,count)
        size=length+extra+SINKS
        start=size.cumsum(0)-size
        out=self.exact.new_empty((int(size.sum()),2,DIM))
        where=torch.arange(extra+SINKS,device=count.device)[None]
        idx=start[:,None]+where+(where>=SINKS)*length[:,None]
        out.index_copy_(0,idx.flatten(),self.exact.flatten(0,1))
        for swap in (0,1):
            use=torch.where(swapped==swap,length,0)
            number=self.blocks[4*swap].size(0)
            if number==0:continue
            ids=torch.repeat_interleave(torch.arange(l*h,device=count.device),use,output_size=number)
            offsets=start+SINKS-use.cumsum(0)+use
            at=torch.arange(number,device=ids.device)+offsets[ids]
            for col,bits in enumerate(((lo,hi) if swap else (hi,lo))):
                i=4*swap+col*2
                v=decode_matrix(self.blocks[i],self.blocks[i+1],bits)
                out[:,col].index_copy_(0,at,(v+self.centers[ids,col]).bfloat16())
        return out,size.reshape(l,h).int()


class Encoder:
    """Temporary compressor, discarded before serving. Reads only the document and score."""
    def __init__(self,dense,score,k,v,extra,cap):
        l,h,n=score.shape
        if dense.shape!=(l,h,n+extra,2,DIM) or dense.dtype!=torch.bfloat16:raise ValueError("row source")
        m=geometry(score.shape,k,v,extra,cap)
        self.mask=select(score,m+l*h*SINKS)
        ordinary=self.mask.clone()
        ordinary[...,:SINKS]=False
        index=ordinary.flatten().nonzero(as_tuple=True)[0]
        if len(index)!=m:raise ValueError("slot count")
        self.owner=index//n
        self.lengths=ordinary.sum(-1,dtype=torch.int32)
        self.header=torch.tensor([MAGIC,VERSION,l,h,n,extra,DIM,SINKS,v,k,m,0,0,0,0,0],dtype=torch.int32)
        self.k,self.v,self.cap=k,v,cap
        d=dense.reshape(l*h,n+extra,2,DIM)
        self.exact=torch.cat((d[:,:SINKS],d[:,n:]),dim=1)
        self.centers=d[:,SINKS:n].mean(1,dtype=torch.float32).bfloat16()
        source=d.flatten(0,1)[index+self.owner*extra]
        rotated=(source.float()-self.centers[self.owner].float())@rotation(dense.device)
        self.codes={(col,b):encode_matrix(rotated[:,col],b) for b in sorted({k,v}) for col in (0,1)}

    def image(self,swap=False):
        if isinstance(swap,bool):swap=torch.full_like(self.lengths,swap,dtype=torch.bool)
        if swap.dtype!=torch.bool or swap.shape!=self.lengths.shape:raise ValueError("orientation")
        if self.k==self.v and swap.any():raise ValueError("redundant orientation")
        code=torch.where(swap,-self.lengths-1,self.lengths)
        change=swap.flatten()[self.owner]
        blocks=[]
        for flag in (False,True):
            sub=(change==flag).nonzero(as_tuple=True)[0]
            for col,b in enumerate(((self.v,self.k) if flag else (self.k,self.v))):
                c,s=self.codes[col,b]
                blocks.extend([c.index_select(0,sub),s.index_select(0,sub)])
        result=VectorImage(self.header,code,self.exact,self.centers,tuple(blocks))
        if not 0<=self.cap-result.size<slot_bytes(self.k,self.v):raise ArithmeticError("vector capacity")
        return result

