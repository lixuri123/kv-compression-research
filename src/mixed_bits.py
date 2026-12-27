"""Equal-byte 3/8 bit value and key storage on *exactly* the uniform 4-bit positions.

The post-RoPE rows in each head are grouped by precision. No position array,
allocation ranks, questions, original BF16 rows or scores are needed to read.
"""
from dataclasses import dataclass
import math
import torch
import codec
from codec import BPS,DIM,GROUP,SINKS,compress_vectors,expand_vectors

MAGIC=0x31584D4B
HI=8
LO=3
MODES=("random","rank","error","risk","risk_shuffle","dispute","agreement")
FMT=(MAGIC,1,HI,LO,DIM,GROUP,SINKS,1)  # 1 = center both, rotate key only


def prioritise(mode,rank,distortion,opposition):
    """One float per selected entry. Only pre-question scores and measured quantization loss."""
    if mode not in MODES:raise ValueError(mode)
    if not rank.ndim==1 or rank.shape!=distortion.shape or rank.shape!=opposition.shape:raise ValueError("shape")
    if mode=="random":
        return torch.rand(rank.shape,generator=torch.Generator().manual_seed(122727)).to(rank.device)
    if mode=="rank":return rank
    if mode=="error":return distortion
    risk=rank.square()*distortion
    if mode=="risk":return risk
    if mode=="risk_shuffle":
        perm=torch.randperm(len(rank),generator=torch.Generator().manual_seed(32757))
        return risk[perm.to(rank.device)]
    # Test the direction of the evidence. Same measured cost, move bits toward
    # large vs small normalized disagreement between the two replay probes.
    if mode=="dispute":return risk*(1+3*opposition).square()
    return risk*(4-3*opposition).square()


def bitcost(original,k,v,center,bits):
    """Local first-order proxy with isotropic unit-variance queries. No output labels."""
    key=expand_vectors(*k,bits,True)
    val=expand_vectors(*v,bits,False)
    # Reproduce actual bfloat16 rounding after the per-head center is added.
    kq=(key+center[:,0]).bfloat16().float()
    vq=(val+center[:,1]).bfloat16().float()
    dk=(kq-original[:,0]).square().mean(-1)
    dv=(vq-original[:,1]).square().sum(-1)
    return dv+dk*(original[:,1]-center[:,1]).square().sum(-1)


def pick(utility,number):
    if not torch.isfinite(utility).all() or not 0<number<len(utility):raise ArithmeticError("priority")
    target=torch.zeros_like(utility,dtype=torch.bool)
    target[utility.topk(number,sorted=False).indices]=True
    return target


@dataclass
class DualImage:
    header:torch.Tensor
    counts:torch.Tensor
    exact:torch.Tensor
    center:torch.Tensor
    high:tuple
    low:tuple

    def parts(self):
        return [self.header,self.counts,self.exact,self.center,*self.high,*self.low]

    @property
    def size(self):return sum(t.nbytes for t in self.parts())

    def serialize(self):
        return torch.cat([x.contiguous().view(torch.uint8).flatten().cpu() for x in self.parts()]).numpy().tobytes()

    @staticmethod
    def fields(header):
        if header.shape!=(16,) or header.dtype!=torch.int32:raise ValueError("header")
        values=header.tolist()
        if tuple(values[:8])!=FMT:raise ValueError("format")
        n,l,h,extra,m,k,rowbytes,reserved=values[8:]
        if not (rowbytes==160 and not reserved and 5<=m<=(n-SINKS)*l*h and 0<k==m//5 and
                SINKS<n<=32767 and 0<l<=512 and 0<h<=256 and 0<=extra<=256):
            raise ValueError("shape or byte budget")
        return n,l,h,extra,m,k

    @classmethod
    def parse(cls,data,device="cpu"):
        buf=torch.frombuffer(bytearray(data),dtype=torch.uint8)
        at=0
        def take(dtype,*shape):
            nonlocal at
            stop=at+math.prod(shape)*dtype.itemsize
            if stop>len(buf):raise ValueError("truncated")
            t=buf[at:stop].view(dtype).view(*shape).clone()
            at=stop
            return t
        header=take(torch.int32,16)
        n,l,h,extra,m,k=cls.fields(header)
        counts=take(torch.int16,l,h,2)
        if (counts.min()<0 or counts.sum(-1).max()>n-SINKS or counts.sum()!=m or counts[...,0].sum()!=k):
            raise ValueError("wrong head sizes")
        exact=take(torch.bfloat16,l*h,SINKS+extra,2,DIM)
        center=take(torch.bfloat16,l*h,2,DIM)
        groups=[]
        for total,bits in ((k,HI),(m-k,LO)):
            a=[take(torch.uint8,total,DIM*bits//8) for _ in range(2)]
            a+=[take(torch.bfloat16,total,DIM//GROUP,2) for _ in range(2)]
            groups.append(tuple(t.to(device) for t in a))
        if at!=len(buf):raise ValueError("spare bytes")
        return cls(header,counts.to(device),exact.to(device),center.to(device),*groups)

    def rows(self):
        n,l,h,extra,m,k=self.fields(self.header)
        dev=self.counts.device
        head=torch.arange(l*h,device=dev)
        lengths=self.counts.reshape(-1,2).long()
        allrows=lengths.sum(-1)
        total=allrows+SINKS+extra
        starts=total.cumsum(0)-total
        out=self.exact.new_empty((m+l*h*(SINKS+extra),2,DIM))
        fixed=torch.arange(SINKS+extra,device=dev)[None,:]
        to=starts[:,None]+fixed+(fixed>=SINKS)*allrows[:,None]
        out.index_copy_(0,to.flatten(),self.exact.flatten(0,1))
        for j,(group,bits,size) in enumerate(((self.high,HI,k),(self.low,LO,m-k))):
            ids=torch.repeat_interleave(head,lengths[:,j],output_size=size)
            src=lengths[:,j].cumsum(0)-lengths[:,j]
            local=starts+SINKS-src+(lengths[:,0] if j else 0)
            target=torch.arange(size,device=dev)+local[ids]
            for col in (0,1):
                val=expand_vectors(group[col],group[2+col],bits,col==0)
                out[:,col].index_copy_(0,target,(val+self.center[ids,col]).bfloat16())
        return out,total.view(l,h).int()


@torch.no_grad()
def images(dense,mask,extra,cap,importance,opposition,modes=MODES):
    """Generate alternatives with identical retained rows and group counts."""
    l,h,n=mask.shape
    if dense.shape!=(l,h,n+extra,2,DIM) or dense.dtype!=torch.bfloat16 or not mask[...,:SINKS].all():
        raise ValueError("cache")
    if n>32767 or importance.shape!=mask.shape or opposition.shape!=mask.shape:raise ValueError("input shape")
    spec=codec.Spec()
    m=spec.slots(n,l,h,extra,cap)
    protected=mask.clone()
    protected[...,:SINKS]=False
    idx=protected.flatten().nonzero(as_tuple=True)[0]
    if len(idx)!=m or m<5 or spec.row_bytes!=160:raise ValueError("unexpected budget")
    head=idx//n
    rank=importance.flatten()[idx].float()
    conflict=opposition.flatten()[idx].float()
    if not 0<=conflict.min()<=conflict.max()<=1 or rank.min()<0:raise ValueError("score bounds")
    block=dense.reshape(l*h,n+extra,2,DIM)
    exact=torch.cat([block[:,:SINKS],block[:,n:]],dim=1)
    center=block[:,SINKS:n].mean(1,dtype=torch.float32).bfloat16()
    centers=center[head].float()
    orig=block.flatten(0,1)[idx+head*extra].float()
    vec=orig-centers
    versions=[]
    costs=[]
    for bits in (HI,LO):
        k=compress_vectors(vec[:,0],bits,True)
        v=compress_vectors(vec[:,1],bits,False)
        costs.append(bitcost(orig,k,v,centers,bits))
        versions.append((k[0],v[0],k[1],v[1]))
    benefit=(costs[1]-costs[0]).clamp_min(0)
    hi=m//5
    header=torch.tensor([*FMT,n,l,h,extra,m,hi,160,0],device="cpu",dtype=torch.int32)
    for mode in modes:
        value=prioritise(mode,rank,benefit,conflict)
        upgrade=pick(value,hi)
        counts=[]
        contents=[]
        for group,q in zip((upgrade,~upgrade),versions):
            where=group.nonzero(as_tuple=True)[0]
            counts.append(torch.bincount(head[where],minlength=l*h))
            contents.append(tuple(v.index_select(0,where) for v in q))
        counts=torch.stack(counts,dim=1).view(l,h,2).short()
        obj=DualImage(header,counts,exact,center,*contents)
        uniform=64+l*h*(4+BPS*(SINKS+extra+1))+m*160
        if not obj.size<=uniform<=cap or uniform-obj.size!=32*(m%5):raise ValueError("wrong serialized size")
        yield mode,obj,upgrade,dict(high=hi,normal=m,uniform_bytes=uniform,
              gap_average=float(conflict[upgrade].mean()),importance_average=float(rank[upgrade].mean()),
              risk_covered=float((rank[upgrade].square()*benefit[upgrade]).sum()/(rank.square()*benefit).sum().clamp_min(1e-16)))

