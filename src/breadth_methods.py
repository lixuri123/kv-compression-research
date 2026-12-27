"""Paired equal-cost variants below two bits per coordinate."""
import math
import hashlib
import numpy as np
import torch
from cpu_decode import Store
from candidates import select
from precision_stress import cap
import breadth_codec as fmt


# Alphabet sizes, so (4,2) represents a two-bit key and a one-bit value.
KK=(4,4);BB=(2,2);KB=(4,2);BK=(2,4);TT=(3,3)
UNIFORM={"ls":KK,"norm":KK,"dual":KK,"ternary":TT,"binary":BB,
         "more_key":KB,"more_value":BK,"key_ternary":(3,4),"value_ternary":(4,3)}
SPLIT=("angular","angular_shuffle","headmean")
MIX=("rank","reverse","shuffle","rd1","rd2")
ALL=tuple(UNIFORM)+SPLIT+MIX
FACTORS=(64,128)
ARMS=("full",)+tuple(f"{f}.{x}" for f in FACTORS for x in ALL)
SAME=("more_key","more_value",*SPLIT,"rank","reverse","shuffle")
PRIMARY=[(f"{f}.angular",f"{f}.{ref}") for f in FACTORS for ref in
            ("norm","more_key","more_value","angular_shuffle","headmean")]
SECONDARY=[(f"{f}.{t}",f"{f}.norm") for f in FACTORS for t in
            ("binary","ternary","key_ternary","value_ternary","dual","ls","rank","rd1","rd2")]


def optimum(z,avail,power):
    """Best prefix budget for a two-level Gaussian explained-exponent proxy.

    Every location has importance z^power. A binary pair costs 36 and a
    four-level pair costs 68. Use prefix sums over a sorted, common ranking.
    """
    if not z.ndim==1 or z.numel()==0 or avail<36 or power not in (1,2):
        raise ValueError("capacity")
    maxrows=min(len(z),avail//36)
    if z.numel()>maxrows:z=z.topk(maxrows).values
    else:z=z.sort(descending=True).values
    cumulative=torch.cat([torch.zeros(1,dtype=torch.float64),z.double().pow(power).cumsum(0)])
    hi=torch.arange(min(maxrows,avail//68)+1)
    total=torch.div(avail-32*hi,36,rounding_mode="floor").clamp_max(maxrows)
    good=total>=hi
    hi=hi[good];total=total[good]
    # Fraction of the variance explained by conditional Gaussian centroids.
    q=fmt.levels(2).double().tolist()
    splits=[-math.inf]+[(u+v)/2 for u,v in zip(q,q[1:])]+[math.inf]
    score2=sum(level**2*(math.erf(right/math.sqrt(2))-math.erf(left/math.sqrt(2)))*.5
               for left,right,level in zip(splits[:-1],splits[1:],q,strict=True))
    score1=2/math.pi
    best=(score1*cumulative[total]+(score2-score1)*cumulative[hi]).argmax()
    return int(total[best]),int(hi[best])


def contrast(z):
    """Estimated gain from 1 extra bit allocated to K rather than V.

    With zero-mean isotropic unit-variance query coordinates, relative logit
    mean squared error is ||K'-K||^2/d. Compare that with relative V error.
    Both residuals are measured on actual rounded scales in rotated space.
    """
    def errors(b):
        err=[]
        for col,fit in enumerate(("norm","ls")):
            x=z[:,col]
            code,scale=fmt.codes(x,b,fit)
            estimate=fmt.table(b)[fmt.unpack(code,b).long()]*scale.float()[:,None]
            e=(estimate-x).square().sum(-1)
            err.append(e/(128 if col==0 else x.square().sum(-1).clamp_min(1e-12)))
        return torch.stack(err,1)
    marginal=errors(2)-errors(4)
    return marginal[:,0]-marginal[:,1]


def groups(assign,counts,mode):
    if mode=="angular":return assign>0
    if mode not in ("angular_shuffle","headmean"):raise ValueError(mode)
    if assign.numel()!=int(counts.sum()):raise ValueError("position count")
    rng=torch.Generator().manual_seed(9401)
    out=[]
    for z in assign.split(counts.flatten().tolist()):
        if mode=="angular_shuffle":out.append(z[torch.randperm(len(z),generator=rng)]>0)
        else:out.append(torch.full(z.shape,bool(len(z) and z.mean()>0),dtype=torch.bool))
    return torch.cat(out)


def plan(scores,remaining,method):
    if method in UNIFORM:
        k=UNIFORM[method]
        n=remaining//fmt.price(k)
        return n,n,(k,k)
    if method in SPLIT:return remaining//52,None,(KB,BK)
    if method in MIX:
        if method in ("rd1","rd2"):
            n,r=optimum(scores[...,4:].flatten(),remaining,int(method[-1]))
        else:n=remaining//52;r=n//2
        return n,r,(KK,BB)
    raise ValueError(method)


def allocate(method,scores,n_high,mask,angles=None):
    s=scores[mask]
    if method in UNIFORM:return torch.ones(len(s),dtype=torch.bool)
    if method in SPLIT:return groups(angles,mask.sum(-1),method)
    if method=="shuffle":
        s=torch.rand(s.shape,generator=torch.Generator().manual_seed(9401))
    if method=="reverse":s=-s
    out=torch.zeros(len(s),dtype=torch.bool)
    out[s.topk(n_high,sorted=False).indices]=True
    return out


def prepare(x,arms=ARMS):
    s=x["plus"]
    source=x["rows"]
    l,h,n=s.shape
    if arms[0]!="full" or len(set(arms))!=len(arms) or any(z not in ARMS for z in arms):
        raise ValueError("design")
    ctx=fmt.Prepared(source,s)
    size=l*h*n*512
    states=[Store(source[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    info=[dict(arm="full",bytes=size,limit=size,high=0,regular=l*h*(n-4),slots=l*h*n,sha="")]
    masks=[];highmaps=[];previous=None
    for tag in arms[1:]:
        factor,method=tag.split(".")
        limit=cap(n,l*h,int(factor))
        m,count,kinds=plan(s,limit-ctx.overhead,method)
        if m!=previous:
            mask=select(s,m+l*h*4)
            mask[...,:4]=False
            z=ctx.selected(mask)
            previous=m
            angles=None
        if method in SPLIT and angles is None:angles=contrast(z)
        choice=allocate(method,s,count,mask,angles)
        rule=method if method in ("ls","dual") else "norm"
        wire=ctx.create(mask,choice,kinds,rule,limit,z)
        y,lengths,start=fmt.open_stream(wire)
        if not torch.equal(lengths,mask.sum(-1)+12) or start!=n+8 or len(wire)>limit or len(y)!=m+12*l*h:
            raise ValueError("layout mismatch")
        states.append(Store(y,lengths,start))
        row=dict(arm=tag,bytes=len(wire),limit=limit,slots=len(y),regular=m,high=int(choice.sum()),
                 sha=hashlib.sha256(wire).hexdigest())
        if method in SPLIT:row["proxy"]=float(((choice.float()-.5)*angles).mean())
        info.append(row)
        high=torch.zeros_like(mask)
        high[mask]=choice
        masks.append(np.packbits(mask.numpy(),axis=-1,bitorder="little"))
        highmaps.append(np.packbits(high.numpy(),axis=-1,bitorder="little"))
    return states,info,np.stack(masks),np.stack(highmaps)


def measure(queries,x,states,masks,arms=ARMS):
    """Real-query diagnostic after free answers. All arms here have identical positions.

    Historical rows may be permuted by precision. Comparing sums of softmax
    outputs is order invariant. Exclude the final eight restoration positions.
    """
    n=x["plus"].size(2)
    out={}
    for f in FACTORS:
        keys=[f"{f}.{k}" for k in SAME if f"{f}.{k}" in arms]
        if not keys:continue
        idx=arms.index(keys[0])
        m=masks[idx-1]
        if not all(np.array_equal(masks[arms.index(k)-1],m) for k in keys):raise ValueError("unequal selection")
        take=torch.from_numpy(np.unpackbits(m,axis=-1,bitorder="little",count=n)).bool()
        take[...,:4]=True
        use=torch.nn.functional.pad(take,(0,8),value=True)
        ref=x["rows"][use]
        lengths=use.sum(-1).flatten()
        if any(not torch.equal(states[arms.index(k)].counts.flatten(),lengths) for k in keys):
            raise ValueError("group lengths")
        start=lengths.cumsum(0)-lengths
        stats=torch.empty(len(keys),len(lengths))
        for heads in lengths.argsort().split(12):
            count=lengths[heads]-8
            loc=torch.arange(int(count.max()))[None,:]
            valid=loc<count[:,None]
            index=start[heads,None]+loc.clamp(max=count[:,None]-1)
            q=queries[heads]
            def read(rows):
                v=rows[index].float()
                a=torch.bmm(q,v[:,:,0].transpose(1,2))/math.sqrt(128)
                a.masked_fill_(~valid[:,None],-torch.inf)
                return torch.bmm(a.softmax(-1),v[:,:,1])
            orig=read(ref)
            energy=orig.square().mean((1,2)).clamp_min(1e-12)
            for j,k in enumerate(keys):
                y=read(states[arms.index(k)].rows)
                stats[j,heads]=(orig-y).square().mean((1,2))/energy
        if not torch.isfinite(stats).all():raise ArithmeticError("nonfinite reads")
        for key,d in zip(keys,stats,strict=True):out[key]=d.numpy()
    return out
