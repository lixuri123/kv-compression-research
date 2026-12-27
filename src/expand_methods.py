"""Fixed byte ceiling for a fresh screening panel. No task or question arguments."""
import hashlib
import math
import numpy as np
import torch

import codec
import fit_methods as fit
import anchor_codec as ac
import channel_codec as channel
from candidates import select
from cpu_decode import Store
from precision_stress import cap
from vector_codec import levels

BUDGET=(20,32,64,128)
SAME=("ls","norm","dual","peak","permutation","headmean","neighbor","prior","sphere")
TRACE=SAME
CONTROL=("bf.gm","bf.plus","bf.plusgm","ref.channel")
MORE=("ref.exact22","code.balanced_peak",*("code."+k for k in SAME))
def comparisons(b):
    if b==20:return CONTROL+("ref.rot44",)
    if b==32:return CONTROL+("ref.rot44","ref.v32","code.norm","code.peak")
    return CONTROL+MORE


ARMS=("full",)+tuple(f"{b}.{item}" for b in BUDGET for item in comparisons(b))
PRIMARY=("20.ref.rot44","32.ref.rot44","64.code.peak","128.code.peak")
FORECAST=("ls","norm","dual","headmean","permutation","neighbor","sphere")
MAX_STEPS=12


def neighbors(values,scores,counts):
    """Swap adjacent multipliers by replay score within each head. Leave an odd last item alone."""
    if len(values)!=len(scores) or len(scores)!=int(counts.sum()):raise ValueError("heads")
    current=0
    out=torch.empty_like(values)
    for m in counts.flatten().tolist():
        order=scores[current:current+m].argsort(stable=True,descending=True)
        swap=order.clone()
        even=m-m%2
        if even:swap[:even]=order[:even].view(-1,2).flip(1).flatten()
        out[current+order]=values[current+swap]
        current+=m
    return out


def prior_multiplier(scale,err,after,norm):
    """Use the norm-preserving gain as prior when the replay projection is weak."""
    if not (err.shape==scale.shape==after.shape==norm.shape and torch.isfinite(scale).all()
        and (err>=0).all() and (after>=0).all() and (after<=err+1e-5).all()):
        raise ValueError("invalid replay fit")
    weight=(after/err.clamp_min(1e-12)).clamp(0,1).sqrt()
    # If the projection is already exact there is no correction information.
    weight=torch.where(err<=1e-12,torch.zeros_like(weight),weight)
    return (scale+weight*(norm-1.)).clamp(.75,1.35)


def calibrated(x,method,num,cache,limit):
    key=(num,"plus")
    if key not in cache:cache[key]=ac.encode(x["rows"],x["plus"],ac.Layout(),limit)
    base,mask=cache[key]
    src=mask.clone();src[...,:4]=False
    gain=x["scale"][src]
    if method=="neighbor":
        alpha=neighbors(gain,x["plus"][src],base.lengths)
    elif method=="prior":
        idx=torch.repeat_interleave(torch.arange(base.lengths.numel()),base.lengths.flatten().long())
        keys=x["rows"][:,:,:base.n,0][src].float()-base.centers[idx,0].float()
        s=levels(2)[codec.unpack_codes(base.ordinary[0],2).long()]
        decoded=s.norm(dim=-1)*base.ordinary[1].float()
        nm=keys.norm(dim=-1)/decoded.clamp_min(1e-16)
        nm=torch.where(decoded==0,torch.ones_like(nm),nm)
        alpha=prior_multiplier(gain,x["residual"][src],x["fitted"][src],nm)
    else:raise ValueError("unknown matching")
    img=ac.Image.parse(base.serialize())
    img.ordinary[1].copy_(img.ordinary[1].float()*alpha)
    if not all(torch.equal(img.ordinary[i],base.ordinary[i]) for i in (0,2,3)):
        raise ArithmeticError("code changed")
    return img.serialize(),mask


def make(x,tag,cache):
    factor,form,method=fit.unpack_label(tag)
    s=x["plus"]
    l,h,n=s.shape
    limit=cap(n,l*h,factor)
    if form=="ref":
        if method=="channel":
            wire,mask=channel.encode(x["rows"],s,limit)
            y,count,start=channel.decode(wire)
        elif method=="rot44":
            cfg=codec.Spec(4,4,True,True,False)
            mask=select(s,cfg.slots(n,l,h,8,limit)+4*l*h)
            wire=codec.encode(x["rows"],mask,8,cfg,limit).serialize()
            decoded=codec.Image.parse(wire)
            y,count=decoded.rows()
            start=decoded.info()[0]+decoded.info()[3]
        elif method in ("v32","exact22"):
            policy=ac.Layout(16,16,3 if method=="v32" else 2,2)
            img,mask=ac.encode(x["rows"],s,policy,limit)
            wire=img.serialize()
            decoded=ac.Image.parse(wire)
            y,count=decoded.rows()
            start=decoded.n+decoded.fields.tail
        else:raise ValueError("invalid control")
    elif form=="code" and method in ("prior","neighbor"):
        wire,mask=calibrated(x,method,factor,cache,limit)
        decoded=ac.Image.parse(wire)
        y,count=decoded.rows()
        start=decoded.n+decoded.fields.tail
    else:return fit.one(x,tag,cache)
    if (not torch.equal(count,mask.sum(-1)+8) or start!=n+8 or int(count.sum())!=len(y)
                or len(wire)>limit or not y.isfinite().all()):raise ValueError("accounting")
    return Store(y,count,start),dict(arm=tag,sha=hashlib.sha256(wire).hexdigest(),payload=len(wire),
                         limit=limit,slots=len(y)),mask


def prepare(x,arms=ARMS):
    if not arms or arms[0]!="full" or len(arms)!=len(set(arms)) or any(k not in ARMS for k in arms):
        raise ValueError("arms")
    l,h,n=x["plus"].shape
    size=l*h*n*512
    states=[Store(x["rows"][:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    info=[dict(arm="full",sha="",payload=size,limit=size,slots=l*h*n)]
    maps=[]
    cache={};refs={}
    for tag in arms[1:]:
        state,z,mask=make(x,tag,cache)
        fields=fit.unpack_label(tag)
        a,kind,b=fields
        if kind=="code" and b in SAME:
            if a not in refs:refs[a]=len(states)
            else:
                ix=refs[a]
                ref=states[ix]
                if not (torch.equal(state.counts,ref.counts) and info[ix]["payload"]==z["payload"]
                    and np.array_equal(maps[ix-1],np.packbits(mask.numpy(),axis=-1,bitorder="little"))):
                    raise ValueError("unequal calibration positions")
                if b!="sphere" and not torch.equal(ref.rows[:,1],state.rows[:,1]):
                    raise ArithmeticError("values changed")
        states.append(state)
        info.append({k:z[k] for k in ("arm","limit","payload","sha","slots")})
        maps.append(np.packbits(mask.numpy(),axis=-1,bitorder="little"))
    return states,info,np.stack(maps)


def references(x,states,masks,arms=ARMS):
    """Exact BF16 on identical positions, used only in teacher-forced diagnostics."""
    n=x["plus"].size(2)
    data=[states[0]]
    idx=[0]
    labels=["full"]
    for f in (64,128):
        grp=[f"{f}.code.{v}" for v in TRACE if f"{f}.code.{v}" in arms]
        if not grp:continue
        saved=masks[arms.index(grp[0])-1]
        use=torch.from_numpy(np.unpackbits(saved,axis=-1,count=n,bitorder="little")).bool()
        take=torch.nn.functional.pad(use,(0,8),value=True)
        where=len(data)
        data.append(Store(x["rows"][take],take.sum(-1),n+8))
        idx.append(where)
        labels.append(f"{f}.oracle")
        for tag in grp:
            j=arms.index(tag)
            if not np.array_equal(saved,masks[j-1]):raise ValueError("teacher selection")
            data.append(states[j])
            idx.append(where);labels.append(tag)
    return data,idx,labels
