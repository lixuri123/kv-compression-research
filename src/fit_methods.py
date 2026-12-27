"""Fair byte- and position-accounting for a registered reconstruction ablation."""
import hashlib
import math
import numpy as np
import torch
from candidates import select
from anchor_codec import Layout,Image,encode
from short_probe import bf_bytes,bf_read
from precision_stress import cap
from cpu_decode import Store
import spherical


# Budget is uncompressed history bytes divided by the number before the dot.
BF=("max","gm","plus","plusgm")
LOW=("ls","norm","dual","peak","permutation","headmean","noise_a","noise_b",
     "gm","plusgm","balance","balanced_peak","sphere","sphere_raw")
SAME=("ls","norm","dual","peak","permutation","headmean","sphere","sphere_raw")
BASIS=("full",)+tuple(f"{f}.bf.{k}" for f in (32,64) for k in BF)
ARMS=BASIS+tuple(f"{f}.code.{k}" for f in (64,128) for k in LOW)
PRIMARY=[(f"{f}.code.peak",f"{f}.code.{k}") for f in (64,128) for k in ("ls","norm","dual","permutation","headmean")]
FIXED=Layout()
NOISE=.025


def unpack_label(tag):
    num,storage,method=tag.split(".")
    return int(num),storage,method


def source(x,method):
    return torch.cat([x["rows"][:,:,:-8],x["original"]],dim=2) if method in ("max","gm") else x["rows"]


def selector(x,method):
    if method in ("noise_a","noise_b"):
        gen=torch.Generator().manual_seed(601944)
        eps=torch.rand(x["plus"].shape,generator=gen)*2-1
        return x["plus"]*(1+eps*(NOISE if method=="noise_a" else -NOISE))
    if method in ("balance","balanced_peak"):return x["balance"]
    if method in BF:return x[method]
    return x["plus"]


def factors(scale,method,lengths):
    if method in ("peak","balanced_peak"):return scale
    if method not in ("permutation","headmean"):raise ValueError("invalid control")
    out=scale.clone()
    gen=torch.Generator().manual_seed(271828)
    i=0
    for n in lengths.flatten().tolist():
        section=scale[i:i+n]
        if n>1:
            if method=="permutation":out[i:i+n]=section[torch.randperm(n,generator=gen)]
            else:out[i:i+n]=section.mean()
        i+=n
    if i!=len(scale):raise ValueError("bad lengths")
    return out


def alter(image,scale,mask,method):
    img=Image.parse(image.serialize())
    take=mask.clone()
    take[:,:,:4]=False
    corr=factors(scale[take],method,img.lengths)
    gain=img.ordinary[1]
    gain.copy_(gain.float()*corr)
    return img


def one(x,tag,cache=None):
    if cache is None:cache={}
    l,h,n=x["plus"].shape
    f,store,method=unpack_label(tag)
    limit=cap(n,l*h,f)
    if store=="bf":
        k=(limit-64-4*l*h)//512-l*h*8
        mask=select(x[method],k)
        wire=bf_bytes(source(x,method),mask,8)
        data,counts,start=bf_read(wire)
        if start!=n+8:raise ValueError("position")
    elif store=="code":
        key=(f,method if method in ("gm","plusgm","noise_a","noise_b") else
               "balance" if method in ("balance","balanced_peak") else "plus")
        if key not in cache:
            cache[key]=encode(source(x,method),selector(x,method),FIXED,limit)
        base,mask=cache[key]
        image=base
        if method in ("peak","permutation","headmean","balanced_peak"):
            image=alter(base,x["scale"],mask,method)
        elif method in ("norm","dual"):
            image,check=encode(x["rows"],x["plus"],FIXED,limit,rule=method)
            if not torch.equal(check,mask):raise ValueError("different slots")
        if method in ("sphere","sphere_raw"):
            wire=spherical.serialize(base,x["rows"],mask,center=method=="sphere")
            data,counts=spherical.open_rows(wire)
        else:
            if method in SAME or method=="balanced_peak":
                if not all(torch.equal(base.ordinary[i],image.ordinary[i]) for i in (0,2,3)):
                    raise ValueError("unexpected code change")
            wire=image.serialize()
            data,counts=Image.parse(wire).rows()
    else:raise ValueError("unknown codec")
    if (not torch.equal(counts,mask.sum(-1)+8) or int(counts.sum())!=len(data) or len(wire)>limit
        or not torch.isfinite(data).all()):raise ArithmeticError("accounting")
    m=dict(arm=tag,sha=hashlib.sha256(wire).hexdigest(),payload=len(wire),limit=limit,slots=len(data))
    return Store(data,counts,n+8),m,mask


def prepare(x,arms=ARMS):
    l,h,n=x["plus"].shape
    size=l*h*n*512
    out=[Store(x["rows"][:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    info=[dict(arm="full",sha="",payload=size,limit=size,slots=l*h*n)]
    masks=[];pool={};refs={}
    if arms[0]!="full" or len(set(arms))!=len(arms):raise ValueError("protocol")
    for tag in arms[1:]:
        state,rec,mask=one(x,tag,pool)
        f,storage,method=unpack_label(tag)
        z=np.packbits(mask.numpy(),axis=-1,bitorder="little")
        if storage=="code" and method in SAME:
            if f not in refs:refs[f]=z
            if not np.array_equal(refs[f],z):raise ValueError("paired ranks")
            use=mask.clone()
            use[...,:4]=False
            rec.update(replay=float(x["residual"][use].mean()),fitted=float(x["fitted"][use].mean()))
        out.append(state);info.append(rec);masks.append(z)
    return out,info,np.stack(masks)


def measure_after(x,states,masks,queries,arms=ARMS):
    """Compare scores using real questions, after free answers have been stored in memory.

    Compare on the same original slots only. Include the source sinks, exclude
    the eight restore tokens, and isolate K error by keeping values exact.
    """
    n=x["plus"].size(2)
    out={}
    for f in (64,128):
        tags=[f"{f}.code.{m}" for m in SAME if f"{f}.code.{m}" in arms]
        if not tags:continue
        a=arms.index(tags[0])
        mask=torch.from_numpy(np.unpackbits(masks[a-1],count=n,axis=-1,bitorder="little")).bool()
        selected=torch.nn.functional.pad(mask,(0,8),value=True)
        ref=x["rows"][selected]
        counts=states[a].counts.flatten().long()
        if not torch.equal(counts,selected.sum(-1).flatten()):raise ValueError("readout control")
        starts=counts.cumsum(0)-counts
        errors=torch.zeros(len(tags),len(counts),3)
        for idx in counts.argsort().split(12):
            num=counts[idx]-8
            where=torch.arange(int(num.max()))
            allowed=where[None,:]<num[:,None]
            row=starts[idx,None]+where[None,:].clamp(max=num[:,None]-1)
            q=queries[idx]
            original=ref[row].float()
            def logits(block):
                a=torch.bmm(q,block[:,:,0].transpose(1,2))/math.sqrt(q.size(-1))
                return a.masked_fill_(~allowed[:,None],-torch.inf)
            orig=logits(original)
            p=orig.softmax(-1)
            target=torch.bmm(p,original[:,:,1])
            weight=target.square().mean((1,2)).clamp_min(1e-12)
            for j,label in enumerate(tags):
                current=states[arms.index(label)].rows[row].float()
                s=logits(current)
                dist=torch.bmm(s.softmax(-1),original[:,:,1])
                joint=torch.bmm(s.softmax(-1),current[:,:,1])
                delta=(s-orig).masked_fill_(~allowed[:,None],0)
                errors[j,idx,0]=(p*delta.square()).sum(-1).mean(-1)
                errors[j,idx,1]=(target-dist).square().mean((1,2))/weight
                errors[j,idx,2]=(target-joint).square().mean((1,2))/weight
        if not errors.isfinite().all():raise ValueError("invalid diagnostics")
        for label,vals in zip(tags,errors):out[label]=vals.numpy()
    return out
