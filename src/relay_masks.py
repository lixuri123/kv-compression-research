"""Offline causal decomposition of newly stored KV on synthetic records. Not a ranker."""
import torch
import hashlib
import numpy as np
from anchor_codec import Layout,encode,Image
from precision_stress import cap
from cpu_decode import Store
from audit_masks import require

RADIUS=12
CUBE=("small","record","flank","near","far","record_far","rest","large")
EXTRA=("value","keyvalue","without_value","without_keyvalue","match_in","sham_in","match_out","sham_out")
ARMS=("full",*CUBE,*EXTRA)


def split_region(n,found,radius=RADIUS):
    """Bit 1 record, 2 immediate flanks, 4 other text. Give the record priority on overlap."""
    record=torch.zeros(n,dtype=torch.bool)
    near=record.clone();key=record.clone();value=record.clone()
    require(radius>=0 and len(found)>0,"no target")
    for _,_,span in found:
        lo,hi=span["record"]
        require(0<=lo<hi<=n,"record")
        record[lo:hi]=True
        near[max(0,lo-radius):min(n,hi+radius)]=True
        for name,field in (("key",key),("value",value)):
            l,h=span[name]
            require(lo<=l<h<=hi,"outside record")
            field[l:h]=True
    return record,near&~record,~near,key,value


def match(delta,record,scores):
    """Match one non-record addition per target addition within layer and KV head.

    If a head has fewer controls, visit target positions in chronological order
    and clip its count. Choose the closest score of the remaining controls.
    """
    need=delta&record
    other=delta&~record
    pos=torch.zeros_like(need);neg=torch.zeros_like(need)
    for l,h in (need.any(2)&other.any(2)).nonzero().tolist():
        a,=need[l,h].nonzero(as_tuple=True);b,=other[l,h].nonzero(as_tuple=True)
        take=min(len(a),len(b))
        pos[l,h,a[:take]]=True
        avail=scores[l,h,b]
        for j in a[:take]:
            ix=(avail-scores[l,h,j]).abs().argmin()
            neg[l,h,b[ix]]=True
            avail[ix]=torch.inf
    require(torch.equal(pos.sum(2),neg.sum(2)) and not (pos&neg).any(),"invalid matched pairs")
    return pos,neg


def design(small,large,scores,found):
    require(small.shape==large.shape==scores.shape and (~small|large).all() and
       small[...,:4].all() and large.sum()>small.sum() and scores[...,4:].isfinite().all(),"geometry")
    rec,flank,far,k,v=split_region(scores.shape[2],found)
    delta=large&~small
    pos,neg=match(delta,rec,scores)
    arms={}
    for i,arm in enumerate(CUBE):
        keep=torch.zeros_like(rec)
        for j,z in enumerate((rec,flank,far)):
            if (i>>j)&1:keep|=z
        arms[arm]=small|(delta&keep)
    arms.update(value=small|(delta&v),keyvalue=small|(delta&(k|v)),
      without_value=large&~(delta&v),without_keyvalue=large&~(delta&(k|v)),
      match_in=small|pos,sham_in=small|neg,match_out=large&~pos,sham_out=large&~neg)
    require(torch.equal(arms["small"],small) and torch.equal(arms["large"],large) and
         list(arms)==list(ARMS[1:]),"factorial design")
    meta=dict(record_rows=int((delta&rec).sum()),flank_rows=int((delta&flank).sum()),far_rows=int((delta&far).sum()),
             added=int(delta.sum()),matched=int(pos.sum()),direct=float(scores[pos].mean()) if pos.any() else 0.,
             sham=float(scores[neg].mean()) if neg.any() else 0.)
    return arms,meta


def subset(store,source,target,tail=8):
    """Exact subset of decoded rows. Keep the restoration suffix and the original RoPE offset."""
    require(source.shape==target.shape and (~target|source).all() and target[...,:4].all(),"not a subset")
    require(torch.equal(source.sum(2)+tail,store.counts),"wrong geometry")
    full=torch.nn.functional.pad(source,(0,tail),value=True)
    take=torch.nn.functional.pad(target,(0,tail),value=True)
    return Store(store.rows[take[full]],target.sum(2).int()+tail,store.start)


def sha(wire):
    return hashlib.sha256(wire).hexdigest()


def prepare(x,found):
    z=x["kvzip"];data=x["rows"];l,h,n=z.shape
    ceiling=cap(n,l*h,128)
    size=Layout(16,16).slots(z.shape,ceiling)
    one,a=encode(data,z,Layout(),ceiling,restrict=size)
    two,b=encode(data,z,Layout(),ceiling)
    first=Image.parse(one.serialize())
    second=Image.parse(two.serialize())
    store=Store(*second.rows(),n+8)
    masks,meta=design(a,b,z,found)
    states=[Store(data[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    raw=[]
    for arm,target in masks.items():
        s=subset(store,b,target)
        if arm=="small":
            rows,counts=first.rows()
            require(torch.equal(s.rows,rows) and torch.equal(s.counts,counts),"codes not nested")
        states.append(s)
        raw.append(np.packbits(target.numpy(),axis=-1,bitorder="little"))
    meta.update(sha_first=sha(one.serialize()),sha_second=sha(two.serialize()),
                rows=[len(s.rows) for s in states],n=n)
    return states,np.stack(raw),meta

