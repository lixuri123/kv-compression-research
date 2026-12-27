"""Rerank pre-query KVzip+ slots by recoverability of previously surprising tokens."""
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from fit_methods import one
from cpu_decode import Store
from audit_masks import require

SETTINGS={64:("base","gain","shift","surprise","weak","framed"),
          128:("base","gain","shift","surprise","reread","weak","inverse","trigram","framed","window","logratio")}
ADDITIONAL=("128.ls.base","128.norm.base","128.norm.gain","128.dual.base","128.dual.gain")
ARMS=("full",)+tuple(f"{b}.peak.{k}" for b,v in SETTINGS.items() for k in v)+ADDITIONAL
PRIMARY=("128.peak.gain","64.peak.gain")


def local_scores(tokens):
    """Literal repeat length, no tokenizer categories, model or task labels."""
    n=len(tokens);a=tuple(tokens)
    reach=np.zeros(n,dtype=np.float32)
    tri=np.zeros(n,dtype=np.float32)
    for size in (1,2,3,4,6,8):
        if n<size:continue
        grams=[a[i:i+size] for i in range(n-size+1)]
        freq=Counter(grams)
        repeated=np.fromiter((freq[q]>1 for q in grams),dtype=np.float32,count=len(grams))
        for start in range(size):
            sub=reach[start:start+len(grams)]
            np.maximum(sub,repeated*size,out=sub)
        if size==3:
            tri[1:-1]=np.array([1/freq[q] for q in grams])
    # Rare spans between stretches of text recurring in the same document.
    left=np.pad(reach,(16,0))
    right=np.pad(reach,(0,16))
    before=np.lib.stride_tricks.sliding_window_view(left,16)[:n].max(1)
    after=np.lib.stride_tricks.sliding_window_view(right,16)[1:].max(1)
    gap=np.maximum(0,np.minimum(before,after)-reach)/8
    return torch.from_numpy(tri),torch.from_numpy(gap)


def weights(nll,tokens,prefix):
    n=nll.shape[-1]
    require(prefix>0 and nll.shape==(2,len(tokens)+prefix) and torch.isfinite(nll).all() and
             nll.min()>=0 and len(tokens)>0,"invalid signal")
    causal,reread=nll[:,prefix:]
    first=causal.neg().exp();second=reread.neg().exp()
    raw=(second-first).clamp_min(0)
    local=F.avg_pool1d(raw[None,None],3,1,1,count_include_pad=False).flatten()
    tri,frame=local_scores(tokens)
    # Keep the histogram of scores in the shifted control, but destroy alignment.
    scores=dict(base=torch.zeros_like(raw),gain=raw,shift=raw.roll(max(1,len(raw)//3)),surprise=1-first,
         reread=second,weak=.5*raw,inverse=1-raw,trigram=tri,framed=frame,window=local,
         logratio=((causal-reread)/np.log(16.)).clamp(0.,1.))
    require(all(d.shape==raw.shape and d.min()>=0 and d.max()<=1.00001 for d in scores.values()),"invalid ranges")
    return {k:F.pad(1+x,(prefix,0),value=1.) for k,x in scores.items()}


def prepare(rows,score,scale,terms,arms=ARMS):
    l,h,n=score.shape
    require(arms[0]=="full" and len(set(arms))==len(arms) and set(arms)<=set(ARMS),"candidates")
    require(rows.shape==(l,h,n+8,2,128) and scale.shape==score.shape and score.min()>=0
        and all(w.shape==(n,) and w.min()>=1 and w.max()<=2.00001 for w in terms.values()),"shape")
    total=n*l*h*512
    states=[Store(rows[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    details=[dict(arm="full",limit=total,payload=total,slots=n*l*h,sha="",swapped=0)]
    masks=[]
    base={};seen={};costs={}
    for arm in arms[1:]:
        b,method,variant=arm.split(".")
        weighted=score*terms[variant]
        state,stat,mask=one(dict(plus=weighted,rows=rows,scale=scale),b+".code."+method)
        stat["arm"]=arm
        if b not in base:
            require(variant=="base","baseline first")
            base[b]=mask
            costs[b]=stat["payload"],stat["slots"]
        require(costs[b]==(stat["payload"],stat["slots"]),"equal budget")
        stat["swapped"]=int((mask&~base[b]).sum())
        packed=np.packbits(mask.numpy(),axis=-1,bitorder="little")
        if (b,variant) in seen:require(np.array_equal(seen[b,variant],packed),"scale changed support")
        seen[b,variant]=packed
        states.append(state)
        details.append(stat)
        masks.append(packed)
    return states,details,np.stack(masks)

