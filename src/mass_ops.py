"""Control mass assigned to question and output slots without adding or deleting any KV."""
import math

import torch


def lse_view(lse,segments,groups):
    # Support the padded and unpadded varlen LSE formats. Check against
    # an explicit dense softmax on the first decode step of every sample.
    if lse.ndim==3 and lse.shape[:2]==(segments,groups):
        return lse[:,:,0]
    if lse.ndim==2 and lse.shape==(groups,segments):
        return lse.T
    if lse.shape==(segments,groups):
        return lse
    raise ValueError(("unknown FlashAttention log normalizer",tuple(lse.shape),segments,groups))


def adjust(q,keys,values,out,lse,weights,cut):
    """q [B,G,D], K and V [B,T,D], lse [B,G], weights [B,T].

    We have the normalized output of the whole retained cache, including
    the exposed part of the continuation. Compute probabilities only for
    the latter, apply per-key multipliers, and renormalize the whole read.
    Multipliers of 1 leave the host output bit-identical.
    """
    score=torch.bmm(q.float(),keys.float().transpose(1,2))*(1/math.sqrt(q.size(-1)))
    p=torch.exp(score-lse.float().unsqueeze(-1))
    mass=torch.stack([p[...,:cut].sum(-1),p[...,cut:].sum(-1)],dim=-1)
    delta=p*(weights[:,None,:]-1)
    divisor=1+delta.sum(-1,keepdim=True)
    changed=(out.float()+torch.bmm(delta,values.float()))/divisor
    return changed.to(out.dtype),mass


def repeat_penalty(logits,seen,scales):
    """Sign-aware generated-token repetition penalty; no query, gold or document tokens."""
    raw=logits.gather(1,seen)
    corrected=torch.where(raw<0,raw*scales,raw/scales)
    return logits.scatter(1,seen,corrected)


class Intervention:
    def __init__(self,packed,question_length,question_factors,answer_factors):
        count=packed.n
        if not 2<=question_length<packed.capacity:raise ValueError("question boundary")
        if not len(question_factors)==len(answer_factors)==count:raise ValueError("factor shape")
        if min((*question_factors,*answer_factors))<=0:raise ValueError("nonpositive factor")
        device=packed.starts.device
        self.cut=question_length
        self.pos=torch.arange(packed.capacity,device=device)
        q=torch.tensor(question_factors,device=device,dtype=torch.float32)
        a=torch.tensor(answer_factors,device=device,dtype=torch.float32)
        self.weights=torch.where(self.pos[None,:]<self.cut,q[:,None],a[:,None]).repeat_interleave(packed.h,0)
        self.latest=torch.empty((packed.l,count,2),device=device,dtype=torch.float32)
        self.tests=[]
        self.unchanged=[i for i,(x,y) in enumerate(zip(question_factors,answer_factors)) if x==y==1.]

    def layer(self,packed,i,q,kb,vb,out,lse):
        if torch.is_tensor(packed.offset):raise ValueError("diagnostic requires eager decode")
        length=packed.offset+1
        if length<=self.cut or length>packed.capacity:raise ValueError("invalid output token")
        pos=packed.next[i,:,None]+self.pos[None,:length]
        # Avoid any change to caches. The trailing positions already contain RoPE keys.
        logits=lse_view(lse,q.size(0),q.size(1))
        values=vb[:,0][pos]
        adjusted,mass=adjust(q,kb[:,0][pos],values,out,logits,self.weights[:,:length],self.cut)
        self.latest[i]=mass.view(packed.n,packed.h,-1,2).mean((1,2))
        if length==self.cut+1 and i in {0,packed.l//2,packed.l-1}:
            self.tests.append(self.check(packed,i,q,kb,vb,out,adjusted,logits,length))
        return adjusted

    def check(self,packed,i,q,kb,vb,out,adjusted,normalizer,length):
        # One whole variable-length segment in each arm, dense independent implementation.
        lanes=torch.arange(packed.n,device=q.device)*packed.h+(i%packed.h)
        fill=packed.base[i,lanes].long()+length
        m=int(fill.max())
        at=torch.arange(m,device=q.device)[None,:]
        ix=packed.cu[i,lanes].long()[:,None]+at.clamp(max=fill[:,None]-1)
        k=kb[:,0][ix]
        v=vb[:,0][ix]
        dot=torch.bmm(q[lanes].float(),k.transpose(1,2).float())/math.sqrt(k.shape[-1])
        dot.masked_fill_((at>=fill[:,None])[:,None,:],-torch.inf)
        norm_error=float((dot.logsumexp(-1)-normalizer[lanes]).abs().max())
        tail=at-(fill-length)[:,None]
        factors=self.weights[lanes].gather(1,tail.clamp(min=0,max=length-1))
        biased=dot+torch.where(tail>=0,factors.log(),0.)[:,None,:]
        dense=torch.bmm(biased.softmax(-1),v.float())
        difference=(dense-adjusted[lanes].float()).abs().amax(-1)/dense.abs().amax(-1).clamp_min(1)
        peak=float(difference.max())
        same=torch.equal(out[lanes[self.unchanged]],adjusted[lanes[self.unchanged]])
        if not (same and norm_error<.015 and peak<.025):
            raise ArithmeticError(("attention validation",i,same,norm_error,peak))
        return dict(layer=i,identity=same,lse_abs=norm_error,relative_max=peak)
