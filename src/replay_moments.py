"""Unnormalized group means and query-conditioned key fit measured in one replay."""
import math
import torch
from kvpress.presses.kvzip_press import KVzipPress
from kvpress.utils import get_query_states
from query_scores import norms
from packed import as_cache
from codec import rotation,unpack_codes
from vector_codec import encode_matrix,levels

FIELDS=("max","gm","plus","plusgm","balance","scale","residual","fitted")


def maxima(query,hidden,key,start,end,sink,tile):
    """Raw maxima, hidden-normalized maxima and their replay times per query head."""
    h,g,t,d=query.shape
    if not (0<=sink<=start<end<=key.size(1)-t and tile>0):raise ValueError("bad bounds")
    mat=torch.cat((key[:,:sink],key[:,start:end],key[:,-t:]),1).transpose(1,2).contiguous()
    inv=hidden[0].float().norm(dim=-1).reciprocal()
    current=query.new_zeros(h,g,end-start)
    normed=torch.zeros_like(current)
    when=torch.zeros_like(normed,dtype=torch.long)
    positions=torch.arange(t,device=key.device)
    for i in range(0,t,tile):
        j=min(t,i+tile)
        a=torch.bmm(query[:,:,i:j].flatten(1,2),mat).view(h,g,j-i,-1)
        a.div_(math.sqrt(d))
        a[...,-t:].masked_fill_(positions[None,:]>positions[i:j,None],-torch.inf)
        prob=a.softmax(-1)[...,sink:sink+end-start]
        torch.maximum(current,prob.amax(-2),out=current)
        high,arg=(prob*inv[None,None,i:j,None]).max(-2)
        when=torch.where(high>normed,arg+i,when)
        torch.maximum(normed,high,out=normed)
    return current,normed,when


def projection_scale(x,approx,q):
    """Correct the specific reconstruction logit with a unit isotropic ridge.

    q is the winning pre-query replay direction, x and approx exclude the center.
    Restrict the multiplicative correction to [0.75,1.35]. No per-task tuning.
    """
    unit=torch.nn.functional.normalize(q.float(),dim=-1)
    target=(unit*x).sum(-1)
    actual=(unit*approx).sum(-1)
    ridge=approx.square().mean(-1).clamp_min(1e-16)
    factor=((target*actual+ridge)/(actual.square()+ridge)).clamp(.75,1.35)
    error=(target-actual).square()/ridge
    after=(target-actual*factor).square()/ridge
    return factor,error,after


def summarize(q,hidden,k,out_norm,start,end,sink,tile=64):
    h,g,t,d=q.shape
    if d!=128 or k.shape!=(h,k.size(1),d):raise ValueError("expected 128 dimensions")
    high,normalized,when=maxima(q,hidden,k,start,end,sink,tile)
    scores=normalized*out_norm
    best,head=scores.max(1)
    row=torch.arange(h,device=k.device)[:,None]
    col=torch.arange(end-start,device=k.device)[None,:]
    index=when[row,head,col]
    query=q[row,head,index]
    center=k[:,4:-t].mean(1,keepdim=True).bfloat16()
    x=k[:,start:end]-center
    R=rotation(q.device)
    r=x@R
    code,gain=encode_matrix(r,2)
    recovered=levels(2).to(q.device)[unpack_codes(code,2).long()]*gain.float()[...,None]
    # Dot products before re-adding the shared center, whose contribution cancels.
    scale,err,after=projection_scale(x,recovered@R.T,query)
    mean=scores.mean(1)
    return {"max":high.amax(1),"gm":high.mean(1),"plus":best,"plusgm":mean,
            "balance":(best*mean).sqrt(),"scale":scale,"residual":err,"fitted":after}


class Moments(KVzipPress):
    def score_kvzip(self,module,hidden_states,keys,values,attentions,kwargs):
        a,b=self.start_idx,self.end_idx
        i=int(module.layer_idx)
        q=get_query_states(module,hidden_states,kwargs["position_embeddings"])
        h=keys.size(1)
        grouped=q[0].reshape(h,-1,q.size(2),q.size(-1)).float()
        z=norms(self.grams[i],values[0,:,a:b])
        stats=summarize(grouped,hidden_states,keys[0].float(),z,a,b,min(a,self.n_sink),self.tile)
        for k,y in stats.items():self.out[k][i,:,a:b]=y
        return keys[:,:,:self.context_length],values[:,:,:self.context_length]


@torch.inference_mode()
def compute(model,tok,ids,prefix,suffix,kv,grams,chunk=2048,tile=64):
    press=Moments(compression_ratio=.95,kvzip_plus_normalization=True,chunk_size=chunk)
    press.grams=grams;press.tile=tile
    press.prefix_length=len(prefix)
    press._suffix_ids=torch.LongTensor([suffix])
    press._context_ids=ids
    press._cache=as_cache(kv)
    press.compress_post=lambda model:None
    shape=(len(kv),kv[0][0].size(1),ids.size(1))
    press.out={k:torch.zeros(shape,dtype=torch.float32,device=ids.device) for k in FIELDS}
    press.out["scale"].fill_(1.)
    press._perform_kvzip_compression(model,tok)
    if not all(v.isfinite().all() and v.min()>=0 for v in press.out.values()):raise ArithmeticError("nonfinite")
    return press.out
