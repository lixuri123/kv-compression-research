"""FP32 CPU reconstruction control and eight-token probes. No future question inputs."""
import math
import torch

from kvpress.utils import get_query_states
from kvpress.presses.kvzip_press import KVzipPress
from packed import as_cache,as_tuple
import restore


def base_grams(model):
    """Fixed projected value norms by KV head and GQA branch, shared across documents."""
    h=model.config.num_key_value_heads
    g=model.config.num_attention_heads//h
    grams=[]
    for layer in model.model.layers:
        a=layer.self_attn
        w=a.o_proj.weight.float().reshape(-1,h*g,a.head_dim).transpose(0,1).contiguous()
        grams.append(torch.bmm(w.transpose(1,2),w).reshape(h,g,a.head_dim,a.head_dim))
    return grams


def norms(gram,v):
    h,g,d,_=gram.shape
    if v.ndim!=3 or v.size(0)!=h or v.size(-1)!=d: raise ValueError("value geometry")
    x=v.float()
    # V W^T W V^T diagonal. No materialized [head,query group,n,hidden_size] outputs.
    q=torch.matmul(x[:,None],gram)
    return (q*x[:,None]).sum(-1).clamp_min_(0).sqrt_()


def probe(queries,hidden,key,value_norm,start,end,sink,block=64):
    """Per-reconstruction-row/column normalized maxima from KVzip+, computed in query tiles."""
    if key.ndim!=4 or key.size(0)!=1 or queries.size(0)!=1:raise ValueError("single subject")
    _,h,n,d=key.shape
    _,hq,t,_=queries.shape
    if not 0<=sink<=start<end<=n-t or hq%h or value_norm.shape!=(h,hq//h,end-start):
        raise ValueError("boundaries")
    g=hq//h
    q=queries.reshape(h,g,t,d).float()
    chosen=torch.cat((key[0,:,:sink],key[0,:,start:end],key[0,:,-t:]),dim=1).float()
    kn=chosen.transpose(-1,-2).contiguous()
    div=hidden[0].float().norm(dim=-1).reciprocal()
    maxima=chosen.new_zeros((h,g,end-start))
    dates=torch.arange(t,device=q.device)
    for i in range(0,t,block):
        j=min(t,i+block)
        a=torch.bmm(q[:,:,i:j].flatten(1,2),kn).view(h,g,j-i,-1)
        a.div_(math.sqrt(d))
        a[...,-t:].masked_fill_(dates[None,:]>dates[i:j,None],-torch.inf)
        prob=a.softmax(-1)[...,sink:sink+end-start]
        normed=prob*div[None,None,i:j,None]
        torch.maximum(maxima,normed.amax(-2),out=maxima)
    return (maxima*value_norm).amax(1)


class TiledPress(KVzipPress):
    """Use the pinned upstream preparation and cache hooks. Change the scoring kernel only."""
    def score_kvzip(self,module,hidden_states,keys,values,attentions,kwargs):
        z=get_query_states(module,hidden_states,kwargs["position_embeddings"])
        i=int(module.layer_idx)
        a,b=self.start_idx,self.end_idx
        w=norms(self.grams[i],values[0,:,a:b,:])
        self.score_val[i,0,:,a:b]=probe(z,hidden_states,keys,w,a,b,min(self.n_sink,a),self.tile)
        return keys[:,:,:self.context_length],values[:,:,:self.context_length]


@torch.inference_mode()
def reconstruct(model,tok,ids,prefix,suffix,kv,grams,chunk=2048,tile=64):
    p=TiledPress(compression_ratio=.95,kvzip_plus_normalization=True,chunk_size=chunk)
    p.grams=grams
    p.tile=tile
    p.prefix_length=len(prefix)
    p._suffix_ids=torch.LongTensor([suffix])
    p._context_ids=ids
    p._cache=as_cache(kv)
    p.compress_post=lambda model:None
    p._perform_kvzip_compression(model,tok)
    out=p.score_val[:,0]
    if not torch.isfinite(out).all():raise ArithmeticError("nonfinite replay scores")
    return out


@torch.inference_mode()
def gather(model,kv,adapter,grams,control=None):
    """Read the queries of a single trained restore pass, or an equally long neutral probe.

    Even if a LoRA adapter changes W_o while the probes run, values are only
    read by the base model in downstream generation. Score those base norms.
    """
    n=kv[0][0].size(2)
    h=kv[0][0].size(1)
    x=adapter.num_restore_tokens
    out=kv[0][0].new_zeros((len(kv),h,n),dtype=torch.float32)
    seen=[]
    state=as_cache(kv)
    def hook(a,args,kw,y):
        i=int(a.layer_idx)
        hidden=kw["hidden_states"]
        cache=kw["past_key_values"]
        key=cache.layers[i].keys
        if key.size(2)!=n+x or hidden.size(1)!=x:raise ValueError("probe shape")
        values=cache.layers[i].values[0,:,:n]
        q=get_query_states(a,hidden,kw["position_embeddings"])
        out[i]=probe(q,hidden,key,norms(grams[i],values),0,n,0)
        seen.append(i)
    handles=[b.self_attn.register_forward_hook(hook,with_kwargs=True) for b in model.model.layers]
    try:
        if control is not None:
            if len(control)!=x:raise ValueError("mismatched number of probe tokens")
            model.model(input_ids=torch.tensor([control],device=model.device),past_key_values=state,use_cache=True)
        else:
            restore.append(model,state,adapter)
    finally:
        for handle in handles:handle.remove()
    if seen!=list(range(len(kv))) or not torch.isfinite(out).all():raise ValueError("incomplete probe")
    return out,as_tuple(state)


def keyonly(dense,extra=8):
    """Per-head distinctiveness without another model pass. Keys are already rotated."""
    rows=[]
    for k in dense[:,:,:-extra,0]:
        k=k.float()
        normed=torch.nn.functional.normalize(k,dim=-1)
        center=torch.nn.functional.normalize(normed[:,4:].mean(dim=1,keepdim=True),dim=-1)
        rows.append((1-(normed*center).sum(-1)).clamp_min_(0))
    return torch.stack(rows)

