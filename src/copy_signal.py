"""Prompt-independent causal and repeated-token log scores for pre-query KV selection.

This module receives token IDs from the document only. Under the replay template,
each chunk sees the original document and its own prefix, not the other chunks.
"""
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from kvpress.presses.kvzip_press import KVzipPress
import replay_moments
from query_scores import norms


def repeats(cfg,tok,prefix,doc,suffix,chunk=2048):
    from types import SimpleNamespace
    job=KVzipPress(compression_ratio=.95,kvzip_plus_normalization=True,chunk_size=chunk)
    job.prefix_length=len(prefix)
    job._suffix_ids=torch.tensor([suffix],dtype=torch.long)
    job._context_ids=torch.tensor([prefix+doc],dtype=torch.long)
    job.context_length=len(prefix)+len(doc)
    pairs=job.prepare(SimpleNamespace(config=cfg,dtype=torch.float32,device=torch.device("cpu")),tok)
    plans=[(a[0].tolist(),rep[0].tolist()) for a,rep in pairs]
    if sum((x for x,_ in plans),[])!=doc:raise ValueError("chunk order")
    return plans


def join(prefix,doc,plans):
    if not prefix or not doc:raise ValueError("empty prefix")
    n=len(prefix)+len(doc)
    ids=prefix+doc;positions=list(range(n));lengths=[n]
    first=list(range(len(prefix)-1,n-1))
    second=[];vals=[]
    for target,replay in plans:
        if not len(replay)>len(target)>0 or replay[-len(target):]!=target:raise ValueError("bad reconstruction")
        stop=len(ids)+len(replay)-1
        second.extend(range(stop-len(target),stop))
        vals+=target
        positions+=list(range(n,n+len(replay)))
        lengths.append(len(replay));ids=ids+replay
    ids=torch.tensor(ids,dtype=torch.long)
    ix=torch.tensor([first,second],dtype=torch.long)
    if vals!=doc or not torch.equal(ids[ix+1],torch.tensor(doc)[None].expand(2,-1)):raise ValueError("target offset")
    return ids[None],torch.tensor([positions]),lengths,ix


def both(z,a,rope,groups,h,d):
    y=z.shape[1]
    q=a.q_proj(z).view(1,y,h*groups,d)
    k=a.k_proj(z).view(1,y,h,d)
    v=a.v_proj(z).view(1,y,h,d).transpose(1,2)
    if hasattr(a,"q_norm"):q=a.q_norm(q);k=a.k_norm(k)
    q,k=apply_rotary_pos_emb(q.transpose(1,2),k.transpose(1,2),*rope)
    return q,k,v


def layer_attend(q,k,v,source,lengths,plan_indices,counts,causal,layer=None,x=None):
    """Ordinary causal first read and independent rereads with frozen BF16 prefix."""
    h=source.shape[0];d=source.shape[-1]
    group=q.size(1)//h
    n=lengths[0]
    keys=source[:,:,0].float().unsqueeze(0)
    vals=source[:,:,1].float().unsqueeze(0)
    offset=0
    out=[];planes=[]
    if layer is not None:
        w=layer.self_attn.o_proj.weight.reshape(-1,h*group,d).transpose(0,1).contiguous()
        gram=torch.bmm(w.transpose(1,2),w).reshape(h,group,d,d)
    for j,length in enumerate(lengths):
        sl=slice(offset,offset+length)
        query=q[:,:,sl]
        kc=k[:,:,sl];vc=v[:,:,sl]
        if j>0:
            kc=torch.cat((keys,kc),dim=2);vc=torch.cat((vals,vc),dim=2)
            if layer is not None:
                start=plan_indices[j-1];end=start+counts[j-1]
                vm=norms(gram,vals[0,:,start:end])
                result=replay_moments.summarize(query.reshape(h,group,length,d),
                     x[:,sl],kc[0],vm,start,end,min(4,start))
                planes.append((result["plus"],result["scale"]))
        z=F.scaled_dot_product_attention(query,kc.repeat_interleave(group,dim=1),
                  vc.repeat_interleave(group,dim=1),attn_mask=causal[j],is_causal=(j==0))
        out.append(z.transpose(1,2).reshape(1,length,-1))
        offset+=length
    if offset!=q.size(2):raise ValueError("bad context geometry")
    return torch.cat(out,dim=1),planes


def read_logits(head,z,ix,labels,block=128):
    pieces=[]
    for i in range(0,len(labels),block):
        ids=labels[i:i+block]
        logits=head(z[0,ix[:,i:i+len(ids)]]).float()
        actual=logits.gather(-1,ids[None,:,None].expand(2,-1,1)).squeeze(-1)
        pieces.append(torch.logsumexp(logits,dim=-1)-actual)
    result=torch.cat(pieces,dim=1)
    if not (torch.isfinite(result).all() and result.min()>=-1e-5):raise ValueError("invalid loss")
    return result.clamp_min(0)


@torch.inference_mode()
def score(model,rows,prefix,doc,plans,*,fit=True,progress=None):
    ids,pos,lengths,ix=join(prefix,doc,plans)
    layers,h=rows.shape[:2]
    d=rows.size(-1);g=model.config.num_attention_heads//h
    if (layers!=len(model.model.layers) or h!=model.config.num_key_value_heads or
        rows.size(2)!=lengths[0] or rows.size(3)!=2):raise ValueError("shape")
    z=model.model.embed_tokens(ids)
    rope=model.model.rotary_emb(z,pos)
    n=lengths[0]
    masks=[None]+[torch.ones(m,n+m,dtype=torch.bool).tril(n) for m in lengths[1:]]
    offsets=[];lengths_doc=[]
    for part,_ in plans:
        offsets.append(len(prefix)+sum(lengths_doc))
        lengths_doc.append(len(part))
    check=torch.zeros(layers,2)
    plus=torch.zeros((layers,h,n))
    scale=torch.ones_like(plus)
    for i,layer in enumerate(model.model.layers):
        x=layer.input_layernorm(z)
        q,k,v=both(x,layer.self_attn,rope,g,h,d)
        for col,kv in enumerate([k,v]):
            b=kv[0,:,:n].bfloat16().float()
            check[i,col]=(b-rows[i,:,:,col].float()).norm()/b.norm().clamp_min(1.e-9)
        out,planes=layer_attend(q,k,v,rows[i],lengths,offsets,lengths_doc,masks,layer if fit else None,x)
        if fit:
            for a,b,(raw,factor) in zip(offsets,lengths_doc,planes,strict=True):
                plus[i,:,a:a+b]=raw
                scale[i,:,a:a+b]=factor
        z=z+layer.self_attn.o_proj(out)
        y=layer.post_attention_layernorm(z)
        # Chunk the MLP only; attention and positions are unchanged.
        z=z+torch.cat([layer.mlp(part) for part in y.split(2048,dim=1)],dim=1)
        del y,q,k,v,x,out
        if progress is not None:progress(i,float(check[:i+1].max()))
    result=read_logits(model.lm_head,model.model.norm(z),ix,torch.tensor(doc))
    return result,check,plus,scale

