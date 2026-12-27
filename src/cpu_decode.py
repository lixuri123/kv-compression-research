"""Independent FP32 CPU reference for selected BF16 cache rows. Ragged GQA, no FlashAttention."""
from dataclasses import dataclass
import math

import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from packed import stop_tokens


@dataclass
class Store:
    # Layer-major, then head-major. Attention sees no original positions or index metadata.
    rows:torch.Tensor
    counts:torch.Tensor
    start:int


class Bucket:
    def __init__(self,index,heads,room):
        self.index=torch.tensor(index,dtype=torch.long)
        self.base=torch.tensor([v.shape[0] for v in heads],dtype=torch.long)
        self.longest=int(self.base.max())
        self.arange=torch.arange(self.longest+room)
        self.offset=torch.arange(len(index))[:,None]
        shape=(len(index),self.longest+room,heads[0].size(-1))
        self.k=torch.zeros(*shape,dtype=torch.float32)
        self.v=torch.zeros_like(self.k)
        for i,row in enumerate(heads):
            self.k[i,:len(row)].copy_(row[:,0])
            self.v[i,:len(row)].copy_(row[:,1])

    def apply(self,q,k,v,step,dest):
        t=len(step)
        length=self.longest+int(step[-1])+1
        where=self.base[:,None]+step[None,:]
        self.k[self.offset,where]=k.index_select(0,self.index)
        self.v[self.offset,where]=v.index_select(0,self.index)
        query=q.index_select(0,self.index)
        a=torch.bmm(query.flatten(1,2),self.k[:,:length].transpose(1,2))*(1/math.sqrt(q.size(-1)))
        allowed=self.arange[None,None,:length]<=where[:,:,None]
        a.view(len(where),-1,t,length).masked_fill_(~allowed[:,None],-torch.inf)
        out=torch.bmm(a.softmax(-1),self.v[:,:length])
        dest.index_copy_(0,self.index,out.view_as(query))


class CPUDecode:
    """Query T comes after a variable-length prefix, with the original positional offset."""
    def __init__(self,stores,room):
        self.n=len(stores)
        self.room=room
        self.at=0
        self.l,self.h=stores[0].counts.shape
        self.d=stores[0].rows.size(-1)
        self.starts=torch.tensor([s.start for s in stores])[:,None]
        chunks=[]
        for s in stores:
            if s.counts.shape!=(self.l,self.h) or s.rows.shape!=(int(s.counts.sum()),2,self.d):
                raise ValueError("cache row mismatch")
            if s.rows.device.type!="cpu" or s.counts.min()<=0 or s.start<int(s.counts.max()):
                raise ValueError("invalid CPU prefix")
            chunks.append(s.rows.split(s.counts.flatten().tolist()))
        self.layers=[]
        for layer in range(self.l):
            groups={}
            for a,s in enumerate(stores):
                for h in range(self.h):
                    part=chunks[a][layer*self.h+h]
                    groups.setdefault((len(part)-1).bit_length(),[]).append((a*self.h+h,part))
            self.layers.append([Bucket(*zip(*g),room) for g in groups.values()])

    @torch.inference_mode()
    def forward(self,model,ids,*,last_states=0):
        n,t=ids.shape
        if self.at+t>self.room or t<1 or n!=self.n:raise ValueError("CPU continuation")
        h,d=self.h,self.d
        g=model.config.num_attention_heads//h
        step=torch.arange(t)+self.at
        m=model.model
        z=m.embed_tokens(ids)
        cos,sin=m.rotary_emb(z,self.starts+step[None,:])
        for i,layer in enumerate(m.layers):
            a=layer.self_attn
            x=layer.input_layernorm(z)
            q=a.q_proj(x).view(n,t,h*g,d)
            k=a.k_proj(x).view(n,t,h,d)
            v=a.v_proj(x).view(n,t,h,d)
            if hasattr(a,"q_norm"):
                q=a.q_norm(q)
                k=a.k_norm(k)
            q,k=apply_rotary_pos_emb(q.transpose(1,2),k.transpose(1,2),cos,sin)
            q=q.reshape(n*h,g,t,d)
            k=k.reshape(n*h,t,d)
            v=v.transpose(1,2).reshape(n*h,t,d)
            result=q.new_empty(q.shape)
            for bucket in self.layers[i]:bucket.apply(q,k,v,step,result)
            y=result.reshape(n,h*g,t,d).transpose(1,2).reshape(n,t,h*g*d)
            z=z+a.o_proj(y)
            z=z+layer.mlp(layer.post_attention_layernorm(z))
        self.at+=t
        if last_states:
            if not 0<last_states<=t: raise ValueError("invalid number of hidden states")
            return m.norm(z[:,-last_states:])
        return model.lm_head(m.norm(z[:,-1])).float()


@torch.inference_mode()
def prefix_compare(model,pk,q,ids,ref_ids,reference=0,block=6):
    """Teacher forcing on the model's own Full answer, after all free generations.

    The first token logit uses the last prompt state. No reference answer is used.
    Compare to Full and to a same-selected-position BF16 reference for each arm.
    """
    if not ids or pk.at or len(ref_ids)!=pk.n:raise ValueError("incomplete history")
    prompt=torch.tensor([list(q)+list(ids[:-1])]).expand(pk.n,-1)
    z=pk.forward(model,prompt,last_states=len(ids))
    subjects=torch.arange(pk.n)
    ix=torch.as_tensor(ref_ids)
    pieces=[]
    for i in range(0,len(ids),block):
        logs=model.lm_head(z[:,i:i+block]).float().log_softmax(-1)
        labels=torch.tensor(ids[i:i+block])[None,:,None].expand(pk.n,-1,1)
        nll=-logs.gather(2,labels).squeeze(2)
        match=(logs.argmax(-1)==labels[:,:,0]).float()
        ref=logs[reference:reference+1]
        kl=(ref.exp()*(ref-logs)).sum(-1)
        matched=logs[ix]
        aligned=(matched.exp()*(matched-logs)).sum(-1)
        pieces.append(torch.stack([kl,aligned,nll,match],-1))
    stats=torch.cat(pieces,1)
    if (not torch.isfinite(stats).all() or stats[:,:,:2].min() < -1e-4 or
            stats[reference,:,0].abs().max()>1e-6):
        raise ArithmeticError("invalid teacher comparison")
    return stats


@torch.inference_mode()
def generate(model,tok,pk,q,limit,verify=None):
    ids=torch.tensor([q]).expand(pk.n,-1)
    stop=torch.tensor(stop_tokens(model,tok))
    active=torch.ones(pk.n,dtype=torch.bool)
    frames=[]
    gap=None
    for step in range(limit):
        logits=pk.forward(model,ids)
        if not torch.isfinite(logits).all():raise ArithmeticError("invalid CPU logits")
        if step==0 and verify is not None:
            gap=float((logits[0]-verify).abs().max())
            if gap>.002 or logits[0].argmax()!=verify.argmax():raise ValueError(("Full disagrees with HF",gap))
        ids=logits.argmax(1,keepdim=True)
        frames.append(ids.squeeze(-1))
        active&=~(ids==stop).any(1)
        if not active.any():break
    tokens=torch.stack(frames,1)
    out=[]
    for line in tokens.tolist():
        n=next((i+1 for i,v in enumerate(line) if v in stop.tolist()),len(line))
        text=tok.decode(line[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        out.append((text,line[:n],line[n-1] in stop.tolist()))
    return out,gap

