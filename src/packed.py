"""Ragged per-head KV storage for Qwen3 and Llama, with shared-prefix branch decoding."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN = "Qwen3-8B"
LLAMA = "Meta-Llama-3.1-8B-Instruct"


def local_model(model):
    return ROOT.parent / ("kv-fact-relay" if model == LLAMA else "Tool-Cognition-Action") / "data/models" / model


def setup(name):
    path = local_model(name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
             attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False).cuda()
    return model, tok


def template(tok):
    t = tok.apply_chat_template([dict(role="user",content="__DOC__")], tokenize=False,
                                enable_thinking=False, add_generation_prompt=True)
    return tuple(tok.encode(v,add_special_tokens=False) for v in t.split("__DOC__"))


def pack_ids(txt, tok):
    return tok.encode(txt,add_special_tokens=False)


def pack_context(text, tok, prefix):
    """Keep the tokenizer's whitespace rules at the user turn boundary.

    The trailing separator protects trailing whitespace just as in KVPress.
    The returned IDs exclude the prefix which the engine prepends exactly once.
    """
    marker = "__KVCR_DOCUMENT_END__"
    while marker in text:
        marker += "_"
    rendered = tok.apply_chat_template(
        [dict(role="user",content=text+marker)], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    document, _, _ = rendered.rpartition(marker)
    ids = pack_ids(document,tok)
    if not document or ids[:len(prefix)] != prefix:
        raise ValueError("Unexpected chat-template prefix")
    return ids[len(prefix):]


def tensor(t):
    return torch.as_tensor(t,device="cuda",dtype=torch.long)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def as_cache(kv):
    return DynamicCache.from_legacy_cache(kv)


def as_tuple(cache):
    return tuple((l.keys, l.values) for l in cache.layers)


class Packed:
    """Masks [n_branch, layer, kv_head, seq]. Allocate only retained slots + continuation.
    Original RoPE positions stay encoded in K, cu_seqlens indexes separate sequences.
    """
    def __init__(self, kv, masks, capacity, starts):
        n, l, h, seq = masks.shape
        d = kv[0][0].size(-1)
        self.n, self.h, self.l, self.d, self.seq = n,h,l,d,seq
        self.starts = starts.view(n,1)
        self.offset = 0
        self.capacity = capacity
        self.ks, self.vs = [], []
        flat = masks.transpose(0,1).contiguous().view(l,n*h,seq)
        counts = flat.sum(-1,dtype=torch.int32)
        self.base = counts
        prefix = (counts + capacity).cumsum(-1,dtype=torch.int32)
        self.cu = torch.nn.functional.pad(prefix, (1,0))
        self.next = (self.cu[:,:-1]+counts).long()
        lengths = prefix[:,-1].tolist()
        # A single nonzero for all layers avoids repeated implicit synchronizations.
        loc = flat.flatten().nonzero(as_tuple=True)[0]
        splits = [x - n*h*capacity for x in lengths]
        assert len(loc) == sum(splits)
        sub = loc.split(splits)
        self.top = counts.amax(dim=1).tolist()
        for i,(k,v) in enumerate(kv):
            assert k.size(0)==1 and k.size(2)==seq
            src = sub[i] % (h*seq)
            dst = torch.arange(splits[i],device=k.device) + ((sub[i]//seq)%(n*h))*capacity
            def gather(x):
                buf = x.new_empty((lengths[i],1,d))
                buf[:,0].index_copy_(0,dst,x[0].reshape(-1,d).index_select(0,src))
                return buf
            self.ks.append(gather(k))
            self.vs.append(gather(v))
        self.stored_bytes = len(loc)*2*d*kv[0][0].element_size()
        self.reserved_bytes = sum(lengths)*2*d*kv[0][0].element_size()
        self.meta_bytes = sum(x.nbytes for x in [self.cu,self.next,self.base,self.starts])

    def forward(self, model, ids):
        """One independent continuation per mask. All continuations have equal length."""
        n, t = ids.shape
        assert n==self.n and (torch.is_tensor(self.offset) or self.offset+t<=self.capacity)
        h,d = self.h,self.d
        g=model.config.num_attention_heads//h
        m=model.model
        step = torch.arange(t,device=ids.device)+self.offset
        pos = self.starts + step
        z=m.embed_tokens(ids)
        cos,sin=m.rotary_emb(z,pos)
        cuq=torch.arange(n*h+1,device=ids.device,dtype=torch.int32)*t
        dst=(self.next[:,:,None]+step).view(self.l,-1)
        used=self.base+(self.offset+t)
        for i,block in enumerate(m.layers):
            a=block.self_attn
            x=block.input_layernorm(z)
            q=a.q_proj(x).view(n,t,h*g,d)
            k=a.k_proj(x).view(n,t,h,d)
            v=a.v_proj(x).view(n,t,h,d)
            if hasattr(a,'q_norm'):
                q=a.q_norm(q)
                k=a.k_norm(k)
            q,k=apply_rotary_pos_emb(q.transpose(1,2), k.transpose(1,2),cos,sin)
            q=q.reshape(n,h,g,t,d).transpose(2,3).reshape(-1,g,d)
            kb=self.ks[i]
            vb=self.vs[i]
            kb[:,0].index_copy_(0,dst[i],k.reshape(-1,d))
            vb[:,0].index_copy_(0,dst[i],v.transpose(1,2).reshape(-1,d))
            # FlashAttention varlen uses a bottom-right causal mask for q shorter than k.
            result=torch.ops.aten._flash_attention_forward(
                q,kb,vb,cuq,self.cu[i],t,self.top[i]+self.capacity,0.,True,False,
                seqused_k=used[i])
            out=result[0]
            if t==1 and getattr(self,"intervention",None) is not None:
                out=self.intervention.layer(self,i,q,kb,vb,out,result[1])
            del result
            y=out.view(n,h,t,g,d).transpose(1,2).reshape(n,t,h*g*d)
            z=z+a.o_proj(y)
            z=z+block.mlp(block.post_attention_layernorm(z))
        self.offset+=t
        return model.lm_head(m.norm(z[:,-1,:])).float()


def stop_tokens(model,tok):
    stop=model.generation_config.eos_token_id
    return list({tok.eos_token_id,*(stop if isinstance(stop,list) else [stop])}-{None})


def generate(model,tok,packed,question,limit):
    import graph
    ids=tensor(question)
    if ids.ndim==1:
        ids=ids[None].expand(packed.n,-1)
    done=torch.zeros(packed.n,dtype=torch.bool,device=ids.device)
    eot=tensor(stop_tokens(model,tok))
    lines=[]
    start=clock()
    runner=None
    for i in range(limit):
        token=packed.forward(model,ids).argmax(-1) if runner is None else runner.step(ids)[:,0]
        if i==0: first=clock()
        lines.append(token)
        ids=token[:,None]
        done.logical_or_((ids==eot).any(1))
        if done.all().item(): break
        if i==0 and limit>1: runner=graph.start(model,packed,ids)
    end=clock()
    stopset=set(eot.tolist())
    result=[]
    for line in torch.stack(lines,1).tolist():
        n=next((j+1 for j,v in enumerate(line) if v in stopset),len(line))
        result.append((tok.decode(line[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False),
                       n,line[n-1] in stopset))
    return result,1000*(first-start),1000*(end-first)/max(1,len(lines)-1)

