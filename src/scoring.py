"""KVPress scoring with shared immutable prefill. Output scores are [layer, head, position]."""
import logging
import torch
from torch.nn import functional as F
from packed import as_tuple,as_cache,tensor,clock,pack_ids
from kvpress.presses.snapkv_press import SnapKVPress
from kvpress.presses.kvzip_press import KVzipPress
from kvpress.presses.kvgrad_press import KVgradPress

for name in ['kvzip','kvgrad']:
    logging.getLogger('kvpress.presses.'+name+'_press').setLevel(logging.ERROR)


def prefill(model,ids,with_snap):
    handles=[]
    saved=[]
    if with_snap:
        def catch(a,args,kw,out):
            cos,sin=kw['position_embeddings']
            saved.append((a,kw['hidden_states'][:,-64:].clone(),
                             (cos[:,-64:],sin[:,-64:])))
        for block in model.model.layers:
            handles.append(block.self_attn.register_forward_hook(catch,with_kwargs=True))
    try:
        kv=as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values)
    finally:
        for hook in handles: hook.remove()
    return kv,saved


def snap_score(kv,saved):
    scores=[]
    for (a,x,rot),(k,v) in zip(saved,kv):
        weights=SnapKVPress.compute_window_attention(a,x,k,64,rot)
        mean=F.avg_pool1d(weights.mean(dim=-2),5,padding=2,stride=1)
        pooled=mean.reshape(k.size(1),-1,k.size(2)-64).mean(1)
        scores.append(F.pad(pooled,(0,64),value=2.))
    return torch.stack(scores)


def kvscore(model,tok,ids,kv,prefix,suffix,gradient=False):
    # Keep the exact KVPress scoring hooks, replace its mask-only compressor by physical packing.
    press=(KVgradPress(compression_ratio=.95) if gradient else
           KVzipPress(compression_ratio=.95,kvzip_plus_normalization=True))
    press.prefix_length=len(prefix)
    press._suffix_ids=torch.LongTensor([suffix])
    press._context_ids=ids
    press._cache=as_cache(kv)
    press.compress_post=lambda model: None
    press._perform_kvzip_compression(model,tok)
    return press.score_val[:,0]


def attic_scores(model,tok,doc,kv,prefix,suffix,ratios,qa_ids,*,timing=None):
    import attic
    begin=clock() if timing is not None else None
    plans=attic.rehearsals(tok,doc,kv,len(prefix),ratios)
    p=KVzipPress(compression_ratio=.95,kvzip_plus_normalization=True,chunk_size=4096)
    p.context_length=kv[0][0].shape[-2]
    p.prefix_length=len(prefix)
    p.score_val=kv[0][0].new_zeros((len(kv),1,kv[0][0].size(1),p.context_length))
    qa=attic.qa_replay(tok,qa_ids)
    handles=[b.self_attn.register_forward_hook(p.forward_hook,with_kwargs=True) for b in model.model.layers]
    scores={}
    def replay(sequence):
        p.score_val.zero_()
        for start,end,probe in sequence:
            if not probe: continue
            p.start_idx=start
            p.end_idx=end
            model.model(input_ids=tensor([probe]),past_key_values=as_cache(kv),use_cache=True)
        return p.score_val[:,0].clone()
    try:
        qscore=replay([(s,e,qa) for s,e,_ in plans[ratios[0]]])
        shared=(clock()-begin)*1000 if timing is not None else None
        prior={}
        for r,plan in plans.items():
            # Same prefill and identical list of rehearsal token IDs give the same score.
            # If the measured amount saturates, some budgets share a whole probe.
            tag=tuple((s,e,tuple(probe)) for s,e,probe in plan)
            if tag in prior:
                scores[r]=scores[prior[tag]]
                if timing is not None:
                    timing[r]=timing[prior[tag]]
            else:
                now=clock() if timing is not None else None
                scores[r]=torch.maximum(qscore,replay(plan))
                prior[tag]=r
                if timing is not None:
                    timing[r]=shared+(clock()-now)*1000
    finally:
        for h in handles: h.remove()
    return scores


def selection(score,method,n,ratio,restore=0):
    # Same global number of slots across methods. Preserve all restore tokens separately.
    l,h,_=score.shape
    k=round(n*ratio)-restore
    assert 4<=k<=n
    if method in ('random','snap','stream'):
        take=score.topk(k,dim=-1,sorted=False).indices
        return torch.zeros_like(score,dtype=torch.bool).scatter_(-1,take,True)
    score=score.clone()
    score[:,:,:4]=torch.inf
    ix=score.flatten().topk(k*l*h,sorted=False).indices
    return torch.zeros_like(score,dtype=torch.bool).view(-1).scatter_(0,ix,True).view(l,h,n)


def force(mask,score,span):
    """Swap in the span per head at equal total budget. Sinks and forced positions stay."""
    low,high=span
    assert low>=4 and high<=mask.size(-1)
    mask=mask.clone()
    l,h,n=mask.shape
    missing=(~mask[:,:,low:high]).sum()
    mask[:,:,low:high]=True
    allowed=mask.clone()
    allowed[:,:,:4]=False
    allowed[:,:,low:high]=False
    cost=score.masked_fill(~allowed,torch.inf).reshape(-1)
    ix=cost.topk(l*h*(high-low),largest=False,sorted=True).indices
    drop=torch.arange(len(ix),device=ix.device)<missing
    mask.view(-1)[ix]=~drop & mask.view(-1)[ix]
    return mask


def encode_mask(mask):
    import numpy as np
    return np.packbits(mask.cpu().numpy(),axis=-1,bitorder='little')

