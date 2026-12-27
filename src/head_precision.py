"""Compare extra precision for K vs V using the queries that create the restore positions."""
from contextlib import contextmanager
import math
import torch
import restore
from packed import as_cache
from kvpress.utils import get_query_states
from cpu_replay_bank import native_kv

@contextmanager
def capture(model):
    """Only projected queries are needed. No future questions are accepted here."""
    pieces=[]
    def hook(a,args,kw,y):
        if int(a.layer_idx)!=len(pieces):raise ValueError("nonsequential model")
        z=get_query_states(a,kw["hidden_states"],kw["position_embeddings"])
        pieces.append(z[0].float())
    hooks=[b.self_attn.register_forward_hook(hook,with_kwargs=True) for b in model.model.layers]
    try:yield pieces
    finally:
        for handle in hooks:handle.remove()


def regroup(tensors,h):
    out=torch.stack(tensors)
    return out.reshape(len(tensors)*h,-1,out.shape[-1])


@torch.inference_mode()
def calibration(model,adapter,dense,control):
    if adapter.num_restore_tokens!=8 or len(control)!=8:raise ValueError("eight-token probes")
    h=dense.size(1)
    src=native_kv(dense[:,:,:-8])
    state=as_cache(src)
    with capture(model) as trained:
        restore.append(model,state,adapter)
    # Verify that we probed the same eight restore positions as the bank.
    error=0.
    for i,s in enumerate(state.layers):
        for c,t in enumerate((s.keys,s.values)):
            current=t[0,:,-8:].bfloat16().float()
            stored=dense[i,:,-8:,c].float()
            error=max(error,float((current-stored).norm()/stored.norm().clamp_min(.01)))
    if error>.003:raise ArithmeticError(("restore drift",error))
    with capture(model) as native:
        model.model(input_ids=torch.tensor([control]),past_key_values=as_cache(src),use_cache=True)
    return dict(learned=regroup(trained,h),plain=regroup(native,h)),error


@torch.inference_mode()
def future(model,dense,prompt):
    """Held-out diagnostic only, called after all allocation choices and free answers are final."""
    src=native_kv(dense)
    with capture(model) as current:
        model.model(input_ids=torch.tensor([prompt]),past_key_values=as_cache(src),use_cache=True)
    return regroup(current,dense.size(1))


def selected(dense,mask):
    if dense.size(2)!=mask.size(2)+8:raise ValueError("extra rows")
    use=torch.nn.functional.pad(mask,(0,8),value=True)
    return dense[use],use.sum(-1)


def source_read_risk(q,states):
    """Per-head normalized attention error on the original, selected source rows.

    The eight learned KVs do not appear in any of the three reads. Exclude
    them symmetrically, avoiding attention to later members of their own group.
    """
    assert len(states)==3
    lengths=states[0][1].flatten().long()
    if q.size(0)!=len(lengths) or int(lengths.min())<=8:raise ValueError("head shapes")
    if not all(torch.equal(ct.flatten(),lengths) and len(v)==int(lengths.sum()) for v,ct in states):
        raise ValueError("position counts")
    starts=lengths.cumsum(0)-lengths
    risk=q.new_empty(len(lengths),2)
    order=(lengths-8).argsort()
    for idx in order.split(16):
        n=lengths[idx]-8
        j=torch.arange(int(n.max()),device=q.device)
        allowed=j[None,:]<n[:,None]
        row=starts[idx,None]+j[None,:].clamp(max=n[:,None]-1)
        def output(data):
            kv=data[row].float()
            dot=torch.bmm(q[idx],kv[:,:,0].transpose(1,2))/math.sqrt(q.shape[-1])
            dot.masked_fill_(~allowed[:,None],-torch.inf)
            return torch.bmm(dot.softmax(-1),kv[:,:,1])
        reference=output(states[0][0])
        denominator=reference.square().mean((1,2)).clamp_min(1e-12)
        for k in (0,1):
            x=output(states[k+1][0])
            risk[idx,k]=(x-reference).square().mean((1,2))/denominator
    if not torch.isfinite(risk).all():raise ArithmeticError("invalid read")
    return risk


def orient(risk,shape):
    # Ties receive key precision. Negative control permutes within each layer.
    if risk.shape!=(math.prod(shape),2):raise ValueError("expected two costs per head")
    high_value=(risk[:,1]<risk[:,0]).reshape(shape)
    gen=torch.Generator().manual_seed(384975)
    shuffled=torch.stack([v[torch.randperm(len(v),generator=gen)] for v in high_value])
    return high_value,shuffled

