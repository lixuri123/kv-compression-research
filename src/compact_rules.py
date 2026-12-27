"""Selectors using only two independently collected, pre-query score tensors."""
import torch

from candidates import normalized, rerank, select
from codec import SINKS


def combined(z1,z2):
    # Use the two pre-query probes in threshold units. Keep large one-source
    # evidence and give a smaller bonus for agreement in the same head and slot.
    return torch.maximum(z1,z2)+0.35*torch.minimum(z1,z2)


def single(score,slots):
    # Use the same topk input dtype as the raw reference including its tie handling.
    z=score.clone()
    z[...,:SINKS]=torch.inf
    ix=z.flatten().topk(slots, sorted=False).indices
    return torch.zeros_like(z,dtype=torch.bool).view(-1).scatter_(0,ix,True).view_as(z)


def choices(scores,plans,specs,cap,extra):
    shape=next(iter(scores.values())).shape
    l,h,n=shape
    if not all(s.shape==shape and torch.isfinite(s).all() for s in scores.values()):
        raise ValueError("score geometry or numerical error")
    previous={}
    for rule,key in plans:
        spec=specs[key]
        m=spec.slots(n,l,h,extra,cap)
        slots=m+l*h*SINKS
        if (rule,slots) in previous:
            mask=previous[rule,slots]
        elif rule in ("kvzip","attic"):
            mask=single(scores[rule],slots)
        elif rule.startswith("joint"):
            x=combined(normalized(scores["attic"],slots),normalized(scores["kvzip"],slots))
            mask=select(rerank(x,rule[6:] if rule!="joint" else "reference"),slots)
        else:
            raise ValueError(rule)
        previous[rule,slots]=mask
        yield rule,key,mask

