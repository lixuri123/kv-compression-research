"""Query-independent selection experiments. No access to end queries, labels or task names."""
import torch
from torch.nn import functional as F


def sides(x, width):
    """Largest score on each side at offsets 1..width. No wraparound and no self."""
    if width < 1:
        raise ValueError("positive width required")
    return (F.max_pool1d(F.pad(x, (width, 0)), width, stride=1)[..., :-1],
            F.max_pool1d(F.pad(x, (0, width)), width, stride=1)[..., 1:])


def select(s, slots, sink=4):
    """Exactly slots triples, including fixed sinks in every head."""
    layers, heads, n = s.shape
    if slots < layers*heads*sink or slots > s.numel():
        raise ValueError((slots, s.shape))
    z=s.float().clone()
    z[..., :sink]=torch.inf
    ix=z.flatten().topk(slots, sorted=False).indices
    out=torch.zeros_like(z,dtype=torch.bool)
    out.view(-1)[ix]=True
    return out


def mean_pool(z,radius=2):
    return F.avg_pool1d(z,2*radius+1,stride=1,padding=radius,count_include_pad=False)


def threshold(s,slots,sink=4):
    k=slots-s.shape[0]*s.shape[1]*sink
    if k<=0:
        raise ValueError("must keep some non-sinks")
    return s[...,sink:].flatten().topk(k,sorted=False).values.amin().clamp_min(1e-12)


def normalized(s,slots):
    z=s.float().clone()
    z[..., :4]=0
    return z/threshold(z,slots)


def agreement(z):
    # A vote is capped to keep one anomalously large score from dominating.
    support=z.clamp(max=2).sqrt().mean((0,1),keepdim=True)
    return (support/support.mean().clamp_min(1e-7)).clamp(.25,4)


def rerank(z, kind):
    """Rerank a positive score tensor scaled by the retention threshold."""
    if kind=="reference": return z
    if kind=="smooth":
        return .6*z+.4*mean_pool(z.clamp(max=5))
    if kind=="left":
        return z+.55*sides(z,5)[0].clamp(max=2)
    if kind in ("bridge","bridge_wide","bridge_weak","bridge_vote"):
        a,b=sides(z,9 if kind=="bridge_wide" else 4)
        flank=torch.minimum(a,b).clamp(max=2)
        if kind=="bridge_vote":
            flank=flank*agreement(z).sqrt()
        return z+(.35 if kind=="bridge_weak" else .85)*flank
    if kind in ("consensus","spread"):
        weight=agreement(z)
        return z*(weight**(.75 if kind=="consensus" else -.75))
    if kind=="group":
        # Encourage token-head slots corroborated by adjacent layers at that position.
        x=z.clamp(max=3).mean(1)
        across=mean_pool(x.T.contiguous(),1).T.unsqueeze(1)
        return z*(1+across).square()
    raise KeyError(kind)


def masks(s,slots,names):
    z=normalized(s,slots)
    for kind in names:
        yield kind,select(rerank(z,kind),slots)

