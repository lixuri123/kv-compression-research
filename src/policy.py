"""Rules for matched reranking trials. No document identifiers, QA prompts or labels."""
import torch

from candidates import normalized, rerank, select
from compact_rules import combined, single
from compact_plan import QUANTIZERS
from codec import BPS, SINKS
import boundary
from overlap import decide


HOSTS={
    'attic':('attic',),
    'kvzip':('kvzip',),
    'kvgrad':('kvgrad',),
    'joint':('attic','kvzip'),
    'attic_grad':('attic','kvgrad'),
    'kvzip_grad':('kvzip','kvgrad'),
}
REPLAY=('raw','group','consensus','spread','smooth','left','bridge','bridge_weak','bridge_vote')
CONTROLS=('group_shift','group_distant','group_layer','group_doc')


def parse(label):
    fields=label.split('.')
    if len(fields)!=3: raise ValueError(label)
    source,rule,storage=fields
    if source not in HOSTS: raise ValueError(label)
    if storage!='bf16' and storage not in QUANTIZERS: raise ValueError(label)
    if (rule not in REPLAY+CONTROLS and not (source=="joint" and rule in ("switch","reverse")) and
        not (rule.startswith('mark_') and rule[5:] in boundary.ARMS[1:] and len(HOSTS[source])==1)):
        raise ValueError(label)
    return source,rule,storage


def slot_budget(geometry,extra,storage):
    layers,heads,n=geometry
    if extra!=8 or min(layers,heads)<1: raise ValueError("expected released 8-token restore")
    cap=round(n*.05)*layers*heads*BPS
    if storage=='bf16':
        k=(round(n*.05)-extra)*layers*heads
    else:
        # The prospective low-bit track must satisfy both limits: matched
        # integer BF16 allowance and literal 20x reduction per document.
        cap=min(cap,(n*layers*heads*BPS)//20)
        k=QUANTIZERS[storage].slots(n,layers,heads,extra,cap)+layers*heads*SINKS
    if not SINKS*layers*heads<k<=layers*heads*n:
        raise ValueError("invalid source slot budget")
    return k,cap


def control(z,kind):
    # Same bounded, per-location support as 'group'. Change which evidence
    # is applied to a given slot without consulting any text metadata.
    from candidates import mean_pool
    layer=z.clamp(max=3).mean(1)
    support=mean_pool(layer.T.contiguous(),1).T
    if kind=='group_shift':
        support=support.roll(z.shape[-1]//2,-1)
    elif kind=='group_distant':
        support=support.roll(z.shape[0]//2,0)
    elif kind=='group_layer':
        support=layer
    elif kind=='group_doc':
        support=layer.mean(0,keepdim=True)
    else:
        raise ValueError(kind)
    return z*(1+support.unsqueeze(1)).square()


def decisions(scores,extra,labels,mark=None,*,prefix=None):
    """Yield n_source slots and byte ceiling. Eight restored positions are additional."""
    if not scores or len(set(labels))!=len(labels): raise ValueError("invalid study arms")
    shape=next(iter(scores.values())).shape
    if not all(s.shape==shape and s.dtype==torch.bfloat16 and s.isfinite().all() for s in scores.values()):
        raise ValueError("different score geometries, precision, or nonfinite data")
    norms={}
    for label in labels:
        source,kind,storage=parse(label)
        slots,cap=slot_budget(shape,extra,storage)
        inputs=HOSTS[source]
        if any(k not in scores for k in inputs): raise ValueError("missing "+source)
        if kind in ("switch","reverse"):
            if prefix is None:raise ValueError("missing prefix geometry")
            a=single(scores["attic"],slots)
            k=single(scores["kvzip"],slots)
            use=decide(k,a,prefix).use_attic
            mask=a if use==(kind=="switch") else k
        elif kind=='raw' and len(inputs)==1:
            mask=single(scores[source],slots)
        elif kind.startswith("mark_"):
            if mark is None: raise ValueError("token flags absent")
            base=single(scores[source],slots)
            i=boundary.ARMS.index(kind[5:])
            mask=next(m for j,m in enumerate(boundary.masks(scores[source],mark,slots,base)) if j==i)
        else:
            for k in inputs:
                if (k,slots) not in norms:
                    norms[k,slots]=normalized(scores[k],slots)
            z=norms[inputs[0],slots]
            if len(inputs)==2: z=combined(z,norms[inputs[1],slots])
            if kind in CONTROLS: z=control(z,kind)
            elif kind!='raw': z=rerank(z,kind)
            mask=select(z,slots)
        if mask.sum().item()!=slots or not mask[...,:SINKS].all():
            raise ValueError("budget or sink violated")
        yield label,storage,mask,cap
