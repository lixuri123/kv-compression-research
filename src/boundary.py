"""Question-blind, document-level punctuation and pairing ablations."""
from functools import lru_cache
from pathlib import Path
import hashlib
import unicodedata

import numpy as np
import torch

from candidates import normalized, select, sides

HOSTS=("kvzip","attic","kvgrad")
ARMS=("reference","prior","left","edge","paired","shuffled","shifted")
CASES=[(s,a) for s in HOSTS for a in ARMS]
RANGE=32
WIDTH=5
GAIN=.55
OUT=Path(__file__).resolve().parents[1]/"results"/"boundary"


def revision():
    h=hashlib.sha256(Path(__file__).read_bytes())
    h.update(Path(__file__).with_name("candidates.py").read_bytes())
    return h.hexdigest()[:16]


def target(model,doc_id):
    return OUT/"raw"/f"{model}_{doc_id}.jsonl"


def is_boundary(s):
    if "\n" in s or "\r" in s: return True
    stripped=s.strip()
    return bool(stripped) and all(unicodedata.category(c).startswith("P") for c in stripped)


@lru_cache(maxsize=32768)
def token_flag(tok,k):
    s=tok.decode([int(k)],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    return is_boundary(s)


def flags(tok,doc,prefix):
    return np.array([False]*len(prefix)+[token_flag(tok,k) for k in doc],dtype=bool)


def neighbors(mark):
    """Nearest preceding and following distinct punctuation with nontrivial spacing."""
    if mark.ndim!=1 or mark.dtype!=bool:
        raise ValueError("one boolean per token")
    ix=np.flatnonzero(mark)
    a=np.full(len(mark),-1,dtype=np.int64)
    b=a.copy()
    if len(ix)>1:
        prev=ix.searchsorted(ix-2,side="right")-1
        nxt=ix.searchsorted(ix+2,side="left")
        left=ix[prev.clip(0,len(ix)-1)]
        right=ix[nxt.clip(0,len(ix)-1)]
        a[ix]=np.where((prev>=0)&(ix-left<=RANGE),left,-1)
        b[ix]=np.where((nxt<len(ix))&(right-ix<=RANGE),right,-1)
    return a,b


def weights(z,mark):
    """Pool the partner's evidence over all layers and heads, excluding this position."""
    refs=neighbors(mark)
    indices=torch.as_tensor(np.stack(refs),dtype=torch.long,device=z.device)
    strength=z.clamp(0,2).sqrt().mean(dim=(0,1))
    # Max of the available neighbors; normalize across boundaries to match mean bonus.
    strength=torch.where(indices>=0,strength[indices.clamp_min(0)],0.).amax(0)
    n=int(mark.sum())
    pair=(strength/(strength.sum()/max(n,1)).clamp_min(1e-8)).clamp(max=2.)
    ix=torch.as_tensor(np.flatnonzero(mark),device=z.device)
    alt=torch.zeros_like(pair)
    alt[ix]=pair[ix].roll(n//2)
    return pair,alt


def masks(score,mark,slots,ref):
    l,h,n=score.shape
    if len(mark)!=n or slots!=int(ref.sum()): raise ValueError("boundary inputs")
    z=normalized(score,slots)
    raw=torch.as_tensor(mark,dtype=torch.float32,device=z.device)
    pair,shuffled=weights(z,mark)
    reach=GAIN*sides(z,WIDTH)[0].clamp(max=2.)
    yield ref
    yield select(z*(1+.6*raw),slots)
    yield select(z+reach,slots)
    yield select(z+reach*raw,slots)
    yield select(z+reach*pair,slots)
    yield select(z+reach*shuffled,slots)
    yield select(z+reach*raw.roll(n//2),slots)


def panel(scores,mark,ref_masks,slots,extra):
    """Lay out tail-free selections in the shared three-tail workspace."""
    all_masks=[]
    for source in HOSTS:
        all_masks.extend(masks(scores[source],mark,slots,ref_masks[source]))
    orig=torch.stack(all_masks)
    full=torch.nn.functional.pad(orig,(0,extra*3))
    full[...,-extra:]=True
    if not (orig.sum((1,2,3))==slots).all(): raise ValueError("selector violated budget")
    return full

