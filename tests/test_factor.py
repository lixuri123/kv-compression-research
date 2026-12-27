import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from factor_plan import CASES, ARMS, TAILS, SELECTORS,cost_offset
from factor_run import matrices


def test_factor_controls():
    l,h,n=2,3,512
    scores={s:torch.rand(l,h,n,dtype=torch.bfloat16) for s in SELECTORS}
    m,pos,tally=matrices(scores,n,8)
    assert m.shape==(20,l,h,n+24)
    for i,(source,arm) in enumerate(CASES):
        slots,offset=cost_offset(arm,8)
        assert pos[i]==n+offset and tally[i]==l*h*(round(.05*n)+slots)
        assert m[i,:,:,:4].all()
        if source in SELECTORS and arm!="plain":
            same=CASES.index((source,"thin"))
            assert torch.equal(m[same,...,:n],m[i,...,:n])
        if arm in TAILS:
            at=n+8*TAILS.index(arm)
            assert m[i,...,at:at+8].all() and m[i,...,n:].sum()==l*h*8
        else:
            assert not m[i,...,n:].any()
    with pytest.raises(KeyError):
        cost_offset("fake",8)

