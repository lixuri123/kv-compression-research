from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import boundary as b
from factor_run import matrices
from factor_plan import CASES
from candidates import select


def test_closing_symbols():
    for s in ["!",":"," 。","\n","...","？","。”,"," xx\n"]:
        assert b.is_boundary(s)
    for s in ["","  ","8","答案","A-2","abc:","3.14"]:
        assert not b.is_boundary(s)
    marks=np.zeros(60,dtype=bool)
    marks[[1,2,6,8,47,57]]=True
    left,right=b.neighbors(marks)
    assert left[6]==2 and left[8]==6 and right[1]==6 and right[8]==-1
    assert left[47]==-1 and right[47]==57


def test_pairs_have_same_distribution():
    z=torch.rand(3,2,100)
    mark=np.arange(100)%4==0
    pair,control=b.weights(z,mark)
    assert not torch.equal(pair,control)
    assert torch.equal(pair.sort().values,control.sort().values)
    assert not torch.count_nonzero(pair[~mark])
    zero=np.zeros(100,dtype=bool)
    assert not torch.count_nonzero(b.weights(z,zero)[0])


def test_packed_panel():
    n=500
    gen=torch.Generator().manual_seed(79)
    scores={k:torch.rand(3,2,n,generator=gen,dtype=torch.bfloat16) for k in b.HOSTS}
    base,pos,counts=matrices(scores,n,8)
    ref={name:base[CASES.index((name,"restore")),...,:n] for name in b.HOSTS}
    mark=np.arange(n)%9==0
    masks=b.panel(scores,mark,ref,(round(.05*n)-8)*6,8)
    assert masks.shape==(21,3,2,n+24)
    assert masks[...,:4].all() and masks[...,-8:].all() and not masks[...,n:n+16].any()
    assert torch.all(masks.sum((1,2,3))==counts[0])
    for host in b.HOSTS:
        assert torch.equal(masks[b.CASES.index((host,"reference"))],base[CASES.index((host,"restore"))])

