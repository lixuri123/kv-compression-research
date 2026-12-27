from pathlib import Path
import sys
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import compact_plan
import compact_run
import codec
import graph
from scoring import selection
from types import SimpleNamespace


def test_budget_and_arms(tmp_path):
    l,h,n=2,2,512
    rng=torch.Generator().manual_seed(315)
    dense=torch.randn(l,h,n+8,2,codec.DIM,generator=rng,dtype=torch.bfloat16)
    scores={k:torch.rand(l,h,n,generator=rng,dtype=torch.bfloat16) for k in ("kvzip","attic")}
    cap=round(.05*n)*l*h*512
    path=tmp_path/"document.kv"
    images,logs,masks=compact_run.encode_many(dense,scores,8,cap,compact_plan.PANEL,path)
    assert len(images)==len(logs)==len(masks)==16
    assert len({r["method"] for r in logs})==len(images)
    assert all(0<=cap-r["image_bytes"]<r["ordinary_bytes"] for r in logs)
    assert logs[3]["image_sha256"] and images[3].serialize()==path.read_bytes()
    assert torch.equal(masks[1],masks[2]) and torch.equal(masks[4],masks[5])
    assert not torch.equal(masks[2],masks[8])
    del dense,scores
    pk=codec.materialize(images,20)
    assert pk.stored_bytes==sum((r["n_normal"]+12*l*h)*512 for r in logs)
    assert all(r["image_bytes"]==sum(r[k] for k in ("exact_bytes","overhead_bytes","codes_bytes",
                                "center_bytes","params_bytes")) for r in logs)


def test_equal_dtype_control():
    from compact_rules import single
    x=torch.ones(3,2,256,dtype=torch.bfloat16)
    assert torch.equal(single(x,(round(.2*256)-8)*6),selection(x,"restore",256,.2,8))


def test_small_graph_cache(monkeypatch):
    made=[]
    class FakeGraph:
        def __init__(self,model,p,ids):
            self.p=p
            self.limit=128
            made.append(p.n)
        def load(self,p):
            assert self.p.n==p.n
    monkeypatch.setenv("USE_GRAPHS","1")
    monkeypatch.setenv("GRAPH_REUSE","1")
    monkeypatch.setattr(graph,"DecodeGraph",FakeGraph)
    model=SimpleNamespace()
    for n in [1,33,9,1,16,33,9,38,19]:
        graph.start(model,SimpleNamespace(n=n,ks=[torch.empty(25)],capacity=30,seq=3500,offset=3,d=128,l=36),[])
    assert made==[1,33,9,16,38,19]
    assert len(model._decode_cache_order)==4

