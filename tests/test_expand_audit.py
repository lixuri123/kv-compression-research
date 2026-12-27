import json
import numpy as np
import pytest
import torch
from test_expand_methods import sample
import expand_methods as config
import expand_trial as t
import expand_audit as audit
import expand_report as report


def test_budget_recheck():
    x=sample()
    s=x["plus"]
    states,info,packed=config.prepare(x)
    l,h,n=s.shape
    for i,z in enumerate(info[1:],1):
        a=np.unpackbits(packed[i-1],axis=-1,count=n,bitorder="little").astype(bool)
        slots=int(a.sum())+8*l*h
        assert slots==z["slots"]
        assert audit.counts(z["arm"],l*h,n,a,slots)==(z["limit"],z["payload"])


def test_unopened_panels():
    data=t.subjects()
    assert len(data)==len(set(d["id"] for d in data))==52
    assert {r["split"] for r in data}=={"dev"}
    assert len(set(r["task"] for r in data))==13
    for v in [[1],[4,5],[7,7],[9],[20],[]]:
        with pytest.raises(ValueError):t.subjects(v)


def test_lower_table():
    data={f"task{i}-{j:03d}":{"x":{"err":.17},"y":{"err":.25},"z":{"err":.3}}
                 for i in range(13) for j in range(4)}
    v=report.lower_is_better(data,"x",["z","y"],"err",count=260)
    assert v["control"]=="y" and v["opponents"]["z"]["improved"]==52
    assert v["gain"]==pytest.approx(.08)
    assert v["strata_ci"]==pytest.approx([.08,.08])
    assert len(report.completed(data))==52
    data.pop("task1-001")
    assert len(report.completed(data))==39
    with pytest.raises(Exception):report.lower_is_better(data,"x",["z","y"],"err",count=44)


def test_summary_perfect_ties():
    data={f"task{i}-{j:03d}":{k:{"score":1.,"payload":400,"slots":1,"stopped":True} for k in t.ARMS}
             for i in range(13) for j in range(4)}
    obs={a:{k:{v:.2 for v in report.METRICS} for k in t.ARMS} for a in data}
    lines,stats,diffs,ci,low,tasks,pub=report.summarize("demo",data,obs,None)
    assert len(stats)==44 and len(diffs)==39 and len(tasks)==44*13
    assert set(ci)==set(config.PRIMARY) and len(low)==10
    assert not pub and all(r["delta"]==0 for r in diffs)
    json.dumps([ci,low],allow_nan=False)


def test_baseline_has_no_question():
    import inspect
    assert list(inspect.signature(config.prepare).parameters)==["x","arms"]
    assert not set(inspect.signature(config.make).parameters)&{"task","gold","q","question"}

