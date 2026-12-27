import torch
import numpy as np
import cpu_replication as cr


def test_cpu_replication_clean_and_controls():
    p=cr.plan()
    used={s["id"] for k in [0,1] for s in cr.cases(k)}
    assert not used.intersection(p["ids"])
    assert p["expected"]==1638 and len(p["ids"])==39 and len(p["arms"])==21
    for a,b in cr.PRIMARY+cr.EXTRA:
        assert a in cr.ARMS and b in cr.ARMS and a!=b
    torch.set_num_threads(2)
    torch.manual_seed(39)
    shape=2,3,1188
    x=dict(rows=torch.randn(2,3,1196,2,128,dtype=torch.bfloat16),
           kvzip=torch.rand(shape),learned=torch.rand(shape),plain=torch.rand(shape))
    probes={"learned":torch.randn(6,32,128),"plain":torch.randn(6,32,128)}
    stores,meta,selection=cr.prepare(x,probes)
    assert all(d["payload"]<=d["cap"] and len(s.rows)==d["slots"] for d,s in zip(meta,stores,strict=True))
    assert len(set(d["arm"] for d in meta))==21
    assert np.array_equal(selection["actions"].sum(1),selection["shuffle"].sum(1))
    masks=dict(zip(cr.ARMS[1:],selection["masks"],strict=True))
    assert all(np.array_equal(masks[k],masks["64.v32"]) for k in ("64.shuffle","64.v23","64.learned"))


def test_statistical_panel_guard():
    import replication_report as rr
    rows=cr.jobs()
    fake={}
    for i,r in enumerate(rows):
        fake[r["id"]]={a:dict(arm=a,task=r["task"],score=1.0 if a!="64.v32" or i else .5,
                             payload=512,slots=1,stopped=True) for a in cr.ARMS}
    assert not rr.tables("unit",dict(list(fake.items())[:12]))[0]
    part=rr.tables("unit",dict(list(fake.items())[:17]))
    assert part[0][0]["n"]==13 and not part[3]
    m,t,p,d=rr.tables("unit",fake)
    assert len(t)==13*21 and d["64.v32"]["pairwise"]["64.rot44"]["negative"]==1
    assert any("最强" in s for s in rr.summarize("unit",39,m,p,d))
    assert rr.split("20x.replay.rot33.bare")== (20,"rot33",0)
    assert rr.split("64.v22")== (64,"v22",8)

