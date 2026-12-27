import json
from collections import Counter
import pytest
import torch
import numpy as np
import candidates
from scoring import selection
import boundary
import codec
from compact_plan import QUANTIZERS
from compact_rules import choices
import policy
import study_plan as reg
import study_run as trial
import study_report as report


def inputs():
    g=torch.Generator().manual_seed(41)
    return {k:torch.rand((4,2,470),generator=g).bfloat16() for k in ("kvzip","attic","kvgrad")}


def test_mask_agreement_for_known_candidates():
    s=inputs()
    slots=(round(.05*470)-8)*8
    arms=["attic.raw.bf16","kvzip.raw.bf16","attic.group.bf16","kvzip.bridge_weak.bf16","kvgrad.mark_paired.bf16"]
    flags=(np.arange(470)%13==0)
    result={a:m for a,_,m,_ in policy.decisions(s,8,arms,flags)}
    for source in ("attic","kvzip"):
        assert torch.equal(result[source+".raw.bf16"],selection(s[source],source,470,.05,8))
    for source,rule in (("attic","group"),("kvzip","bridge_weak")):
        mask=next(candidates.masks(s[source],slots,[rule]))[1]
        assert torch.equal(mask,result[f"{source}.{rule}.bf16"])
    b=selection(s["kvgrad"],"kvgrad",470,.05,8)
    paired=list(boundary.masks(s["kvgrad"],flags,slots,b))[boundary.ARMS.index("paired")]
    assert torch.equal(paired,result[arms[-1]])
    for name in policy.CONTROLS:
        z=list(policy.decisions(s,8,[f"attic.{name}.bf16"]))[0]
        assert z[2].sum()==slots


def test_compact_hash_roundtrip_and_budget():
    s=inputs()
    kv=tuple(tuple(torch.randn(1,2,478,128).bfloat16() for _ in range(2)) for _ in range(4))
    labels=["attic.raw.bf16","kvzip.raw.bf16","attic.raw.rot44","joint.bridge.rot44","kvzip.raw.rot33both"]
    plain,compressed,stats,masks=trial.construct(kv,s,8,labels,None,True)
    assert len(plain)==2 and len(compressed)==3
    cap=min(round(.05*470)*8*512,470*8*512//20)
    for i,a in enumerate(labels):
        r=stats[a]
        assert (r['cap'],r["slots"],r["payload_bytes"])==report.payload_bytes((4,2,470),8,r["store"])
        if a in compressed:assert r['payload_bytes']*20<=470*8*512
        if a in compressed:assert len(r["check"])==64
    for i,(rule,codecname) in enumerate([("attic","rot44"),("joint_bridge","rot44"),("kvzip","rot33both")]):
        m=next(choices(s,[(rule,codecname)],QUANTIZERS,cap,8))[2]
        assert torch.equal(m,masks[i+2])
    pk=codec.materialize(list(compressed.values()),10)
    assert pk.stored_bytes==sum(stats[x]["slots"]*512 for x in compressed)


def test_reject_invalid_arms():
    for label in ("attic.group","attic.oracle.bf16","unavailable.raw.bf16","attic.group.5bits"):
        with pytest.raises(ValueError):policy.parse(label)
    with pytest.raises(ValueError):list(policy.decisions(inputs(),1,["attic.raw.bf16"]))
    s=inputs()
    s["attic"][0,0,17]=float("nan")
    with pytest.raises(ValueError):list(policy.decisions(s,8,["kvzip.raw.bf16"]))


def test_study_manifest_and_ranges(tmp_path,monkeypatch):
    monkeypatch.setattr(reg,"OUT",tmp_path)
    phases=[set(reg.docs(k)) for k in reg.SPLITS]
    assert list(map(len,phases))==[65,195,390,650]
    assert len(set.union(*phases))==1300
    assert len(report.subset(reg.docs("confirm"),reg.EXCLUDE))==637
    arms=["kvzip.raw.bf16","attic.raw.bf16","attic.group.bf16"]
    for bad in ("a/../invalid","upperCASE",""):
        with pytest.raises(ValueError):reg.location(bad)
    with pytest.raises(ValueError):reg.config("trial","confirm",arms,[],"no primary")
    with pytest.raises(ValueError):reg.config("trial","confirm",arms[:-1],arms[-1:],"not present")
    with pytest.raises(ValueError):reg.config("trial","validate",arms[1:],arms[-1:],"no controls")
    with pytest.raises(ValueError):reg.config("trial","confirm",arms+["attic.left.bf16"],arms[-1:],"unplanned arm")
    p=reg.seal("trial","confirm",arms,arms[-1:],"test")
    assert p==reg.load("trial") and p["planned_records"]==3900
    assert reg.counter()["trial"]["expected"]==3900
    with pytest.raises(ValueError):reg.seal("second","confirm",arms,arms[-1:],"again")
    p["ids"].pop()
    (tmp_path/"trial"/"manifest.json").write_text(json.dumps(p))
    with pytest.raises(ValueError):reg.load("trial")


def test_balanced_scoring_skips_incomplete_blocks():
    arms=["attic.group.bf16"]
    data={f"t{k}-{i:03d}":dict(full=1,**{s:.5 for s in report.BASE},**{arms[0]:1.})
          for i in range(3) for k in range(13)}
    data.pop("t1-002")
    stats=report.ranked(data,arms)
    assert stats["documents"]==26 and stats["results"][arms[0]]["positive"]==26
