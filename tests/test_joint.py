import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from devpanel import sample, HOSTS, METHODS
import pilot_report
import joint
import experiment
import worker
import profile_one
import attic
import packed


def test_archive_partition(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment,"ROOT",tmp_path)
    methods = experiment.CORE+experiment.EXTRA
    files=[tmp_path/f"{k}.npz" for k in ("core","attic")]
    parts=experiment.partitions(methods,*files)
    n=100
    x=np.arange(9*3*14,dtype=np.uint8).reshape(9,1,3,14)
    pos=np.arange(9)+n
    tags=[f"x:{m}:0.05:base" for m in methods]
    loc=experiment.archive_masks(parts,x,tags,n,pos,[42])
    for i in range(9):
        fn,idx=loc[i]
        with np.load(tmp_path/fn) as f:
            assert np.array_equal(f["masks"][idx],x[i])
            assert f["fields"][idx]==tags[i] and f["continued"][idx]==pos[i]
            assert f["qa"].tolist()==([42] if i>=7 else [])
    assert loc[7]==("attic.npz",0)
    with pytest.raises(ValueError):
        experiment.partitions(experiment.CORE,*files)


def test_separate_archive_equal(tmp_path,monkeypatch):
    monkeypatch.setattr(experiment,"ROOT",tmp_path)
    name=tmp_path/"one.npz"
    tag="doc:restore_attic:0.05:base"
    masks=np.ones((1,1,1,9),dtype=np.uint8)
    experiment.archive_masks([(name,[0])],masks,[tag],64,np.array([72]),[42])
    item=dict(id="doc",model="test",method="restore_attic",keep=.05,arm="base",mask_index=0,
              mask_file=name.name,n_gen=1,pred="ok",kv_bytes=512,score=1)
    assert all(joint.compare([item],[item],tmp_path).values())
    assert not joint.compare([item],[dict(item,pred="err")],tmp_path)["pred"]


def test_panel_validates_actual_bits(monkeypatch):
    monkeypatch.setitem(pilot_report.ARCH, "small", (1,1))
    row=dict(id="x",task="qa_1",answers=["OK"])
    bits=np.zeros((9,1,1,408),dtype=bool)
    bits[..., :12]=True
    bits[..., 400:]=True
    masks=np.packbits(bits,axis=-1,bitorder="little")
    batch=[dict(**row,model="small",host="restore",split="dev",method=m,keep=.05,
                score=1,pred="OK",n_ctx=400,restore_n=8,mask_index=i,reference_same_text=True,
                reference_original_score=1,slots=20,kv_bytes=20*512,changed_slots=0)
           for i,m in enumerate(METHODS)]
    ref=dict(batch[0],method="restore")
    assert pilot_report.validate(row,"restore",batch,ref,masks,masks[0])==(True,True)
    masks[1,0,0,2]^=1
    with pytest.raises(ValueError,match="budget"):
        pilot_report.validate(row,"restore",batch,ref,masks,masks[0])


def test_panel_no_overlap():
    assert len(sample())==65
    assert len(sample(20,5))==195
    assert not set(sample()) & set(sample(20,5))
    assert not set(sample(50)) & set(sample(50,split="test"))


def test_warm_limit_reset(monkeypatch):
    monkeypatch.setattr(packed,"pack_context",lambda *a: list(range(600)))
    def observe(engine,monitor,row,method,mask):
        assert len(row["doc_ids"])==512 and attic.QA_LIMIT==8
        raise RuntimeError("interrupted")
    monkeypatch.setattr(profile_one,"measure",observe)
    original=attic.QA_LIMIT
    with pytest.raises(RuntimeError,match="interrupted"):
        profile_one.warm_once(SimpleNamespace(tok=None,prefix=[]),None,dict(context="x"),"attic",None)
    assert attic.QA_LIMIT==original==256

