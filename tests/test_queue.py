"""CPU-only controls for the persistent scheduler and mask accounting."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_masks as a
import gpu_watch as gpu
import queue_run as q


def test_counts_and_mask_plan():
    assert sum(n for _, _, n, _ in q.PLAN) == 4604
    assert q.TOTAL == 58686
    for _, stage, _, k in q.PLAN:
        assert len(a.variants(stage)) == k


def test_single_pair_is_not_two(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "OUT", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    for doc in ("assoc-00-001-0-0", "assoc-00-128-0-0"):
        (raw / f"{q.Q}_pair_{doc}.jsonl").touch()
    assert q.status()["committed_records"] == 57


def test_profile_gpu_pin_and_models():
    progress = {(m, s): 0 for m, s, _, _ in q.PLAN}
    assert q.choose(progress, [], 4, "a", None, 0)[0] == q.Q
    assert q.choose(progress, [q.Q], 3, "b", None, 0)[0] == q.L
    progress[q.Q, "pair"] = 11
    progress[q.Q, "core-dev"] = progress[q.Q, "attic-dev"] = 13
    assert q.choose(progress, [], 4, "b", "a", 1)[0] != "profile"
    assert q.choose(progress, [], 3, "a", "a", 1)[0] == "profile"
    assert q.choose(progress, ["profile"], 3, "a", "a", 1)[0] != "profile"
    complete = {(m, s): n for m, s, n, _ in q.PLAN}
    assert q.choose(complete, [], 4, "a", "a", 117) is None


def test_free_cards(monkeypatch):
    data = "4, 16, 81920, 70, 0, GPU-a\n3, 20480, 81920, 70, 0, GPU-b\n1, 16, 81920, 84, 0, GPU-c"
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *args, **kwargs: data)
    assert gpu.available([3, 4, 1]) == {4: "GPU-a"}
    monkeypatch.setattr(gpu, "ask", lambda *args: f"{gpu.os.getpid()}")
    assert not gpu.foreign(4)
    monkeypatch.setattr(gpu, "ask", lambda *args: f"{gpu.os.getpid()}\n12345")
    assert gpu.foreign(4)


def test_mass_preflight_and_release():
    counts={(m,s):0 for m,s,_,_ in q.PLAN}
    q0=q.choose(counts,[],3,"x","x",0,mass=(q.L,q.Q))
    assert q0[0]=="mass_"+q.L and q0[1][1:]==["src/mass_run.py",q.L]
    assert q.choose(counts,[q0[0]],5,"b","x",0,mass=(q.L,q.Q))[0]=="mass_"+q.Q
    assert q.choose(counts,[q0[0]],5,"b","x",0,mass=(q.L,))[0]==q.Q
    done={(m,s):n for m,s,n,_ in q.PLAN}
    assert q.choose(done,[],3,"x","x",117,mass=(q.L,))[0]==q0[0]
    assert q.choose(done,[q0[0]],5,"b","x",117,mass=(q.L,)) is None


def test_matching_screen_before_independent_confirmation():
    counts = {(m, s): 0 for m, s, _, _ in q.PLAN}
    counts[q.Q,'pair']=13
    counts[q.Q,'core-dev']=counts[q.Q,'attic-dev']=15
    for busy in ([], [q.Q]):
        model, cmd=q.choose(counts,busy,5,'b',None,0,allow_profile=False)
        assert model==q.Q and '--panel-only' in cmd and '--reverse' not in cmd
        assert 'pair' not in cmd and 'core-test' not in cmd
    counts[q.Q,'core-dev']=counts[q.Q,'attic-dev']=65
    assert q.choose(counts,[q.Q],5,'b',None,0,allow_profile=False)[0]==q.L


def test_pending_sealed_work_is_dispatched_only_once():
    completed={(m,s):n for m,s,n,_ in q.PLAN}
    trials=[("amend",q.L,1)]
    key,command=q.choose(completed,[],3,"x","x",117,studies=trials)
    assert key=="trial_amend_"+q.L and "--study-only" in command
    assert q.choose(completed,[key],5,"b","x",117,studies=trials) is None
    completed[q.L,"core-test"]-=1
    assert q.choose(completed,[],5,"b","x",117,studies=trials)[0]==q.L
    assert q.choose(completed,[],5,"b","x",117,studies=[("amend",q.L,7)])[0]==key


def test_saved_masks_detect_bitflip(tmp_path, monkeypatch):
    monkeypatch.setitem(a.ARCH, "fake", (1, 1))
    raw = tmp_path / "fake_attic-test_001.jsonl"
    packed = raw.with_suffix(".npz")
    rows = []
    for idx, name in enumerate(a.EXTRA):
        rows.append(dict(model="fake", method=name, id="001", arm="base", keep=.05, n_ctx=400,
                         mask_index=idx, mask_file=packed.name, restore_n=8*idx,
                         kv_bytes=20*512, actual_keep=.05))
    raw.write_text("".join(json.dumps(x) + "\n" for x in rows))
    masks = np.zeros((2, 1, 1, 408), dtype=bool)
    masks[0, :, :, :20] = masks[1, :, :, :12] = masks[1, :, :, 400:] = True
    def save():
        np.savez(packed, masks=np.packbits(masks, axis=-1, bitorder="little"),
                 n=400, continued=[400,408], fields=[f"001:{m}:0.05:base" for m in a.EXTRA])
    save()
    assert a.verify(raw, packed)["records"] == 2
    masks[1, :, :, 400] = False
    save()
    with pytest.raises(ValueError, match="restoration"):
        a.verify(raw, packed)


def test_mid_load_race_exits_only_current_worker(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","5")
    seen=gpu.threading.Event()
    worker=gpu.threading.main_thread()
    monkeypatch.setattr(gpu,"foreign",lambda _: gpu.threading.current_thread()!=worker)
    monkeypatch.setattr(gpu._thread,"interrupt_main",seen.set)
    with pytest.raises(SystemExit) as exc:
        with gpu.exclusive_load(interval=.002):
            assert seen.wait(1)
    assert exc.value.code==75


def test_loading_does_not_swallow_own_errors(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","3")
    monkeypatch.setattr(gpu,"foreign",lambda _:False)
    with pytest.raises(RuntimeError,match="genuine failure"):
        with gpu.exclusive_load():
            raise RuntimeError("genuine failure")
    calls=iter([False,True])
    monkeypatch.setattr(gpu,"foreign",lambda _:next(calls))
    with pytest.raises(SystemExit) as exc:
        with gpu.exclusive_load():
            raise RuntimeError("collision")
    assert exc.value.code==75

