"""Synthetic fixtures only. Do not use actual model outputs as expected scores."""
from copy import deepcopy
import random

import pytest

import frequency_attention_report as report


class Tokenizer:
    def __len__(self):
        return 100

    def decode(self, ids, **options):
        assert options == dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return " ".join(chr(97+i) for i in ids if i != 99)


def entry(text):
    return dict(text=text, tokens=[ord(w)-97 for w in text.split()]+[99], stopped=True)


def fixture(mirror=0):
    model = report.MODELS[0]
    doc = f"f00{'ab'[mirror]}"
    words = list("abcdefghijklmnopqr")
    top = words[:10] if not mirror else words[8:]
    row = dict(id=doc, layout=0, mirror=mirror, words=words, top=top)
    cache = dict(payload=15, limit=16, slots=12*36*8+1000)
    identity = dict(model=model, id=doc)
    old = dict(**identity, sizes={"128.peak":cache}, copies={"128":[2]*18},
               lists={"128.peak":{"1.0":entry("i"), "1.1":entry("i j")},
                      "full":{"1.0":entry(" ".join(top))}})
    votes = {chr(97+i):3 for i in range(18)}
    votes.update({f"z{i}":0 for i in range(323-18)})
    reference = dict(**identity, sizes=old["sizes"], votes={"128":{"peak":votes}})
    lists = {k:entry("i j") for k in report.ARMS}
    lists["pred4"] = entry("i j "+top[3]+" j")
    selected = {k:30 for k in report.ARMS}
    selected.update(base=0,repeat11=0,global2=1000,global4=1000,global8=1000,word4=54)
    selected.update({k:20 for k in report.ARMS if k.startswith("gold")})
    teacher = {k:dict(remaining=[.5]*10, all_words=[.25]*10) for k in report.ARMS}
    first = sorted(top)
    random.Random("prefix-v1/0").shuffle(first)
    d = dict(**identity,version="run",cache=cache,lists=lists,teacher_order=first,
             teacher=teacher, mask_check=True,mass_gap=0.,replay_gap=.0001,seconds=5.,
             n_selected=selected, pred_top=words[:10], selection_sha="d"*64,
             overlaps=dict(pred_shuffle=9,gold_shuffle=10,pred_gold=5),
             replay=dict(base=False,repeat11=True))
    return d,row,old,reference


def check(d, row, old, reference):
    report.verify_record(d,row,report.MODELS[0],"run",old,reference,Tokenizer(),{99})


def test_word_turnover_and_mirror_gap():
    row, twin = fixture(0)[1],fixture(1)[1]
    item = report.paired_hits("i i c d k z",row,twin,"j g c")
    assert item["correct"] == 3 and item["duplicate"] == 1
    assert item["distractor"] == item["outside"] == 1 and item["missing"] == 4
    assert item["opposite"] == 2 and item["mirror_gap"] == 1
    assert item["gained"] == item["lost"] == 2 and item["delta"] == 0
    assert item["new_words"] == "d i" and item["lost_words"] == "g j"


def test_summary_does_not_drop_changing_replays():
    lists, teacher, audit = [], [], []
    for mirror in (0,1):
        d,row,old,ref = fixture(mirror)
        check(d,row,old,ref)
        x,y,z = report.tabulate(d,row,fixture(1-mirror)[1],old)
        lists.extend(x)
        teacher.extend(y)
        audit.append(z)
    s, layouts = report.compare(lists,teacher,audit)
    assert s["base_replayed"] == 0 and s["repeat_replayed"] == 2
    assert s["pred4_above_both"]
    assert s["contrasts"][0]["layout_deltas"] == [1] and layouts[0]["correct_diff"] == 1
    assert s["arms"]["pred4"]["gained"] == 2 and s["arms"]["base"]["correct"] == 2
    assert s["arms"]["base"]["teacher"]["joint"] == .125
    assert "命中从 1 到 2" in report.report({d["model"]:s},audit)
    with pytest.raises(ValueError,match="missing mirror"):
        report.compare(lists,teacher,audit[:1])


def test_joint_probability_averaged_after_multiplication():
    d,row,old,ref = fixture()
    d["teacher"]["base"] = dict(remaining=[.25,.75]*5, all_words=[.75,.25]*5)
    check(d,row,old,ref)
    _, teacher,_ = report.tabulate(d,row,fixture(1)[1],old)
    assert [x["joint"] for x in teacher if x["arm"]=="base"] == [.1875]*10


@pytest.mark.parametrize("problem", ["cache","vote","count","order","mass","prob","truncated","eos","mask"])
def test_reject_invalid_record(problem):
    d,row,old,ref = fixture()
    d = deepcopy(d)
    if problem == "cache":
        d["cache"]["payload"] += 1
    if problem == "vote":
        d["pred_top"][-1] = "k"
    if problem == "count":
        d["n_selected"]["shuffle4"] -= 1
    if problem == "order":
        d["teacher_order"].reverse()
    if problem == "mass":
        d["mass_gap"] = 3e-6
    if problem == "prob":
        d["teacher"]["gold4"]["remaining"][2] = float("nan")
    if problem == "truncated":
        d["lists"]["pred4"]["tokens"].pop()
        d["lists"]["pred4"]["stopped"] = False
    if problem == "eos":
        d["lists"]["repeat11"]["tokens"].insert(0,99)
    if problem == "mask":
        d["mask_check"] = False
    with pytest.raises(ValueError):
        check(d,row,old,ref)


def test_report_requires_complete_mirrors(tmp_path, monkeypatch, capsys):
    """Partial runs are read-only, and the full report requires both mirror documents."""
    import csv
    import json
    from types import SimpleNamespace
    root = tmp_path/"attention"
    readout = tmp_path/"value_readout"
    plan = dict(models=list(report.MODELS[:1]), arms=list(report.ARMS), ids=["f00a","f00b"])
    fixtures = [fixture(i) for i in range(2)]
    for directory in (root, readout, tmp_path):
        (directory/"raw").mkdir(parents=True)
        (directory/"protocol.json").write_text(report.dump(plan))
    ver = report.sha(report.dump(plan).encode())
    monkeypatch.setattr(report, "MODELS", report.MODELS[:1])
    monkeypatch.setattr(report, "OUT", tmp_path)
    monkeypatch.setattr(report, "ROOT", root)
    monkeypatch.setattr(report, "RAW", tmp_path/"raw")
    monkeypatch.setattr(report, "cases", lambda: [f[1] for f in fixtures])
    monkeypatch.setattr(report.experiment, "spec", lambda: plan)
    monkeypatch.setattr(report, "AutoTokenizer", SimpleNamespace(
        from_pretrained=lambda *a,**kw: Tokenizer()))
    monkeypatch.setattr(Tokenizer, "eos_token_id", 99, raising=False)
    monkeypatch.setattr(report, "GenerationConfig", SimpleNamespace(
        from_pretrained=lambda *a,**kw: SimpleNamespace(eos_token_id=[99])))
    for i, (d,row,old,ref) in enumerate(fixtures):
        name = d["model"]+"_"+row["id"]+".json"
        for folder, item in ((root,d),(readout,ref),(tmp_path,old)):
            (folder/"raw"/name).write_text(report.dump(dict(item,version=ver)))
        if i == 0:
            with pytest.raises(ValueError,match="missing records"):
                report.run()
            report.run(partial=True)
            assert "records 1 used 0" in capsys.readouterr().out
            assert not (root/"summary.json").exists()
    report.run(partial=True)
    assert "records 2 used 2" in capsys.readouterr().out
    assert not (root/"summary.json").exists()
    report.run()
    summary = json.loads((root/"summary.json").read_text())
    assert summary["models"][report.MODELS[0]]["documents"] == 2
    for table,n in (("lists",30),("layouts",len(report.COMPARISONS)),("teacher",300),("audit",2)):
        with (root/(table+".csv")).open() as handle:
            assert len(list(csv.DictReader(handle))) == n
