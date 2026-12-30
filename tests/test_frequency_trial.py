import pytest
import torch

import frequency_report as report
import frequency_trial as trial
from frequency_data import generate, _tokenizers
from packed import template


def test_same_mask_preserves_order_and_restore():
    rows = torch.arange(2*3*13*2*128).reshape(2,3,13,2,128).to(torch.bfloat16)
    mask = torch.arange(30).reshape(2,3,5) % 3 == 1
    state = trial.same_mask_store({"rows":rows},mask)
    expected = torch.cat([rows[i,j,list(torch.where(mask[i,j])[0])+list(range(5,13))]
                          for i in range(2) for j in range(3)])
    assert state.start == 13 and torch.equal(expected,state.rows)
    assert torch.equal(state.counts,mask.sum(-1)+8)


def test_prompt_and_mirrors():
    rows = generate()
    for tok in _tokenizers():
        widths = set()
        for row in rows:
            tests, question = trial.prompts(tok,row,template(tok)[1])
            assert len(tests) == 20 and len(question)
            for i in range(8):
                left, right = tests[2*i:2*i+2]
                assert left[2:] == right[2:]
                assert left[1] != right[1]
                assert tok.decode([left[2]]) == " "+row["pairs"][i]["a"]
            widths.add(tuple(len(t[1]) for t in tests))
        assert len(widths) == 1


def test_sign_and_order():
    pair = dict(a="alpha", b="bravo", na=3,nb=30)
    obs = {"p0.0":dict(delta=-4., chosen=-1, candidate_mass=.7),
           "p0.1":dict(delta=2., chosen=0, candidate_mass=.3)}
    z = report.pair_result(pair,obs,0)
    assert z["margin"] == 1 and z["acc"] == 1 and z["disagree"] == 1
    assert z["first_correct"] == z["in_pair"] == z["mass"] == z["order_acc"] == .5
    twin = {**pair,"na":30,"nb":3}
    change = report.paired({**pair,**z},{**twin,"margin":-1})
    assert change["shift"] == change["switch"] == change["both"] == 0
    assert change["positive"] == .5
    change = report.paired({**pair,**z},{**twin,"margin":3})
    assert change["both"] == change["switch"] == change["positive"] == 1
    assert change["shift"] == 2
    with pytest.raises(ValueError):
        report.paired({**pair,**z},{**pair,**z})


def test_list_scoring():
    r = dict(top=["peach","apple"],words=["creek","apple","peach"])
    metrics, chosen = report.list_result("Peach,Peach, peaches, CREEK, creek, red-apple.",r)
    assert metrics["correct"] == 1 and metrics["duplicate"] == 2
    assert metrics["distractor"] == 1 and metrics["outside"] == 2
    assert metrics["missing"] == 4 and "apple" not in chosen
    m, _ = report.list_result("peach "*10+"apple",r)
    assert m["duplicate"] == 9 and m["extra"] == 1 and m["correct"] == 1 and m["all_hits"] == 2
    m, _ = report.list_result("peach "*9+"and apple",r)
    assert m["correct"] == 1 and m["without_and"] == m["all_hits"] == 2


def test_presence_bias_and_holdout():
    data = [dict(layout=i,id=f"{i}{letter}",delta=x+i,count=n)
            for i in range(2) for letter in "ab" for x,n in zip((7,6,1,2),(3,30,0,0))]
    assert report.presence_rank(data) == dict(auc=1.,gap=5.,loo=1.)
    for q in data:
        if q["layout"] == 1:
            q["delta"] += 10
    assert report.presence_rank(data)["loo"] == .5


def test_baselines_and_aggregation():
    rows = generate()
    baselines = report.local_baselines(rows)
    assert baselines["head630"] == dict(wide=1,close=1,list=10)
    assert baselines["head128"]["wide"] == baselines["tail128"]["wide"] == 46/48
    pairs, lists, presence = [], [], []
    for r in rows[:2]:
        data = dict(model="test", sizes={"full":{"slots":630*288}}, prefix={"n":"630"},
                    copies={b:[5]*630 for b in ("64","128")}, tests={}, lists={})
        for a in trial.ARMS:
            tests = {}
            for i, p in enumerate(r["pairs"]):
                for j in (0,1):
                    sign = 1 if p["na"] > p["nb"] else -1
                    tests[f"p{i}.{j}"] = dict(delta=(-1 if a == "128.peak" else 1)*sign,
                                               chosen=0,candidate_mass=.75)
            for i in range(4):
                tests[f"w{i}"] = dict(delta=1,chosen=1,candidate_mass=.9)
            data["tests"][a] = tests
            data["lists"][a] = {str(p):dict(text=", ".join(r["top"]),tokens=[1],stopped=True)
                                for p in trial.PENALTIES}
        x,y,z = report.tabulate(data,r)
        pairs.extend(x)
        lists.extend(y)
        presence.extend(z)
    stats, clusters = report.summarize(pairs,lists,presence)
    assert len(clusters) == len(trial.ARMS)
    assert stats["full"]["wide"]["acc"] == 1 and stats["full"]["presence"]["acc"] == .5
    assert stats["128.peak"]["wide"]["diff"] == -1
    assert stats["128.peak"]["wide"]["lost"] == stats["128.peak"]["wide"]["restored"] == 8
    assert stats["128.peak"]["all"]["hit"] == 1 and stats["128.peak"]["all"]["intrusion"] == 0
    assert stats["128.peak"]["wide"]["both"] == 0
