import itertools
import numpy as np
import pytest
from replay_cost import lru, optimal
from replay_public import compare, workload
from replay_rule import allocation, nearest
from replay_multi_report import coverage, summarize, ARMS
from replay_tokens import min_cost_curve


def test_cache_churn():
    assert lru([1,2,1,3,1,2],2) == (3,1)
    assert lru([1,2,3]*3,2) == (3,6)
    assert lru([1,2,3]*3,3) == (3,0)
    with pytest.raises(ValueError):
        lru([],0)


@pytest.mark.parametrize("budget",[0,1.5,2.1,3,8,20])
def test_oracle_is_exact_for_small_sets(budget):
    d = [0.,.5,-1.,.25,.1,1/3,1.]
    c = [1.,1.,2.,1.,2.,.5,4.]
    out = optimal(d,c,budget)
    options = [s for k in range(len(d)+1) for s in itertools.combinations(range(len(d)), k)
               if sum(c[i] for i in s)<=budget]
    best = max(sum(d[i] for i in s) for s in options)
    assert out["gain"] == pytest.approx(best)
    assert len(set(out["selected"])) == len(out["selected"])
    assert out["extra"] == min(sum(c[i] for i in s) for s in options
                                if sum(d[i] for i in s)==pytest.approx(best))


def test_tradeoffs_and_ties():
    a = np.array([.5,0,1,.25])
    b = np.array([1,.25,.5,.25])
    r = compare(a,b)
    assert [r[k] for k in ("win","tie","loss","min_count")] == [2,1,1,1]
    assert compare(b,a)["min_count"] == 0
    assert compare([0]*3,[1]*3)["min_count"] == 3
    with pytest.raises(ValueError):
        compare([1],[np.nan])
    s = np.array([9,2,2,2])
    w = allocation(s,.5)
    result = workload(a,b,dict(priority=s),.5)
    assert w.sum() == pytest.approx(2)
    assert result["priority"] == pytest.approx(100*np.mean(a+w*(b-a)))
    assert result["oracle"] == pytest.approx(r["oracle"])
    # No allocation to known harmful cases, even if the cap is loose.
    assert workload(a,b,{},1.)["oracle"] == pytest.approx(r["oracle"])


def test_neighbors_without_query_or_label_at_inference():
    x = np.array([[1,0],[1,0],[3,0]],dtype=float)
    y = np.array([.25,.75,1.])
    assert list(nearest(x,y,x,k=1)) == [.5,.5,1.]


def test_token_cap_cannot_split_a_document():
    best, target = min_cost_curve([1., .5, .25, -.5], [10, 6, 3, 2])
    assert target == 75
    assert best[target:].min() == 13
    assert np.where(best <= 9)[0].max() == 45
    with pytest.raises(ValueError):
        min_cost_curve([.123],[1])


def test_document_decision_cannot_see_next_question():
    doc = dict(id="example", historical_replay_stage_s=10., unique_s=1.,results=[])
    for a,b in [(1,0),(0,1),(1,1),(1,1)]:
        doc["results"].append(dict(outputs={m:dict(score=(b if m.startswith("replay") else a))
                                            for m in ARMS}))
    r = summarize([doc],"score")["primary"]
    assert r["best_question"] == 100 and r["best_document"]["score"] == 75
    assert r["docs_mixed"] == 1
    assert r["protect_all"]["count"] == 1 and r["best_document"]["lost_vs_replay"] == 1
    for i, q in enumerate(doc["results"]):
        for key, output in q["outputs"].items():
            output["stopped"] = not (i==1 and key=="unique_ls")
    c = coverage([doc])
    assert c["subsets"] == [.25,.5,.75,1.]
    assert c["capped_as_hits"]["documents"] == 0
    assert c["complete_only"]["pairs"] == 3
