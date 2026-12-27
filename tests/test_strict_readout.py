from strict_readout import rescore,key_bindings
from devpanel import sample


def test_numbers():
    r=dict(task="niah_single_1",answers=["1234567"])
    for s in ["wrong 51234567","12345678","1234567.5","01234567", "x1234567"]:
        assert rescore(r,s)["careful"]==0
    assert rescore(r,"000000 1234567")["first"]==0
    assert rescore(r,"**1234567**.")["first"]==1
    out=rescore(r,"1234567. Also 1234567")
    assert out["first"]==1 and not out["perfect"] and out["extra"]==1


def test_uuid():
    v="4e181a02-b292-4c4e-9922-c5fa30364720"
    r=dict(task="niah_multikey_3",answers=[v])
    assert rescore(r," **"+v.upper()+"**.")["perfect"]
    assert not rescore(r," 4e18-aa-55 then "+v)["first"]
    assert not rescore(r,v+"f")["first"]


def test_pairwise():
    r=sample(1)["niah_multiquery-327"]
    m=key_bindings(r)
    a=list(m);v=list(m.values())
    s="\n".join(f"- {x}: **{y}**" for x,y in zip(a,reversed(v)))
    record=rescore(r,s)
    assert record["first"]==record["score"]==1.
    assert record["misbound"]==record["assigned"]==len(m)
    assert rescore(r,", ".join(v))["assigned"]==0
    assert rescore(r," ".join([v[0]]+v))["first"]==.75


def test_token_overlap():
    v=rescore(dict(task="cwe",answers=["stock-in-trade","latex","wind"]),"stock-in-trade, latext, wind-farm.")
    assert v["score"]==1. and v["careful"]==1/3
    assert rescore(dict(task="qa_1",answers=["sun","the sun"]),"sunset")["careful"]==0
    assert rescore(dict(task="qa_2",answers=["August","May 28"]),"in May 28!")["careful"]==1


def test_registered_niah_references():
    for row in sample(9).values():
        if row["task"].startswith("niah_"):assert rescore(row,", ".join(row["answers"]))["perfect"]==1

