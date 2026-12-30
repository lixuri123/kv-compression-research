"""CWE transfer scoring and token-boundary checks. No model forward pass."""
from collections import Counter

import pytest

import frequency_transfer as ft
from strict_readout import rescore


def test_development_only_and_official_targets():
    assert ft.DOCS == ("cwe-071","cwe-114","cwe-125","cwe-327","cwe-377")
    for doc in ft.DOCS:
        row = ft._development_row(doc)
        assert (row["id"],row["task"],row["split"],row["max_new"]) == (doc,"cwe","dev",120)
        active = row["context"].splitlines()[-1].split()[1::2]
        assert len(active) == 630
        assert {w for w,n in Counter(active).items() if n == 30} == set(row["answers"])
        text = ", ".join(reversed(row["answers"]))
        assert ft.grade_transfer(text,row) == dict(score=100.,strict=10,strict10=10)
    with pytest.raises(ValueError, match="Only the five"):
        ft.load_transfer("", "cwe-000", None)


def test_substrings_and_hyphenated_words():
    row = dict(task="cwe",answers=["blue","blue-eyed","stock-in-trade","trade","cat","atlas",
                                  "slot","dinner","bench","apple"])
    text = "1. BLUE-EYED, 2. stock-in-trade 3. catfish 4. ATLAS, 5. atlas."
    graded = ft.grade_transfer(text,row)
    assert graded == dict(score=60.,strict=3,strict10=3)
    assert graded["strict"] == 10 * rescore(row,text)["careful"]


def test_repeats_and_extra_guesses():
    row = ft._development_row("cwe-114")
    text = "glory, "*8 + "don't, cross-stitch, roll"
    assert ft.grade_transfer(text,row) == dict(score=30.,strict=3,strict10=2)
    assert ft.grade_transfer("",row) == dict(score=0.,strict=0,strict10=0)
    assert ft.grade_transfer(text.replace("'","’"), row)["strict10"] == 2
    with pytest.raises(ValueError,match="CWE"):
        ft.grade_transfer(text,dict(task="cwe",answers=["glory"]*10))


def test_128_peak_reuses_original_question_boundary(monkeypatch):
    data = ft._development_row("cwe-071")
    events = []
    state = object()
    meta = dict(arm=ft.ARM,limit=120,slots=1,payload=110,sha="fixture")
    def read(name, row, prefix, body):
        assert name=="Qwen3-8B" and row==data and prefix==[1] and body==[2]
        return 11,{}
    def prepare(x, arm):
        assert x==11 and arm=="128.code.peak"
        events.append("peak")
        return state,meta,None
    def pack(text,tok):
        events.append(text)
        return [3] if text==data["question"] else [5]
    monkeypatch.setattr(ft,"template",lambda tok: ([1], [4]))
    monkeypatch.setattr(ft,"pack_context",lambda text,tok,prefix: [2] if text==data["context"] else [])
    monkeypatch.setattr(ft.fit_bank,"read",read)
    monkeypatch.setattr(ft,"one",prepare)
    monkeypatch.setattr(ft,"pack_ids",pack)
    assert ft.load_transfer("Qwen3-8B","cwe-071",None)==(state,meta,[3,4,5],data)
    assert events == ["peak",data["question"],data["answer_prefix"]]
