import pytest

from allocation_ceiling import ceiling, complete


def record(score, size=50, limit=50):
    return dict(score=score, payload=size, cap=limit)


def test_complete_does_not_add_unpaired_tasks():
    assert complete(["a-01","a-02","b-02"], ["a","b"]) == ["02"]


def test_best_fixed_compared_to_per_document_choice():
    x = {"a-01":{"p":record(.5), "q":record(.25,49)},
         "a-02":{"p":record(.5), "q":record(1)}}
    r = ceiling(x, ("p","q"))
    assert r["best_fixed"] == ["q"]
    assert r["fixed"] == 62.5 and r["oracle"] == 75 and r["gain"] == 12.5
    assert set(r["improved"]) == {"a-01"}
    assert r["max_byte_spread"] == 1


@pytest.mark.parametrize("bad", [record(1,51), record(1,49,49)])
def test_mismatch_rejected(bad):
    with pytest.raises(ValueError):
        ceiling({"x":{"p":record(.5),"q":bad}}, ("p","q"))
