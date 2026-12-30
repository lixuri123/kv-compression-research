import pytest
from length_smoke import metrics, normalized, ARMS


def test_short_answer_normalization():
    assert normalized("The Cat, a DOG!")==["cat", "dog"]
    assert metrics("The answer", ["wrong", "Answer!"])=={"em":1., "f1":1.}
    assert metrics("blue blue", ["blue"])["f1"]==pytest.approx(2/3)
    assert metrics("", ["New York"])["em"]==0


def test_all_long_smoke_budgets_have_peak():
    assert len(ARMS)==len(set(ARMS))==16
    for b in (16,32,64,96,128,192,256):
        assert f"{b}.code.peak" in ARMS
