from collections import Counter
import copy
import json

import pytest

from frequency_data import COUNTS, generate, validate


@pytest.fixture(scope="module")
def rows():
    return generate()


def test_protocol_and_counts(rows):
    assert len(rows) == 12
    validate(json.loads(json.dumps(rows)))
    for r in rows:
        counts = Counter(r["words"])
        assert len(counts) == 120
        assert all(len(w) == 5 for w in set(counts).union(r['absent']))
        assert Counter(counts.values()) == {30: 4, 24: 2, 20: 2, 17: 2, 16: 2, 13: 2, 9: 2, 3: 104}
        assert set(r["top"]) == {k for k, n in counts.most_common(10)}
        assert [(p["na"], p["nb"]) for p in r["pairs"]].count((30, 3)) == 1
        assert sorted((p["na"], p["nb"]) for p in r["pairs"]) == sorted(
            [*COUNTS, *((lo, hi) for hi, lo in COUNTS)])


def test_mirrors(rows):
    for i in range(6):
        left, right = rows[2*i:2*i+2]
        assert left["layout"] == right["layout"] == i
        assert left["present"] == right["present"]
        assert left["absent"] == right["absent"]
        x, y = left["words"], right["words"]
        assert sum(u != v for u, v in zip(x, y)) == 8 * 29
        for p in left["pairs"]:
            for w in (p["a"], p["b"]):
                assert x.index(w) == y.index(w) < 64
                assert x[::-1].index(w) == y[::-1].index(w) < 64


def test_reject_broken_pair(rows):
    data = copy.deepcopy(rows)
    data[1]["pairs"][0]["na"] += 1
    with pytest.raises(ValueError, match="pair count"):
        validate(data)


def test_reject_corrupted_context(rows):
    data = copy.deepcopy(rows)
    data[3]["context"] += " changed"
    with pytest.raises(ValueError, match="context"):
        validate(data)
