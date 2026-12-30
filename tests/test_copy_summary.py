import numpy as np
import pytest
import torch

from copy_summary import contrast
from copy_similarity import probability_summary, rows_overlap
from copy_uuid_probe import exchange


def test_same_budget_retention():
    panel = {}
    for i, (full, old, new) in enumerate([(1, 0, 1), (1, 1, .5), (0, 0, 1), (1, 1, 1)]):
        for name, value in [("full", full), ("128.peak.base", old), ("128.peak.gain", new)]:
            panel[i, name] = dict(payload=81, slots=10, limit=100, id=i, model="local",
                                  score=value, strict=value, swap_fraction=.25)
    stats = contrast(panel, list(range(4)), 128)
    assert (stats["up"], stats["down"], stats["n"]) == (2, 1, 4)
    assert (stats["full"], stats["kept_before"], stats["kept_after"]) == (3, 2, 2)
    assert stats["delta"] == stats["careful"] == 37.5
    assert stats["replaced"] == 25
    panel[2, "128.peak.gain"]["payload"] = 83
    with pytest.raises(ValueError, match="Unmatched payload"):
        contrast(panel, list(range(4)), 128)


def test_replay_convergence():
    stats = probability_summary(-np.log([[.3, .8, .9], [1., .7, .85]]))
    assert stats["difference"] == pytest.approx(.1)
    assert stats["near_one"] == pytest.approx(1/3)
    masks = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=bool)
    assert rows_overlap(*masks) == {"overlap": .5, "new_overlap": 1.}
    assert rows_overlap(*masks[[0, 0, 1]])["new_overlap"] is None
    with pytest.raises(ValueError, match="different budgets"):
        rows_overlap(masks[0], masks[1], np.zeros(4, dtype=bool))


def test_same_head_exchange():
    before = torch.zeros(1, 2, 16, dtype=torch.bool)
    after = torch.zeros_like(before)
    before[..., :4] = after[..., :4] = True
    before[0,0,[4,5,9]] = True
    after[0,0,[6,7,8]] = True
    # No suitable non-record control in head 1. Do not transfer the swap.
    before[0,1,9] = after[0,1,5] = True
    weights = torch.arange(16).expand(1, 2, 16)
    a, b, count = exchange(before, after, weights, 9, (8,11))
    assert count == 1
    assert torch.equal(a[0,1], after[0,1]) and torch.equal(b[0,1], after[0,1])
    assert a[0,0,9] and b[0,0,5]
    assert not a[0,0,6] and not b[0,0,6]
    assert a[0,0,8] and b[0,0,8]
