import pytest

from value_review import accounting, working_point, same_budget


def test_fixed_cost_and_tail():
    for lh in (256, 288):
        small, large = [accounting(n, lh, 128) for n in (4096, 65536)]
        assert small["fixed_saving_pct"] == pytest.approx(27.83203125)
        assert small["fixed_saving_pct"] == pytest.approx(16 * large["fixed_saving_pct"])
        assert small["extra_per_head"] == pytest.approx(4560 / 68, abs=1/lh)
        assert small["ideal_history_plus_new"] == pytest.approx(4608 / 544, abs=1e-4)
        with pytest.raises(ValueError):
            accounting(512, lh, 128)


def test_threshold_on_score_not_unweighted_ratio():
    full = {f"task_{j}-{k}": v for j in range(13) for k, v in enumerate((1, .5, 1, .5))}
    s = {i: 0.95 * x for i, x in full.items()}
    row = working_point(full, s)
    assert row["margin_pp"] == pytest.approx(0)
    assert row["low"] == pytest.approx(0)
    assert row["retained_pct"] == pytest.approx(95)
    assert (row["lost"], row["rescued"]) == (26, 0)
    del s["task_1-1"]
    with pytest.raises(ValueError):
        working_point(full, s)


def test_calibration_excludes_independent_codec():
    values = {"full": 1., "64.ref.exact22": .3, "64.code.ls": .5, "64.code.norm": .55,
              "64.code.dual": .4, "64.code.peak": .6, "64.code.sphere": .7}
    table = {k: {f"task_{j}-{i}": v for j in range(13) for i in range(4)} for k, v in values.items()}
    tests = same_budget(table, 64)
    for k, delta in (("calibration", 5.), ("reallocation", 20.), ("all", -10.)):
        assert tests[k]["against_best"]["gain_pp"] == pytest.approx(delta)
