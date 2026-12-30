"""Reprice the completed usage runs. No new forward pass or counterfactual accuracy."""
from math import floor, isfinite
from statistics import mean
from usage_report import MODELS, data, disk_costs


def first_win(deficit, cost, maximum=5):
    """Minimum integer number of *additional* Full misses giving a strict time win."""
    if not (isfinite(deficit) and isfinite(cost) and cost > 0 and maximum >= 0):
        raise ValueError("invalid deficit, miss penalty or miss limit")
    value = max(0, floor(deficit / cost) + 1)
    return value if value <= maximum else None


def calculate(model):
    build, serve, rows = data(model)
    times = build["seconds"]
    pre, replay = times["prefill"], times["replay"]
    disk = disk_costs(model, build)["full"]
    query_count = len(serve["questions"])
    full, compressed = [
        [sum(rows[arm, q, r]["wall"] for q in range(query_count)) for r in range(serve["reps"])]
        for arm in ("full", "64")
    ]
    other = times["restore"] + times["encode_64"]
    gap = [other + k - f for k, f in zip(compressed, full, strict=True)]
    diff = mean(gap)
    maximum = query_count - 1
    return dict(
        full=pre + mean(full), current=pre + replay + other + mean(compressed),
        free=pre + other + mean(compressed), free_gap=diff,
        free_gap_range=(min(gap), max(gap)),
        full_recompute_once=2 * pre + mean(full),
        full_reload_all=pre + mean(full) + maximum * disk,
        one_miss_allowance=pre - diff,
        current_wins_after=first_win(diff + replay, pre, maximum),
        free_wins_after=first_win(diff, pre, maximum),
        free_wins_after_disk=first_win(diff, disk, maximum),
        per_round=[(first_win(d+replay,pre,maximum), first_win(d,pre,maximum)) for d in gap],
    )


if __name__ == "__main__":
    for name, label in MODELS.items():
        print(label)
        for key, value in calculate(name).items():
            print(key, round(value, 3) if isinstance(value, float) else value)
