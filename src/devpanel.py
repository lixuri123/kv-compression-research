"""Shared sampling frame for the first, fixed-size development panels."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "results" / "round2"
METHODS = ("reference", "smooth", "left", "bridge", "bridge_weak", "bridge_vote",
           "consensus", "spread", "group")
HOSTS = {"attic": "restore_attic", "kvzip": "restore"}
STAGES = {"attic": "attic-dev", "kvzip": "core-dev"}
MODEL = "Qwen3-8B"


@lru_cache(maxsize=8)
def sample(limit=5, start=0, split="dev"):
    counts = Counter()
    rows = []
    for r in map(json.loads, (ROOT / "data/ruler.jsonl").read_text().splitlines()):
        if r["split"] != split:
            continue
        if start <= counts[r["task"]] < limit:
            rows.append(r)
        counts[r["task"]] += 1
    assert 0 <= start < limit <= 50 and len(counts) == 13 and set(counts.values()) == {50}
    assert len(rows) == 13*(limit-start)
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def dest(model, source, row):
    return PANEL / "raw" / f"{model}_{source}_{row['id']}.jsonl"


def original(source, row, model=MODEL):
    return ROOT / "results" / "raw" / f"{model}_{STAGES[source]}_{row['id']}.jsonl"

