"""Per-example RULER score on [0, 1], matching NVIDIA KVPress."""

import re


_CONTROL = re.compile(r"[\x00-\x1f]")


def score(row: dict, pred: str) -> float:
    """Match the generated continuation only, excluding the answer prefix.

    QA references are aliases. All other tasks receive partial credit for
    the fraction of references present, even when order differs.
    """
    refs = row["answers"]
    if not refs:
        raise ValueError("RULER requires at least one reference")
    text = _CONTROL.sub("", pred.strip()).strip().lower()
    hits = [ref.lower() in text for ref in refs]
    if row["task"].split("_")[0] == "qa":
        return float(any(hits))
    return sum(hits) / len(refs)
