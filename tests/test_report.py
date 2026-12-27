"""CPU-only checks for result aggregation, including incomplete GPU shards."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import report


def row(i=0, method="full", score=1, **override):
    base = {
        "model": "Qwen3-8B",
        "split": "dev",
        "suite": "ruler",
        "task": "mk2",
        "id": str(i),
        "method": method,
        "keep": 1.0 if method == "full" else 0.05,
        "arm": "base",
        "score": score,
        "pred": "abc",
        "answers": ["abc"],
        "n_gen": 3,
        "gpu": "A100:4",
        "kv_bytes": 128 if method == "full" else 8,
        "peak_mb": 21000,
        "prefill_ms": 5.0,
        "compress_ms": 4.0,
        "ttft_ms": 12.0,
        "tpot_ms": 2.0,
    }
    return {**base, **override}


def pair(g, density, arm="base", method="kvzip", n_wrong=0):
    for i, (swap, query) in enumerate(sorted(report.expected(density))):
        yield row(
            f"{g}.{density}.{swap}.{query}",
            method,
            int(i >= n_wrong),
            suite="pair",
            task="assoc",
            density=density,
            swap=swap,
            query=query,
            group=g,
            arm=arm,
            wrong_source="other_target" if i < n_wrong else "correct",
            key_cov=0.1,
            val_cov=0.2,
            record_cov=0.15,
        )


def test_partial_and_macro():
    rows = [row(i) for i in range(2)] + [row(2, task="other")]
    rows += [row(i, "kvzip", score=0.5) for i in range(2)]
    rows += [row(2, "kvzip", score=0, task="other"), row(3, "kvzip", score=0)]
    item = next(r for r in report.ruler_scores(rows) if r["task"] == "ALL" and r["method"] == "kvzip")
    assert item["n"] == 4 and item["paired"] == 3
    assert item["full_correct_to_zero"] == 1
    assert item["full_correct_to_partial_or_fail"] == 3
    assert item["score"] == pytest.approx(1 / 6)
    assert item["vs_full"] == -0.75
    assert item["vs_full_lo"] is None  # singleton stratum


def test_paired_contrasts_and_support():
    data = [
        row(0, n_ctx=100, kv_bytes=1000),
        row(1, n_ctx=100, kv_bytes=1000),
        row(0, "kvzip", 0, n_ctx=100, kv_bytes=50),
        row(1, "kvzip", 1, n_ctx=100, kv_bytes=50),
        row(0, "restore", 1, n_ctx=100, kv_bytes=50),
        row(1, "restore", 1, n_ctx=100, kv_bytes=51),
        row(2, "restore", 0, n_ctx=100, kv_bytes=50),
    ]
    overall = next(r for r in report.ruler_contrasts(data) if r["task"] == "ALL")
    assert overall["paired"] == 2 and overall["diff"] == 0.5
    assert overall["gains"] == 1 and overall["unmatched_budget"] == 1
    audit = next(r for r in report.support(data) if r["method"] == "restore")
    assert audit["byte_errors"] == 1 and audit["missing_full"] == 1
    assert audit["different_inputs"] == 0


def test_paired_bootstrap_keeps_matched_predictions():
    rows = [row(i, m, i % 2) for i in range(20) for m in ("full", "kvzip")]
    rr = next(r for r in report.ruler_scores(rows) if r["method"] == "kvzip")
    assert 0 < rr["score_lo"] < rr["score"] < rr["score_hi"] < 1
    assert rr["vs_full_lo"] == rr["vs_full_hi"] == 0


def test_failure_matrix():
    data = []
    for i, bits in enumerate(report.PATTERNS):
        data += [row(i)] + [row(i, m, int(val)) for m, val in zip(report.CORE, bits)]
    data += [row(13), row(14, method="kvzip", keep=0.1)]
    data += [row(15, m, 0.5) for m in ("full", *report.CORE)]
    matrix, counts, examples = report.classify(data)
    count = next(r for r in counts if r["keep"] == 0.05)
    assert count["complete"] == 9 and count["pending"] == 1
    assert len(examples) == 9
    assert count["F"] == 1 and count["C"] == 1 and count["B"] == 1
    assert sum(r["pattern"] == "F" for r in matrix) == 1


def test_density_swap_matching():
    data = []
    for g in range(6):
        data.extend(pair(g, 1))
        data.extend(pair(g, 4, n_wrong=2))
        data.extend(pair(g, 4, method="full"))
        data.extend(pair(g, 4, arm="sham", n_wrong=1))
        data.extend(pair(g, 4, arm="record"))
    data.pop()  # One last record arm is incomplete.
    stats, contrasts = report.pair_summary(data)
    rec = next(r for r in stats if r["arm"] == "record")
    assert rec["n"] == 23 and rec["complete_groups"] == 5
    assert rec["four_correct"] == 5
    assert rec["switch"] == 1
    gap = next(r for r in contrasts if r["comparison"] == "sham")
    assert gap["groups"] == 5 and gap["paired"] == 20
    assert gap["diff_lo"] == gap["diff_hi"] == 0.25
    assert gap["gains"] == 5 and gap["losses"] == 0
    d = next(r for r in contrasts if r["comparison"] == "density1")
    assert d["diff"] == -1 and d["paired"] == 6
    matched = next(r for r in stats if r["method"] == "kvzip" and r["arm"] == "base" and r["density"] == 4)
    assert matched["score_on_full_correct"] == 0.5
    assert matched["other_target"] == 12 and matched["other_on_full_correct"] == 0.5


def test_split_gpu_and_timing():
    rows = [
        row(gpu="0"),
        row(1, gpu="0", tpot_ms=99, n_gen=1),
        row(2, gpu="1"),
        row(3, split="test"),
    ]
    assert len(report.timing(rows)) == 3
    gpu0 = next(x for x in report.timing(rows) if x["gpu"] == "0")
    assert gpu0["tpot_ms_n"] == 1
    assert gpu0["tpot_ms_med"] == 2


def test_read_duplicate_and_tail(tmp_path):
    data = [row(), row(), row(1), row(1, score=0, pred="bad"), row(2, score=1.1)]
    (tmp_path / "x.jsonl").write_bytes(("\n".join(map(json.dumps, data)) + "\n").encode() + b'{"pred":"\xef')
    rr, audit = report.read_logs(tmp_path)
    assert len(rr) == 1 and audit["records"] == 1
    assert len(audit["issues"]) == 4 and audit["conflicts"] == 1


def test_build(tmp_path):
    out = tmp_path / "results"
    data = [row(j, m, task="niah_multikey_2") for j in (1, 2) for m in ("full", *report.CORE)]
    data += list(pair(0, 4)) + list(pair(0, 4, arm="sham")) + list(pair(0, 4, arm="record"))
    (tmp_path / "shard.jsonl").write_text("\n".join(map(json.dumps, data)))
    report.build(tmp_path, out)
    assert "KVzip+" in (out / "report.md").read_text()
    assert (out / "ruler_1.png").stat().st_size > 10000
    assert (out / "ruler_delta_1.png").stat().st_size > 10000
    assert (out / "pair_1.png").stat().st_size > 10000
    assert (out / "ruler_classes.csv").read_text().count("\n") == 2


def test_empty_input(tmp_path):
    audit, tables = report.build(tmp_path, tmp_path / "out")
    assert audit["records"] == 0
    assert not any(tables.values())
