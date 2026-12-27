"""Read-only analysis of the JSONL experiment logs. Never imports a model."""

import argparse
import csv
import json
import math
import operator
import os
from collections import Counter, defaultdict
from functools import lru_cache, reduce
from pathlib import Path
from zlib import crc32

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHOD = {
    "full": "Full KV",
    "random": "Random",
    "stream": "StreamingLLM",
    "snap": "SnapKV",
    "kvzip": "KVzip+",
    "kvgrad": "KVgrad",
    "restore": "RestoreKV+",
    "attic": "Attic-KV",
    "restore_attic": "RestoreKV+ + Attic",
}
COLORS = dict(
    zip(
        METHOD,
        [
            "#24374a",
            "#9d9d9d",
            "#80538a",
            "#b46b1e",
            "#176795",
            "#aa3543",
            "#147b68",
            "#846509",
            "#34349a",
        ],
    )
)
ARMS = {
    "base": "原选择",
    "key": "补实体",
    "value": "补数值",
    "record": "补整条",
    "sham": "无关补回",
}
CORE = ("kvzip", "kvgrad", "restore")
COMPARISONS = [
    ("restore", "kvzip"),
    ("kvgrad", "kvzip"),
    ("attic", "kvzip"),
    ("restore_attic", "restore"),
    ("restore_attic", "attic"),
]
PATTERNS = {
    "111": "A",
    "000": "B",
    "100": "C",
    "010": "D",
    "001": "E",
    "110": "CD",
    "101": "CE",
    "011": "DE",
}
SEED = 271227
REPS = 5000
GROUP = ("model", "split", "method", "keep")
FULL = 1 - 1e-9


def avg(vals):
    ns = [n for n in vals if n is not None]
    return sum(ns) / len(ns) if ns else None


def group(rows, *cols):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[c] for c in cols)].append(row)
    return dict(sorted(out.items()))


def identity(r):
    if r["suite"] == "pair":
        return (r["group"], r["density"], r["swap"], r["query"])
    return (r["task"], r["id"])


def number(v):
    if v is None or v == "":
        return None
    n = float(v)
    return n if math.isfinite(n) else None


def read_logs(raw):
    """Use each item once, and quarantine inconsistent resumption attempts."""
    records, conflicts, issues = {}, set(), []
    files = sorted(raw.glob("*.jsonl"))
    for path in files:
        with path.open("rb") as fh:
            for i, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                loc = f"{path.name}#{i}"
                try:
                    r = json.loads(line)
                    if not isinstance(r, dict) or r["suite"] not in ("ruler", "pair") or r["id"] in (None, ""):
                        raise ValueError("invalid suite or id")
                    r["id"] = str(r["id"])
                    r["keep"], r["score"] = float(r["keep"]), float(r["score"])
                    if not (0 < r["keep"] <= 1 and 0 <= r["score"] <= 1):
                        raise ValueError("out-of-range keep/score")
                    if r["method"] == "full" and r["keep"] != 1:
                        raise ValueError("full must have keep=1")
                    if r["suite"] == "pair":
                        for key in ("group", "density", "swap", "query"):
                            r[key] = int(r[key])
                        if (r["swap"], r["query"]) not in expected(r["density"]):
                            raise ValueError("invalid pair cell")
                        r.setdefault("wrong_source", "unknown")
                    row_key = tuple(r[c] for c in (*GROUP, "suite", "arm", "task")) + identity(r)
                    old = records.get(row_key)
                    if old:
                        equal = all(old.get(k) == r.get(k) for k in ("pred", "score", "answers", "n_ctx"))
                        if not equal:
                            conflicts.add(row_key)
                        issues.append([loc, "duplicate" if equal else "conflicting duplicate"])
                    else:
                        records[row_key] = r
                except (ValueError, KeyError, TypeError) as exc:
                    issues.append([loc, str(exc) or "invalid record"])
    for key in conflicts:
        del records[key]
    return list(records.values()), {
        "files": [p.name for p in files],
        "records": len(records),
        "conflicts": len(conflicts),
        "issues": issues,
        "bootstrap_draws": REPS,
        "seed": SEED,
    }


@lru_cache(maxsize=24)
def indices(stratum, n):
    rng = np.random.default_rng(SEED + crc32(str(stratum).encode()))
    return rng.integers(n, size=(REPS, n), dtype=np.int32)


def ci(measures, field, strata):
    """Resample items within each fixed task, or use one average per matched group."""
    arrays = [(k, np.asarray(v, dtype=float)) for k, v in strata.items() if len(v)]
    measures[field] = avg(x.mean() for _, x in arrays)
    lo, hi = field + "_lo", field + "_hi"
    measures[lo] = measures[hi] = None
    if not arrays or min(len(x) for _, x in arrays) < 2:
        return
    boot = np.zeros(REPS)
    for key, x in arrays:
        if np.ptp(x) == 0:
            boot += x[0]
        else:
            boot += x[indices(key, len(x))].mean(axis=1)
    measures[lo], measures[hi] = np.quantile(boot / len(arrays), [0.025, 0.975])


def reference(rows):
    return {identity(r): r for r in rows if r["method"] == "full" and r["arm"] == "base"}


def support(rows):
    """Count comparable pairs. Flag inconsistent source facts and byte accounting."""
    result = []
    for (model, split, suite), tests in group(rows, "model", "split", "suite").items():
        ref = reference(tests)
        for (method, keep, arm), rr in group(tests, "method", "keep", "arm").items():
            pairs = [(r, ref[identity(r)]) for r in rr if identity(r) in ref]
            x = dict(
                zip(
                    ("model", "split", "suite", "method", "keep", "arm"), (model, split, suite, method, keep, arm)
                ),
                n=len(rr),
                n_full=len(ref),
                paired=len(pairs),
                missing_full=len(rr) - len(pairs),
                unmatched_full=len(ref) - len(pairs),
                different_inputs=sum(
                    r.get("answers") != f.get("answers") or r.get("n_ctx") != f.get("n_ctx") for r, f in pairs
                ),
                identical_text=sum(r.get("pred") == f.get("pred") for r, f in pairs),
            )
            checked = [(r, f) for r, f in pairs if r.get("n_ctx") and r.get("kv_bytes") and f.get("kv_bytes")]
            x["byte_checks"] = len(checked)
            x["byte_errors"] = sum(
                r["kv_bytes"] * r["n_ctx"] != f["kv_bytes"] * round(keep * r["n_ctx"]) for r, f in checked
            )
            x["achieved_keep"] = avg(r["kv_bytes"] / f["kv_bytes"] for r, f in checked)
            result.append(x)
    return result


def ruler_scores(rows):
    scores = []
    for (model, split), all_rows in group(rows, "model", "split").items():
        ref = reference(all_rows)
        for (method, keep), rr in group(all_rows, "method", "keep").items():
            by_task = group(rr, "task")
            for task, sub in [(k[0], rs) for k, rs in by_task.items()] + [("ALL", rr)]:
                paired = [(r, ref[identity(r)]) for r in sub if identity(r) in ref]
                hit = [r for r, f in paired if f["score"] >= FULL]
                item = {
                    "model": model,
                    "split": split,
                    "method": method,
                    "keep": keep,
                    "task": task,
                    "n": len(sub),
                    "tasks": len({r["task"] for r in sub}),
                    "paired": len(paired),
                    "paired_tasks": len({r["task"] for r, _ in paired}),
                    "full_correct": len(hit),
                    "full_correct_to_partial_or_fail": sum(r["score"] < FULL for r in hit),
                    "full_correct_to_zero": sum(r["score"] == 0 for r in hit),
                    "score_on_full_correct": avg(r["score"] for r in hit),
                }
                strata, diffs = defaultdict(list), defaultdict(list)
                for r in sorted(sub, key=lambda row: str(row["id"])):
                    strata[r["task"]].append(r["score"])
                    if identity(r) in ref:
                        diffs[r["task"]].append(r["score"] - ref[identity(r)]["score"])
                ci(item, "score", strata)
                ci(item, "vs_full", diffs)
                scores.append(item)
    return scores


def ruler_contrasts(rows):
    """Pair across methods before averaging, even while workers are at different indices."""
    result = []
    for keys, sub in group(rows, "model", "split", "keep").items():
        index = {m: {identity(r): r for r in rs} for (m,), rs in group(sub, "method").items()}
        for left, right in COMPARISONS:
            if left not in index or right not in index:
                continue
            common = sorted(index[left].keys() & index[right].keys())
            grouped = defaultdict(list)
            for key in common:
                grouped[key[0]].append((index[left][key], index[right][key]))
            if not grouped:
                continue
            for task, pairs in [*grouped.items(), ("ALL", reduce(operator.iadd, grouped.values(), []))]:
                stratified = defaultdict(list)
                for a, b in pairs:
                    stratified[a["task"]].append(a["score"] - b["score"])
                output = dict(
                    zip(("model", "split", "keep"), keys),
                    method=left,
                    comparison=right,
                    task=task,
                    paired=len(pairs),
                    tasks=len(stratified),
                    gains=sum(a["score"] > b["score"] for a, b in pairs),
                    losses=sum(a["score"] < b["score"] for a, b in pairs),
                    unmatched_budget=sum(a.get("kv_bytes") != b.get("kv_bytes") for a, b in pairs),
                    unknown_budget=sum(None in (a.get("kv_bytes"), b.get("kv_bytes")) for a, b in pairs),
                )
                ci(output, "diff", stratified)
                result.append(output)
    return result


def classify(rows):
    """Require joint support across Full and all three core methods."""
    matrix, counts, examples = [], [], []
    for (model, split), all_rows in group(rows, "model", "split").items():
        ref = reference(all_rows)
        for (keep,), sub in group([r for r in all_rows if r["method"] != "full"], "keep").items():
            methods = defaultdict(dict)
            for r in sub:
                methods[identity(r)][r["method"]] = r
            touched = {r["task"] for r in sub}
            keys = set(methods) | {k for k in ref if k[0] in touched}
            counter, shown = Counter(), set()
            for key in sorted(keys, key=str):
                arms = methods[key]
                if key in ref:
                    arms["full"] = ref[key]
                missing = [k for k in ("full", *CORE) if k not in arms]
                if missing:
                    label = "pending"
                elif arms["full"]["score"] < FULL:
                    label = "F"
                else:
                    bits = "".join(str(int(arms[m]["score"] >= FULL)) for m in CORE)
                    label = PATTERNS[bits]
                x = dict(
                    model=model,
                    split=split,
                    keep=keep,
                    task=key[0],
                    id=key[1],
                    pattern=label,
                    missing=" ".join(missing),
                    **{m: r["score"] for m, r in arms.items()},
                )
                matrix.append(x)
                counter[label] += 1
                if label not in shown and label != "pending":
                    shown.add(label)
                    f = arms["full"]
                    examples.append(
                        {
                            **x,
                            "answers": json.dumps(f.get("answers"), ensure_ascii=False),
                            **{m + "_pred": r.get("pred") for m, r in arms.items()},
                        }
                    )
            counts.append(
                dict(
                    model=model,
                    split=split,
                    keep=keep,
                    n=len(keys),
                    complete=len(keys) - counter["pending"],
                    **{p: counter[p] for p in [*PATTERNS.values(), "F", "pending"]},
                )
            )
    return matrix, counts, examples


def expected(density):
    return {(0, 0)} if density == 1 else {(0, 0), (0, 1), (1, 0), (1, 1)}


def block_map(rows):
    return {k[0]: {(r["swap"], r["query"]): r for r in sub} for k, sub in group(rows, "group").items()}


def coverage(rows):
    result = []
    for keys, rr in group(rows, *GROUP, "arm", "density", "wrong_source").items():
        row = dict(zip((*GROUP, "arm", "density", "wrong_source"), keys), n=len(rr))
        for col in ("key_cov", "val_cov", "record_cov"):
            row[col] = avg(number(r.get(col)) for r in rr)
        result.append(row)
    return result


def pair_summary(rows):
    stats, contrasts = [], []
    for (model, split), data in group(rows, "model", "split").items():
        ref = reference(data)
        cells = group(data, "method", "keep", "density", "arm")
        for (method, keep, density, arm), rr in cells.items():
            blocks = block_map(rr)
            complete = [b for b in blocks.values() if set(b) == expected(density)]
            keys = {
                "model": model,
                "split": split,
                "method": method,
                "keep": keep,
                "density": density,
                "arm": arm,
            }
            row = {
                **keys,
                "n": len(rr),
                "groups": len(blocks),
                "complete_groups": len(complete),
            }
            paired = [(r, ref[identity(r)]) for r in rr if identity(r) in ref]
            hit = [r for r, f in paired if f["score"] >= FULL]
            row.update(
                paired=len(paired),
                full_correct=len(hit),
                score_on_full_correct=avg(r["score"] for r in hit),
                other_on_full_correct=avg(r.get("wrong_source") == "other_target" for r in hit),
            )
            for err in ("other_target", "distractor", "novel"):
                row[err] = sum(r.get("wrong_source") == err for r in rr)
            for col in ("key_cov", "val_cov", "record_cov"):
                row[col] = avg(number(r.get(col)) for r in rr)
            row["score_observed"] = avg(r["score"] for r in rr)
            ci(
                row,
                "score",
                {"block": [avg(r["score"] for r in b.values()) for b in complete]},
            )
            four = sum(all(r["score"] >= FULL for r in b.values()) for b in complete)
            row["four_correct"] = four if density > 1 else None
            row["switch"] = (
                avg(b[0, q]["score"] >= FULL and b[1, q]["score"] >= FULL for b in complete for q in range(2))
                if density > 1
                else None
            )
            stats.append(row)
            refs = [("full", 1, density, "base")] if arm == "base" else [(method, keep, density, "base")]
            if arm == "record":
                refs.append((method, keep, density, "sham"))
            if density > 1 and arm == "base":
                refs.append((method, keep, 1, "base"))
            for other in refs:
                if other not in cells or other == (method, keep, density, arm):
                    continue
                comparison = "density1" if other[2] != density else ("full" if other[0] == "full" else other[-1])
                contrasts.append(compare_blocks(keys, blocks, block_map(cells[other]), comparison))
    return stats, contrasts


def compare_blocks(keys, left, right, comparison):
    slots = expected(1 if comparison == "density1" else keys["density"])
    pairs = [
        [(left[g][k], right[g][k]) for k in sorted(slots)]
        for g in sorted(left.keys() & right.keys())
        if slots <= left[g].keys() & right[g].keys()
    ]
    delta = [avg(a["score"] - b["score"] for a, b in block) for block in pairs]
    joined = [p for block in pairs for p in block]
    x = dict(
        **keys,
        comparison=comparison,
        paired=len(joined),
        groups=len(pairs),
        gains=sum(a["score"] >= FULL > b["score"] for a, b in joined),
        losses=sum(b["score"] >= FULL > a["score"] for a, b in joined),
        unmatched_budget=sum(a.get("kv_bytes") != b.get("kv_bytes") for a, b in joined),
        unknown_budget=sum(None in (a.get("kv_bytes"), b.get("kv_bytes")) for a, b in joined),
    )
    ci(x, "diff", {"block": delta})
    return x


def timing(rows):
    cols = (*GROUP, "suite", "gpu", "arm")
    result = []
    for r in rows:
        r.setdefault("gpu", "unknown")
    for k, rr in group(rows, *cols).items():
        x = dict(zip(cols, k), n=len(rr))
        for col in (
            "n_ctx",
            "n_gen",
            "kv_bytes",
            "peak_mb",
            "prefill_ms",
            "compress_ms",
            "pack_batch_ms",
            "first_batch_ms",
            "batch",
            "ttft_ms",
            "tpot_ms",
        ):
            vals = [number(r.get(col)) for r in rr if col != "tpot_ms" or (r.get("n_gen") or 0) > 1]
            vals = [v for v in vals if v is not None]
            x[col + "_n"] = len(vals)
            x[col + "_mean"] = avg(vals)
            x[col + "_med"] = float(np.median(vals)) if vals else None
            x[col + "_p95"] = float(np.percentile(vals, 95)) if vals else None
            if col == "peak_mb":
                x[col + "_max"] = max(vals, default=None)
        result.append(x)
    return result


def losses_plot(plt, out, rr, model, split, index):
    """Matched per-task losses at the nominal 5% budget; no imputation."""
    task_names = dict(
        zip(
            (
                "niah_single_1",
                "niah_single_2",
                "niah_single_3",
                "niah_multikey_1",
                "niah_multikey_2",
                "niah_multikey_3",
                "niah_multivalue",
                "niah_multiquery",
                "vt",
                "cwe",
                "fwe",
                "qa_1",
                "qa_2",
            ),
            ("S1", "S2", "S3", "MK1", "MK2", "MK3", "MV", "MQ", "VT", "CWE", "FWE", "QA1", "QA2"),
        )
    )
    observed = {
        (r["method"], r["task"]): r for r in rr if r["task"] in task_names and r["keep"] == 0.05 and r["paired"]
    }
    if not observed:
        return
    methods = [m for m in METHOD if any(x == m for x, t in observed)]
    if not methods:
        return
    vals = np.full((len(methods), len(task_names)), np.nan)
    counts = []
    for i, m in enumerate(methods):
        for j, t in enumerate(task_names):
            if (m, t) in observed:
                item = observed[m, t]
                vals[i, j] = 100 * item["vs_full"]
                counts.append(item["paired"])
    fig, ax = plt.subplots(figsize=(12, 2.6 + 0.48 * len(methods)))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.25, top=0.74)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#f1f3f4")
    ax.imshow(vals, aspect="auto", cmap=cmap, vmin=-100, vmax=100)
    fig.text(0.04, 0.875, "保留 5% KV 时各任务相对完整缓存的分差", size=16, weight="bold")
    fig.text(0.04, 0.79, f"{model}   /   {split}     每格配对 {min(counts)}–{max(counts)} 题", size=11)
    fig.text(0.04, 0.065, "单位为分。红色表示下降，蓝色表示上升，空白格缺少配对数据。", size=10)
    ax.set_xticks(range(len(task_names)), task_names.values())
    ax.set_yticks(range(len(methods)), [METHOD[m] for m in methods])
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(vals):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.1f}" if abs(v) >= 0.05 else "0",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if abs(v) >= 55 else "#123042",
            )
    name = f"ruler_delta_{index}.png"
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return name


def plot(out, ruler, pair):
    if not ruler and not pair:
        return []
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".mpl"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.titlelocation": "left",
            "axes.titlecolor": "#19384e",
            "text.color": "#19384e",
        }
    )
    images = []
    for base, data in [("ruler", ruler), ("pair", pair)]:
        for i, ((model, split), rr) in enumerate(group(data, "model", "split").items(), 1):
            if base == "ruler":
                img = losses_plot(plt, out, rr, model, split, i)
                if img:
                    images.append(("ruler", img, model + " · " + split + " · 5% 分差"))
                rr = [r for r in rr if r["task"] == "ALL"]
                x_field, x_label = "keep", "KV 保留比例"
                title, desc = (
                    "RULER 分数与压缩预算",
                    "各已测子任务等权，区间为分层重采样的逐项 95% 区间。",
                )
            else:
                rr = [r for r in rr if r["arm"] == "base" and r["score"] is not None]
                x_field, x_label = "density", "有效记录数"
                title, desc = (
                    "相似记录增加时的检索准确率",
                    "仅统计完整区组，保留比例见图例。密度 1 时每组 1 问，其余每组 4 问。",
                )
            if not rr:
                continue
            x_all = sorted({r[x_field] for r in rr if base != "ruler" or r["method"] != "full"})
            if not x_all:
                x_all = [1.0]
            fig, ax = plt.subplots(figsize=(10, 5.6))
            fig.subplots_adjust(left=0.10, right=0.72, bottom=0.24, top=0.79)
            fig.text(0.06, 0.895, title, size=18, weight="bold")
            fig.text(0.06, 0.83, model + "   /   " + split, size=12)
            fig.text(0.06, 0.05, desc + " 各点样本数和缺项请核对明细表。", size=9.5)
            series = ["method"] if base == "ruler" else ["method", "keep"]
            for index, (k, sub) in enumerate(group(rr, *series).items()):
                m = k[0]
                label = METHOD.get(m, m)
                if base == "pair" and m != "full":
                    label += f"  {k[1]:.0%}"
                style = {"color": COLORS.get(m, "#465d70"), "label": label, "linewidth": 1.8}
                if m == "full" and base == "ruler":
                    ax.axhline(sub[0]["score"] * 100, linestyle="--", **style)
                    continue
                pts = sorted(sub, key=lambda r: r[x_field])
                xx = np.array([x_all.index(r[x_field]) for r in pts], dtype=float)
                xx += 0.027 * (index - 3)
                yy = [r["score"] * 100 for r in pts]
                ax.plot(xx, yy, marker="o", markersize=5, **style)
                for xi, p in zip(xx, pts):
                    if p["score_lo"] is not None:
                        ax.vlines(
                            xi,
                            p["score_lo"] * 100,
                            p["score_hi"] * 100,
                            color=style["color"],
                            alpha=0.45,
                            lw=1.5,
                        )
            labels = [f"{x:.0%}" if base == "ruler" else str(x) for x in x_all]
            ax.set_xticks(range(len(labels)), labels)
            ax.set_xlim(-0.35, len(labels) - 0.65)
            ax.set_ylim(-2, 104)
            ax.set_xlabel(x_label, labelpad=10)
            ax.set_ylabel("任务分数（0–100）" if base == "ruler" else "准确率（%）")
            ax.legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                frameon=False,
                fontsize=10,
            )
            ax.tick_params(length=0)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[:].set_visible(False)
            filename = f"{base}_{i}.png"
            fig.savefig(out / filename, dpi=155, bbox_inches="tight")
            plt.close(fig)
            images.append((base, filename, model + " · " + split))
    return images


def table(lines, header, entries):
    lines.append("|" + "|".join(header) + "|")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for entry in entries:
        lines.append("|" + "|".join(str(v).replace("|", r"\|").replace("\n", " ") for v in entry) + "|")
    lines.append("")


def pct(v):
    return f"{v:.1%}" if v is not None else "—"


def estimate(x, key):
    lo, hi = x[key + "_lo"], x[key + "_hi"]
    if x[key] is None:
        return "—"
    s = f"{x[key] * 100:.1f}"
    return s if lo is None else s + f" [{lo * 100:.1f}, {hi * 100:.1f}]"


def fmt(n):
    return "—" if n is None else f"{n:.2f}"


def ordered(rows):
    return sorted(rows, key=lambda x: (x["model"], x["split"], -x["keep"], x.get("method", "")))


def title(r):
    return r["model"].replace("Meta-Llama-3.1-8B-Instruct", "Llama-3.1-8B") + " · " + r["split"]


def method(r):
    return METHOD.get(r["method"], r["method"])


def markdown(audit, tables, images):
    lines = [
        "# KV 压缩实验进度与结果",
        "",
        (f"质量表暂只列开发集。确认集的 {audit['hidden_confirm_rows']:,} 条记录参与完整性检查，"
         "在候选冻结并完成验证后再展开。") if 'hidden_confirm_rows' in audit else "",
        (
            f"已从 {len(audit['files'])} 个分片汇总 {audit['records']:,} 条唯一记录。"
            f"异常或重复 {len(audit['issues'])} 行，冲突排除 {audit['conflicts']} 组。"
            "详见[读取核查](audit.json)。"
        ),
        "",
        (
            "以下只描述已有记录，缺失实验不记为失败。不同样本量、方法覆盖或硬件下的结果不直接排名。"
            "开发集用于筛查，测试集单独列出。可用[同题与字节核对表](support.csv)检查完整缓存是否缺项。"
        ),
        "",
    ]
    support_rows = tables["support"]
    missing = sum(r["missing_full"] for r in support_rows)
    mismatch = sum(r["different_inputs"] for r in support_rows)
    checks = sum(r["byte_checks"] for r in support_rows)
    byte_errors = sum(r["byte_errors"] for r in support_rows)
    if "verified_records" in audit:
        lines += [
            (
                f"从落盘掩码独立复核了 {audit['verified_records']:,} 个分支，"
                f"包括 {audit['verified_two_query_docs']} 篇双问题正文和 "
                f"{audit['verified_swaps']:,} 条[等预算换入记录](swaps.csv)。"
                f"掩码异常 {len(audit['mask_issues'])} 个分片。"
                "换入量按层、KV 头和位置的组合计数。整条与无关补回的跨度等长，实际换入量可能不同。"
            ),
            "",
        ]
    lines += [
        (
            f"缺少对应完整缓存的记录 {missing} 条，题目答案或长度不符 {mismatch} 条。"
            f"共核对 {checks} 条缓存字节记录，其中 {byte_errors} 条与按保留比例取整的预算不符。"
        ),
        "",
    ]
    rr = [r for r in tables["ruler_scores"] if r["task"] == "ALL"]
    if rr:
        lines += [
            "## 1　RULER 基线",
            "",
            (
                "按已测子任务等权平均，每题按 0–1 评分，表中放大至 0–100。"
                "与完整缓存的差值只用两者都完成的题，单位为分，负数表示下降。"
                f"方括号是逐项 95% 区间，每个子任务内按题配对有放回重采样 {REPS:,} 次。"
                "不足两项不报区间。若子任务或样本不齐，分数仅代表当前子集。"
            ),
            "",
            "[逐任务与总分](ruler_scores.csv) · [逐题比较](ruler_matrix.csv) · [同题方法差异](ruler_contrasts.csv)",
            "",
        ]
        lines.extend(f"![{t}]({name})\n" for tag, name, t in images if tag == "ruler")
        table(
            lines,
            [
                "模型与分组",
                "保留",
                "方法",
                "任务数",
                "题数",
                "均分",
                "配对题数",
                "相对 Full",
                "满分变未满分 / Full 满分",
            ],
            (
                (
                    title(r),
                    pct(r["keep"]),
                    method(r),
                    r["tasks"],
                    r["n"],
                    estimate(r, "score"),
                    r["paired"],
                    estimate(r, "vs_full"),
                    f"{r['full_correct_to_partial_or_fail']}/{r['full_correct']}",
                )
                for r in ordered(rr)
            ),
        )
        contrasts = [r for r in tables["ruler_contrasts"] if r["task"] == "ALL" and r["keep"] == 0.05]
        if contrasts:
            lines += [
                "### 保留 5% 时的方法差异",
                "",
                (
                    "按题取前一方法减后一方法的分差。升分、降分按逐题分数计，均分按所含任务等权计算。"
                    "未配齐的题不进入对应比较。字节不符或缺失时不作等预算推断。"
                ),
                "",
            ]
            table(
                lines,
                ["模型与分组", "方法", "对照", "任务数", "配对题数", "平均分差", "升分/降分", "字节不符/缺失"],
                (
                    (
                        title(r),
                        method(r),
                        METHOD[r["comparison"]],
                        r["tasks"],
                        r["paired"],
                        estimate(r, "diff"),
                        f"{r['gains']}/{r['losses']}",
                        f"{r['unmatched_budget']}/{r['unknown_budget']}",
                    )
                    for r in ordered(contrasts)
                ),
            )
        lines += [
            "## 2　哪些题会失分",
            "",
            (
                "分类按满分判定，多答案任务可能仍有部分得分。A 为三法都满分，B 为三法都未满分。"
                "C、D、E 分别表示仅 KVzip+、KVgrad、RestoreKV+ 满分，CD 等表示其中两法满分。"
                "F 为完整缓存未满分。任一核心方法或完整缓存缺失都归入未配齐。"
            ),
            "",
            (
                "[类别统计](ruler_classes.csv) · [各类示例和原始答案](ruler_examples.csv)。"
                "每个模型、分组及预算按题号字典序取各类第一条完整记录。"
            ),
            "",
        ]
        heads = ["A", "B", "C", "D", "E", "CD", "CE", "DE", "F"]
        table(
            lines,
            ["模型与分组", "保留", "配齐", *heads, "未配齐"],
            (
                (
                    title(r),
                    pct(r["keep"]),
                    r["complete"],
                    *[r[p] for p in heads],
                    r["pending"],
                )
                for r in ordered(tables["ruler_classes"])
            ),
        )
    pairs = tables["pair_summary"]
    if pairs:
        lines += [
            "## 3　目标信息、交换与密度",
            "",
            (
                "两个目标交换数值前后分别询问两者。密度为 1 时只有一个目标、一个问题。"
                "以独立区组为重采样单位。主分数仅汇总已配齐的区组，另列所有已观察记录及 Full 满分条件下的结果。"
                "错取另一目标仅说明输出和该目标相同，不能独立证明内部关联丢失。"
            ),
            "",
            (
                "[各干预与密度](pair_summary.csv) · [按错误来源的覆盖率](pair_coverage.csv) · "
                "[配对差异](pair_contrasts.csv)"
            ),
            "",
        ]
        lines.extend(f"![{t}]({name})\n" for tag, name, t in images if tag == "pair")
        table(
            lines,
            [
                "模型与分组",
                "保留",
                "方法",
                "密度",
                "配齐组/已见组",
                "准确率（%）",
                "四问全对组数",
                "错取另一目标/已答",
                "Full 对时准确率",
            ],
            (
                (
                    title(r),
                    pct(r["keep"]),
                    method(r),
                    r["density"],
                    f"{r['complete_groups']}/{r['groups']}",
                    estimate(r, "score"),
                    r["four_correct"] if r["density"] > 1 else "—",
                    f"{r['other_target']}/{r['n']}" if r["density"] > 1 else "—",
                    pct(r["score_on_full_correct"]),
                )
                for r in ordered(pairs)
                if r["arm"] == "base"
            ),
        )
        effects = [r for r in tables["pair_contrasts"] if r["comparison"] == "sham"]
        if effects:
            lines += [
                "### 目标补回与无关补回",
                "",
                (
                    "下表比较补回完整目标记录与补回等长无关文本的准确率差，单位为百分点。只比较同组、同问题、同压缩方法与同保留比例的完整配对。"
                    "补回使用目标位置，仅用于诊断。缓存字节不一致或缺失的对比不作为等预算证据。"
                    "实体和数值单独补回的跨度更短，仅描述相对原选择的变化，见配对差异表。"
                    "不同密度与密度 1 比较时只配对未交换的第一问。"
                ),
                "",
            ]
            table(
                lines,
                [
                    "模型与分组",
                    "保留",
                    "方法",
                    "密度",
                    "干预",
                    "组数",
                    "配对差",
                    "改对/改错",
                    "字节不符/缺失",
                ],
                (
                    (
                        title(r),
                        pct(r["keep"]),
                        method(r),
                        r["density"],
                        ARMS.get(r["arm"], r["arm"]),
                        r["groups"],
                        estimate(r, "diff"),
                        f"{r['gains']}/{r['losses']}",
                        f"{r['unmatched_budget']}/{r['unknown_budget']}",
                    )
                    for r in ordered(effects)
                ),
            )
    if tables["timing"]:
        lines += [
            "## 4　计时和显存",
            "",
            (
                "这些分片使用共享前缀并批量生成。峰值显存、打包开销、TTFT 和 TPOT 均受同批其他分支影响，"
                "不能用作单方法加速或端到端吞吐的证据。时间列按记录取中位数。"
                "TPOT 仅取至少两个生成 token 的记录。KV 占用是记录缓存字节的均值，峰值取记录最大值，"
                "包含模型和运行时开销。[完整统计含 P95](timing.csv)。"
            ),
            "",
        ]
        table(
            lines,
            [
                "模型与分组",
                "GPU",
                "实验",
                "保留",
                "方法",
                "条数",
                "KV MiB",
                "批峰值 MiB",
                "预填 ms",
                "压缩 ms",
                "TTFT ms",
                "TPOT ms",
            ],
            (
                (
                    title(r),
                    r["gpu"],
                    r["suite"],
                    pct(r["keep"]),
                    method(r),
                    r["n"],
                    fmt(r["kv_bytes_mean"] / 2**20 if r["kv_bytes_mean"] is not None else None),
                    fmt(r["peak_mb_max"]),
                    *[fmt(r[k + "_ms_med"]) for k in ("prefill", "compress", "ttft", "tpot")],
                )
                for r in ordered(tables["timing"])
                if r["arm"] == "base"
            ),
        )
    return "\n".join(lines).strip() + "\n"


def build(raw, out, plots=True):
    rows, audit = read_logs(raw)
    integrity=support(rows)
    if raw.resolve() == ROOT / "results/raw" and out.resolve() == ROOT / "results":
        from audit_masks import run
        audit.update(run(raw, out, audit["files"]))
        audit["issues"].extend(audit["mask_issues"])
        if not (out/"confirmation"/"VISIBLE").is_file():
            audit["hidden_confirm_rows"]=sum(r["split"]!="dev" for r in rows)
            rows=[r for r in rows if r["split"]=="dev"]
    ruler = [r for r in rows if r["suite"] == "ruler" and r["arm"] == "base"]
    pair = [r for r in rows if r["suite"] == "pair"]
    matrix, counts, examples = classify(ruler)
    stats, contrasts = pair_summary(pair)
    tables = {
        "support": support(rows),
        "ruler_scores": ruler_scores(ruler),
        "ruler_contrasts": ruler_contrasts(ruler),
        "ruler_matrix": matrix,
        "ruler_classes": counts,
        "ruler_examples": examples,
        "pair_summary": stats,
        "pair_contrasts": contrasts,
        "pair_coverage": coverage(pair),
        "timing": timing(rows),
    }
    for cell in integrity:
        if cell["different_inputs"] or cell["byte_errors"]:
            audit["issues"].append([cell["method"], "mismatched inputs or bytes"])
    out.mkdir(parents=True, exist_ok=True)
    for name, table_rows in tables.items():
        cols = dict.fromkeys(key for r in table_rows for key in r)
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(cols), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table_rows)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    images = plot(out, tables["ruler_scores"], stats) if plots else []
    (out / "report.md").write_text(markdown(audit, tables, images))
    return audit, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "results/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    audit, _ = build(args.raw, args.out, not args.no_plots)
    print(f"{audit['records']} records, {len(audit['issues'])} issues. {args.out}/report.md")
