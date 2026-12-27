"""Verify actual packed KV selections, independent of the GPU-side counters."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCH = {"Qwen3-8B": (36, 8), "Meta-Llama-3.1-8B-Instruct": (32, 8)}
VERSION = 1
CORE = ("random", "stream", "snap", "kvzip", "kvgrad", "restore")
EXTRA = ("attic", "restore_attic")
FORCED = ("kvzip", "kvgrad", "restore")
ARMS = ("key", "value", "record", "sham")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def variants(stage):
    budgets = (.05, .03, .1, .2) if stage.endswith("-dev") else (.05,)
    methods = EXTRA if stage.startswith("attic") else CORE
    branches = {(m, r, "base") for m in methods for r in budgets}
    if methods == CORE:
        branches.add(("full", 1., "base"))
    if stage == "pair":
        branches.update((m, .05, a) for m in FORCED for a in ARMS)
    return branches


def verify(raw, path):
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    model, stage, first = raw.stem.split("_", 2)
    l, h = ARCH[model]
    expected = variants(stage)
    ids = {r["id"] for r in rows}
    nq = 2 if stage == "pair" and rows[0]["density"] > 1 else 1
    require(len(ids) == nq and len(rows) == nq * len(expected) and first in ids, "wrong group size")
    require(len({r["query"] for r in rows}) == nq if stage == "pair" else True, "query pair")
    with np.load(path, allow_pickle=False) as archive:
        masks = archive["masks"]
        pos, fields, n = archive["continued"], archive["fields"], int(archive["n"])
    require((len(rows), l, h, (n + 8 + 7) // 8) == masks.shape, "packed shape")
    require(len(pos) == len(fields) == len(rows), "metadata length")
    all_base, seen, controls = {}, set(), []
    # Unpack one branch at a time. The decoder stores K and V in BF16, each 128 wide.
    for i, r in enumerate(rows):
        m, b, arm = r["method"], r["keep"], r["arm"]
        tag = f"{r['id']}:{m}:{b}:{arm}"
        require(r["model"] == model and r["mask_index"] == i and tag == fields[i], tag + " metadata")
        require(Path(r["mask_file"]).name == path.name and n == r["n_ctx"], tag + " path")
        require(tag not in seen and (m, b, arm) in expected, tag + " variant")
        seen.add(tag)
        extra = 8 if m in ("restore", "restore_attic") else 0
        require(pos[i] == n + extra and r["restore_n"] == extra, tag + " positions")
        mask = np.unpackbits(masks[i], axis=-1, bitorder="little")
        require(not mask[:, :, n+extra:].any(), tag + " trailing bits")
        if extra:
            require(mask[:, :, n:n+extra].all(), tag + " missing restoration")
        slots = np.count_nonzero(mask)
        require(slots == l*h*round(n*b) and r["kv_bytes"] == slots*512, tag + " budget")
        require(abs(r["actual_keep"] - slots/(l*h*n)) < 1e-10, tag + " retention")
        if arm == "base":
            base = all_base.setdefault((m, b), masks[i])
            require(np.array_equal(base, masks[i]), tag + " question affected selection")
        else:
            left, right = r["spans"][arm]
            require(4 <= left < right <= n and mask[:, :, left:right].all(), tag + " forced span")
            original = np.unpackbits(all_base[m, b], axis=-1, bitorder="little")
            added = (mask > original)
            removed = (mask < original)
            count = np.count_nonzero(added)
            require(count == np.count_nonzero(removed) == np.count_nonzero(added[:, :, left:right]),
                    tag + " replacement outside span")
            controls.append({k: r[k] for k in ("model", "split", "id", "group", "density", "query",
                             "swap", "method", "arm", "score")} |
                            {"span": right-left, "replaced_slots": count, "total_slots": slots,
                             "replaced_fraction": count/slots})
    return {"records": len(rows), "controls": controls, "two_queries": int(nq == 2)}


def run(raw, out, names):
    cache = out / "checks" / "packed"
    cache.mkdir(parents=True, exist_ok=True)
    controls, errors, total, pairs = [], [], 0, 0
    for name in names:
        file = raw / name
        path = out / "masks" / (file.stem + ".npz")
        key = cache / (file.stem + ".json")
        try:
            fingerprint = [VERSION, file.stat().st_mtime_ns, path.stat().st_mtime_ns, path.stat().st_size]
            entry = json.loads(key.read_text()) if key.exists() else {}
            if entry.get("fingerprint") != fingerprint:
                entry = verify(file, path)
                entry["fingerprint"] = fingerprint
                tmp = key.with_suffix(".partial")
                tmp.write_text(json.dumps(entry))
                tmp.replace(key)
            controls.extend(entry["controls"])
            total += entry["records"]
            pairs += entry["two_queries"]
        except Exception as exc:
            errors.append([file.name, f"{type(exc).__name__} {exc}"])
    with (out / "swaps.csv").open("w", newline="") as fh:
        if controls:
            writer = csv.DictWriter(fh, fieldnames=list(controls[0]))
            writer.writeheader()
            writer.writerows(controls)
    return dict(verified_records=total, verified_two_query_docs=pairs,
                verified_swaps=len(controls), mask_issues=errors)


if __name__ == "__main__":
    out = ROOT / "results"
    raw = out / "raw"
    print(json.dumps(run(raw, out, sorted(x.name for x in raw.glob("*.jsonl"))), indent=2))

