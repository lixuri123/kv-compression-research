"""Independent A/B check before reusing the same prefill for two RULER suites."""
import json
from pathlib import Path
import fcntl
import time

import numpy as np
from devpanel import sample, original, MODEL
from gpu_watch import yield_if_shared


def write_raw(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(line, ensure_ascii=False, allow_nan=False)+"\n" for line in records))
    tmp.replace(path)


def commit(out, tag, rows):
    write_raw(out / "raw" / (tag+".jsonl"), rows)
    problem = out / "error" / (tag+".txt")
    if problem.exists():
        problem.replace(problem.with_suffix(".resolved"))


def compare(baseline, runs, root):
    """Require exactly matching positions, QA token ids and greedy output."""
    check = {k:True for k in ("masks", "fields", "continued", "qa", "n", "pred", "slots", "score")}
    if len(baseline)!=len(runs) or not baseline:
        raise ValueError("Different number of merged outputs")
    for old, new in zip(baseline, runs, strict=True):
        for k in ("id","model","method","keep","arm","mask_index"):
            if old[k]!=new[k]:
                raise ValueError(f"Unexpected {k}")
        check["pred"] &= old["pred"]==new["pred"] and old["n_gen"]==new["n_gen"]
        check["slots"] &= old["kv_bytes"]==new["kv_bytes"]
        check["score"] &= old["score"]==new["score"]
    with np.load(root / baseline[0]["mask_file"],allow_pickle=False) as f1, \
         np.load(root / runs[0]["mask_file"],allow_pickle=False) as f2:
        for k in ("masks", "fields", "continued", "qa", "n"):
            check[k] = np.array_equal(f1[k], f2[k])
    return check


def check_once(engine, out):
    from experiment import ROOT, CORE, EXTRA, BUDGETS
    directory = out/"checks"/"joint"/engine.name
    directory.mkdir(exist_ok=True, parents=True)
    result = directory/"validation.json"
    if result.exists():
        return json.loads(result.read_text())["pass"]
    with (directory/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if result.exists():
            return json.loads(result.read_text())["pass"]
        row = next(r for r in sample().values() if r["task"]=="niah_single_1")
        budgets = BUDGETS if engine.name==MODEL else [.05]
        refs = []
        for kind, methods in [("kvzip",CORE),("attic",EXTRA)]:
            source = original(kind, row, engine.name)
            if source.exists() and engine.name==MODEL:
                refs.append(list(map(json.loads, source.read_text().splitlines())))
            else:
                cache = directory/(kind+".jsonl")
                if not cache.exists():
                    yield_if_shared()
                    write_raw(cache, engine.run([row],methods,budgets,cache.with_suffix(".npz")))
                refs.append(list(map(json.loads, cache.read_text().splitlines())))
        yield_if_shared()
        records = engine.run([row], CORE+EXTRA, budgets, directory/"core_joint.npz",
                             extra_path=directory/"attic_joint.npz")
        write_raw(directory/"joint.jsonl",records)
        checks = [compare(old,[r for r in records if r["method"] in methods], ROOT)
                  for old, methods in zip(refs, (CORE,EXTRA),strict=True)]
        data = {"model":engine.name, "dev_id":row["id"], "cases":len(records),
                "time":time.ctime(), "checks":checks, "pass":all(all(x.values()) for x in checks)}
        tmp = result.with_suffix(".new")
        tmp.write_text(json.dumps(data,indent=2)+"\n")
        tmp.replace(result)
        print("joint check", data, flush=True)
        return data["pass"]

