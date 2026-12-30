"""Matched public predictions. Only document-independent choices are calibrated on dev."""
import csv
import json

import numpy as np

import public_fetch as fetch
import public_matrix as matrix
from leaderboard import signatures
from ruler_data import ROOT, TASKS, raw_rows

OUT = ROOT / "results/replay_choice"
KEEP = {"0.88": .125, "0.75": .25}
MODELS = {"Qwen": fetch.QWEN, "Llama": fetch.LLAMA}
REPLAY = ("kvzip_plus", "kvzip")
SEED = 122929


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def write_table(path, entries):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


def compare(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a) or not (
            ((0 <= a) & (a <= 1) & (0 <= b) & (b <= 1)).all()):
        raise ValueError("invalid paired scores")
    d = b-a
    positive = sorted(d[d>0], reverse=True)
    need = max(0., float(d.sum()))
    return dict(n=len(d), cheap=float(100*a.mean()), replay=float(100*b.mean()),
                delta=float(d.mean()*100), win=int(sum(d>0)), tie=int(sum(d==0)),
                loss=int(sum(d<0)), oracle=float(100*np.maximum(a,b).mean()),
                min_count=int(sum(np.cumsum([0.]+positive)<need-1e-9)))


def allowed(frame, split):
    ids = {int(x["id"].split("-")[-1]) for x in frame if x["split"] == split}
    if len(ids) != 50 or any({x["task"] for x in frame if x["split"] == split and
            int(x["id"].split("-")[-1]) == i} != set(TASKS) for i in ids):
        raise ValueError("incomplete reserved panel")
    return ids


def read_arms(model, folder, source, manifest, online):
    base = MODELS[model]
    cheap = (["fastkvzip"] if model=="Qwen" else [])+["expected_attention","keydiff"]
    arms = {}
    for method in ["no_press", *cheap, *REPLAY]:
        alias = fetch.META if model=="Llama" and method=="kvzip_plus" else base
        spec = (alias, method, "0.00" if method=="no_press" else folder)
        name = fetch.project(spec)
        if name not in manifest:
            if not online and not all((fetch.MATRIX/name/f).is_file() for f in (*fetch.RESOURCES,"index.json")):
                raise FileNotFoundError(f"{name} missing, use --fetch")
            manifest[name] = fetch.download(spec)
        meta, arms[method] = matrix.validate(spec, source, manifest)
        manifest[name]["verification"] = meta
    return arms, cheap


def per_slot(a, b, ntask, draws):
    d = (b-a).reshape(ntask, -1).mean(axis=0)
    mean_delta = d[draws].mean(axis=-1)*100
    return [float(x) for x in np.quantile(mean_delta, [.025,.975])]


def workload(a, b, priority, budget):
    """Exact count, random tie breaking integrated analytically. Oracle may leave slots unused."""
    n = len(a)
    if not 0 <= budget <= 1 or not n or len(b) != n:
        raise ValueError("invalid budget or count")
    k = int(n*budget)
    gain = b-a
    def pick(rank):
        if k == 0:
            return float(a.mean()*100)
        cutoff = np.sort(rank)[-k]
        above, equal = rank>cutoff, rank==cutoff
        return float(100*(a.sum()+gain[above].sum()+(k-above.sum())*gain[equal].mean())/n)
    return dict(fraction=budget, random=float(100*(a.mean()+k/n*gain.mean())),
                **{key:pick(np.array(val)) for key,val in priority.items()},
                oracle=float(100*(a.sum()+np.maximum(np.sort(gain)[::-1][:k],0).sum())/n))


def main(online=False):
    OUT.mkdir(exist_ok=True, parents=True)
    frame = [json.loads(s) for s in (ROOT/"data/ruler.jsonl").read_text().splitlines()]
    dev, reserved = allowed(frame, "dev"), allowed(frame, "test")
    if dev & reserved:
        raise ValueError("overlap")
    evaluate = sorted(set(range(500))-dev-reserved)
    ids = lambda items: [f"{t}-{i:03d}" for t in TASKS for i in sorted(items)]
    dkeys, keys = ids(dev), ids(evaluate)
    groups = raw_rows()
    texts = [groups[t][i]["context"] for t in TASKS for i in evaluate]
    lengths = np.array(list(map(len, texts)))
    draws = np.random.default_rng(SEED).integers(0,len(evaluate),size=(5000,len(evaluate)))
    source = signatures()
    manifest = json.loads((fetch.MATRIX/"manifest.json").read_text())
    matrix.DISCARD.update({k:1-v for k,v in KEEP.items()})
    reports, details, scores = [], [], []
    for model in MODELS:
        for folder, retention in KEEP.items():
            arms, cheap = read_arms(model,folder,source,manifest,online)
            get = lambda m, ids: np.array([arms[m][k] for k in ids])
            dev_mean = {m:float(100*get(m,dkeys).mean()) for m in arms}
            m1, m2 = [max(options, key=dev_mean.get) for options in (cheap, REPLAY)]
            a,b = (get(m,keys) for m in (m1,m2))
            c,d = (get(m,dkeys) for m in (m1,m2))
            task_gains = (d-c).reshape(len(TASKS),-1).mean(axis=1)
            priority = dict(by_task=np.repeat(task_gains,len(evaluate)), longest=lengths, shortest=-lengths)
            info = dict(model=model, keep=retention, first=m1, second=m2)
            diffs = compare(a,b)
            task_out = []
            for i,t in enumerate(TASKS):
                sl = slice(len(evaluate)*i,len(evaluate)*(i+1))
                stats = dict(**info,task=t, **compare(a[sl],b[sl]))
                details.append(stats)
                task_out.append(stats)
            for k, length in zip(keys, lengths, strict=True):
                scores.append(dict(model=model,keep=retention,id=k,characters=length,
                                   **{m:arms[m][k] if m in arms else "" for m in
                                      ("no_press","fastkvzip","expected_attention","keydiff",*REPLAY)}))
            result = dict(**info, **diffs, dev=dev_mean,
                          scores={m:float(100*get(m,keys).mean()) for m in arms},
                          ci=per_slot(a,b,len(TASKS),draws),
                          task_rule=float(100*np.where(priority["by_task"]>0,b,a).mean()),
                          task_ceiling=float(np.mean([max(r["cheap"],r["replay"]) for r in task_out])),
                          mixed_tasks=sum(r["win"]>0 and r["loss"]>0 for r in task_out),
                          budgets=[workload(a,b,priority,v) for v in (.1,.25,.5)])
            reports.append(result)
            print(info, diffs, flush=True)
    save(OUT/"public.json",dict(n_contexts=len(texts), distinct=len(set(texts)), reports=reports))
    save(OUT/"sources.json",{k:v for k,v in manifest.items() if "verification" in v})
    write_table(OUT/"by_task.csv",details)
    write_table(OUT/"scores.csv",scores)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    main(parser.parse_args().fetch)
