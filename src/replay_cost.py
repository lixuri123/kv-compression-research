"""Counterfactuals based on recorded local costs only, without model or GPU access."""
from collections import OrderedDict
from fractions import Fraction
import json
import math
from pathlib import Path
import random
from statistics import mean

from usage_report import data, disk_costs, MODELS
from replay_value import calculate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/replay_choice"


def optimal(gains, costs, budget):
    """Lowest cost for each achievable positive score. Exact 0/1 choice per document."""
    if len(gains) != len(costs) or not math.isfinite(budget) or budget < 0:
        raise ValueError("invalid inputs")
    routes = {Fraction(): (0., ())}
    for i, (gain,cost) in enumerate(zip(gains,costs,strict=True)):
        if not math.isfinite(cost) or cost < 0 or not math.isfinite(gain):
            raise ValueError("invalid cost or gain")
        if gain <= 0:
            continue
        exact = Fraction(float(gain)).limit_denominator(10000)
        if abs(gain-float(exact))>1e-9:
            raise ValueError("non-discrete gain")
        for value, (spent, used) in list(routes.items()):
            updated = value+exact
            if spent+cost <= budget+1e-8 and spent+cost < routes.get(updated, (math.inf,()))[0]:
                routes[updated] = (spent+cost, used+(i,))
    target = max(routes)
    total, selected = routes[target]
    return dict(gain=float(target), extra=total, selected=list(selected))


def gpu_routes():
    paths = sorted((ROOT/"results/raw").glob("Qwen3-8B_core-dev_*.jsonl"))
    frame = {}
    for p in paths:
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        if any(r["split"]!="dev" or r["model"]!="Qwen3-8B" or r["timing"]!="shared" for r in rows):
            raise ValueError("GPU panel mismatch")
        src = {(r["method"], r["keep"]):r for r in rows}
        if len(src)!=len(rows) or len({(r["id"],r["n_ctx"],r["gpu"]) for r in rows})!=1:
            raise ValueError("duplicate or mismatched records")
        if rows[0]["id"] in frame:
            raise ValueError("duplicate document")
        frame[rows[0]["id"]] = src
    if len(frame)!=25:
        raise ValueError("expected frozen 25 document GPU panel")
    out = []
    for keep in (.03,.05,.1,.2):
        pairs = [(r["snap",keep],r["kvzip",keep]) for r in frame.values()]
        if not all(a["kv_bytes"]==b["kv_bytes"]==round(a["n_ctx"]*keep)*36*8*512
                   and a["restore_n"]==b["restore_n"]==0 for a,b in pairs):
            raise ValueError("byte or restoration mismatch")
        cost = [b["compress_ms"]-a["compress_ms"] for a,b in pairs]
        diff = [b["score"]-a["score"] for a,b in pairs]
        cheap = sum(a["compress_ms"] for a,b in pairs)
        replay = cheap+sum(cost)
        score = 100*mean(a["score"] for a,b in pairs)
        def route(fraction):
            r = optimal(diff,cost,fraction*sum(cost))
            return dict(share=fraction, selected=[pairs[i][0]["id"] for i in r["selected"]],
                        total_ms=cheap+r["extra"], score=score+100*r["gain"]/len(pairs),
                        saved_pct=100*(1-(cheap+r["extra"])/replay))
        out.append(dict(keep=keep,n=len(pairs),snap_ms=cheap, replay_ms=replay,
                        snap_score=score,replay_score=100*mean(b["score"] for a,b in pairs),
                        win=sum(x>0 for x in diff),loss=sum(x<0 for x in diff),
                        routes=[route(u) for u in (.1,.25,.5,1.)]))
    return out


def lru(trace, slots):
    """Count compulsory and subsequent misses for equal-size documents."""
    if slots<1:
        raise ValueError("a single request cannot fit")
    live = OrderedDict()
    seen = set()
    misses = 0
    for doc in trace:
        if doc in live:
            live.move_to_end(doc)
        else:
            if doc in seen:
                misses += 1
            seen.add(doc)
            live[doc] = True
            if len(live)>slots:
                live.popitem(last=False)
    return len(seen), misses


def simulate(model, count, capacity, pattern):
    build, serve, rows = data(model)
    price = disk_costs(model,build)
    order = [i for i in range(count) for _ in range(6)]
    if pattern=="round_robin":
        order = list(range(count))*6
    elif pattern not in ("random","grouped"):
        raise ValueError("unknown order")
    traces = []
    for seed in range(200 if pattern=="random" else 1):
        ids = order.copy()
        if pattern=="random":
            random.Random(122929+seed).shuffle(ids)
        traces.append(ids)
    out = dict(documents=count, budget_mib=capacity//2**20, order=pattern)
    t = build["seconds"]
    for method in ("full","32","64"):
        # Single worker. Historical data is resident across questions, one scratch area shared.
        sizes = serve["resident"][method]
        slots = (capacity - (sum(sizes.values())-sizes["history"]))//sizes["history"]
        events = [lru(trace,slots) for trace in traces]
        if not all(n==count for n,_ in events):
            raise ValueError("bad workload")
        repeat = mean(x for _,x in events)/count
        setup = t["prefill"]+(0 if method=="full" else t["replay"]+t["restore"]+t["encode_"+method])
        query = sum(rows[method,j,k]["wall"] for j in range(6) for k in range(serve["reps"]))/serve["reps"]
        out[method]=dict(slots=slots, extra_misses=repeat, rebuild_s=(1+repeat)*setup+query,
                         reload_s=setup+query+repeat*price[method])
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    result=dict(gpu=gpu_routes(),pressure={})
    for name,short in MODELS.items():
        result["pressure"][short] = dict(
            summary=calculate(name),
            scenarios=[simulate(name, n, 4*2**30, scheme) for n in (8,32,128,1024)
                       for scheme in ("grouped","random","round_robin")])
    (OUT/"cost.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for r in result["gpu"]:
        print(r["keep"],r["snap_score"],r["replay_score"],r["routes"][-1])
    for name,block in result["pressure"].items():
        print(name,[v for v in block["scenarios"] if v["documents"]==32 and v["order"]=="random"])


if __name__ == "__main__":
    main()
