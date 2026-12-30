"""Count reconstruction tokens with the local Qwen chat template. Never load the LLM."""
import csv
import math

import numpy as np
from transformers import AutoTokenizer
from packed import QWEN, local_model, pack_context, pack_ids, template
from replay_public import OUT, raw_rows, save, write_table


def min_cost_curve(delta, costs):
    # RULER references contribute indivisible multiples of 1/60 in this panel.
    gains = np.asarray(delta)*60
    costs = np.asarray(costs,dtype=np.int64)
    if (len(gains)!=len(costs) or not np.allclose(gains,np.rint(gains),atol=1e-8,rtol=0)
            or (costs<=0).any()):
        raise ValueError("unexpected score lattice or cost")
    ticks = np.rint(gains).astype(int)
    max_gain = int(ticks[ticks>0].sum())
    unreachable = int(costs.sum())+1
    best = np.full(max_gain+1,unreachable,dtype=np.int64)
    best[0] = 0
    for g,c in zip(ticks,costs,strict=True):
        if g>0:
            best[g:] = np.minimum(best[g:],best[:-g]+c)
    return best, max(int(ticks.sum()),0)


def main():
    with (OUT/"scores.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"]=="Qwen"]
    groups = raw_rows()
    tok = AutoTokenizer.from_pretrained(local_model(QWEN),local_files_only=True)
    prefix,suffix = template(tok)
    first = len(pack_ids("\n\nRepeat the previous context exactly.",tok))+len(suffix)
    later = len(pack_ids("\n\nRepeat the part of the previous context exactly, starting with",tok))+8+len(suffix)
    lengths = {}
    for sid in sorted({r["id"] for r in rows}):
        task,i = sid.split("-")
        body = pack_context(groups[task][int(i)]["context"],tok,prefix)
        n = len(body)
        lengths[sid] = n+first+(math.ceil(n/2048)-1)*later
    if len(lengths)!=5200:
        raise ValueError("incomplete panel")
    write_table(OUT/"replay_tokens.csv",[dict(id=k,replay_tokens=v) for k,v in lengths.items()])
    result = []
    for keep in ("0.125","0.25"):
        frame = [r for r in rows if r["keep"]==keep]
        costs = np.array([lengths[r["id"]] for r in frame])
        fast = np.array([float(r["fastkvzip"]) for r in frame])
        replay = np.array([float(r["kvzip_plus"]) for r in frame])
        assert len(costs)==len(set(r["id"] for r in frame))==5200
        gain = replay-fast
        best,target = min_cost_curve(gain,costs)
        total = int(costs.sum())
        result.append(dict(keep=keep,total=total,save_match_average=1-int(best[target:].min())/total,
                           save_protect_all=1-int(costs[gain>0].sum())/total,
                           budgets={p:100*float(fast.mean()+np.where(best<=p*total)[0].max()/60/len(frame))
                                    for p in (.05,.10,.15,.25)}))
    print(result,flush=True)
    save(OUT/"tokens.json",result)


if __name__=="__main__":
    main()
