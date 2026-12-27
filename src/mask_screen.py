"""Offline structural screen using only the completed development shards.

Candidate code sees a score map, never the annotated spans. Only the audit uses
the known target. The score proxy is ordinal, and is explicitly marked as such.
"""
import collections, csv, json
from pathlib import Path
import numpy as np
import torch
from candidates import masks

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
NAMES=('reference','smooth','left','bridge','bridge_wide','bridge_weak','bridge_vote','consensus','spread','group')


def mask_entry(dst,a,row,n):
    return torch.from_numpy(np.unpackbits(a["masks"][row["mask_index"]],axis=-1,bitorder="little",count=n)).bool()


def annotate(table):
    groups=collections.defaultdict(list)
    for r in csv.DictReader(open(table)):
        if r["method"] in ("restore","kvgrad","restore_attic") and r["split"]=="dev" and r["keep"]=="0.05" and r["full_hit"]=="1":
            groups[r["mask_file"],r["method"]].append(r)
    return groups


def rows():
    groups=annotate(OUT/"needle_coverage.csv")
    for (mask_file,method),items in sorted(groups.items()):
        stem=Path(mask_file).stem
        source=OUT/"raw"/(stem+".jsonl")
        branch={r["keep"]:r for r in map(json.loads,source.open()) if r["method"]==method}
        n=branch[.05]["n_ctx"]
        with np.load(ROOT/mask_file,allow_pickle=False) as a:
            ref=mask_entry(None,a,branch[.05],n)
            ranked=OUT/"ranks"/Path(mask_file).name
            if ranked.exists():
                with np.load(ranked,allow_pickle=False) as archive:
                    key={"restore_attic":"attic","restore":"kvzip","kvgrad":"kvgrad"}[method]
                    s=torch.from_numpy(archive[key]).view(torch.bfloat16).float()
                source_type="real"
            else:
                # Strictly nest the proxies around the real 5% selection.
                # The 5% mask stays intact even for ties and non-nested Attic probes.
                sparse=mask_entry(None,a,branch[.03],n)
                broad=mask_entry(None,a,branch[.10],n)
                widest=mask_entry(None,a,branch[.20],n)
                s=torch.where(ref,1.0+1.4*sparse.float(),
                             .12+.3*broad.float()+.16*widest.float())
                s+=torch.rand(s.size(),generator=torch.Generator().manual_seed(733))*.04
                source_type="ordinal"
        slots=int(ref.sum())
        for name,cand in masks(s,slots,NAMES):
            if name=="reference":
                cand=ref
            assert cand.sum()==slots
            delta=float((~ref&cand).sum())/slots
            for x in items:
                k=cand[...,int(x["key_start"]):int(x["key_end"])]
                v=cand[...,int(x["value_start"]):int(x["value_end"])]
                kh,vh=k.all(-1),v.all(-1)
                yield dict(model=x["model"],id=x["id"],method=method,hit=int(x["hit"]),
                           value=x["value"],name=name,source=source_type,slots=slots,
                           replaced=delta,key_heads=int(kh.sum()),value_heads=int(vh.sum()),
                           joint=int((kh&vh).sum()),weakest_value=int(v.sum((0,1)).min()),
                           key_coverage=k.float().mean().item(),value_coverage=v.float().mean().item())


def write(path, lines):
    lines=list(lines)
    if not lines:return
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    tmp.replace(path)


def main():
    torch.set_num_threads(3)
    dst=OUT/"screen"
    dst.mkdir(exist_ok=True)
    obs=list(rows())
    write(dst/"coverage.csv",obs)
    groups=collections.defaultdict(list)
    keys=["model","method","source","hit","name"]
    for row in obs:
        groups[tuple(row[k] for k in keys)].append(row)
    stats=[]
    for k,rr in sorted(groups.items()):
        stats.append(dict(**dict(zip(keys,k)),targets=len(rr),docs=len({r["id"] for r in rr}),
                         **{m:np.mean([x[m] for x in rr]) for m in
                            ("replaced","joint","value_heads","weakest_value","key_coverage","value_coverage")}))
    write(dst/"summary.csv",stats)
    print(len(obs),"target x method evaluations (offline only)")
    for x in stats:
        if x["method"]=="restore" and x["source"]=="ordinal":
            print(x["hit"],x["name"],x["targets"],*(round(x[k],3) for k in ("replaced","joint","value_heads","weakest_value")))


if __name__=="__main__":main()

