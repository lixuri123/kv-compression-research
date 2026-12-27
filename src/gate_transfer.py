"""Retrospective budget sensitivity. Only the first two development blocks are eligible."""
from collections import defaultdict
from statistics import mean
import json
import numpy as np

from devpanel import ROOT, original, sample
from overlap import decide
from pilot_report import put, csv_text, read

BUDGETS=(.03,.05,.1,.2)
PREFIX=3


def masks(row,key):
    method={"kvzip":"restore","attic":"restore_attic"}[key]
    source=original(key,row)
    items={r["keep"]:r for r in read(source) if r["method"]==method}
    if set(items)!=set(BUDGETS) or row["split"]!="dev":raise ValueError("expected only development sentences")
    result={}
    with np.load(ROOT/items[.05]["mask_file"],allow_pickle=False) as f:
        n=int(f["n"])
        data=f["masks"]
        for ratio,r in items.items():
            i=r["mask_index"]
            v=np.unpackbits(data[i],axis=-1,bitorder="little",count=n).astype(bool)
            if r["id"]!=row["id"] or r["restore_n"]!=8 or v.sum()!=(round(ratio*n)-8)*np.prod(v.shape[:2]):
                raise ValueError("unexpected subject or slots")
            result[ratio]=(v,r["score"])
    return result


def inspect(row):
    if row["id"] not in sample(2):raise ValueError("only discovery blocks")
    k=masks(row,"kvzip")
    a=masks(row,"attic")
    fixed=decide(k[.05][0],a[.05][0],PREFIX)
    data=[]
    for ratio in BUDGETS:
        mask,x=k[ratio]
        other,y=a[ratio]
        own=decide(mask,other,PREFIX)
        data.append(dict(id=row["id"],task=row["task"],budget=ratio,native_iou=own.iou,
                native_host=own.host(),fixed_host=fixed.host(),kvzip=x,attic=y,
                adaptive=y if own.use_attic else x,from5=y if fixed.use_attic else x,
                oracle=max(x,y)))
    return data


def summarize(rows):
    pct=lambda f: 100*mean(v[f] for v in rows)
    within=defaultdict(set)
    for r in rows:within[r["task"]].add(r["native_host"])
    return dict(n=len(rows),kvzip=pct("kvzip"),attic=pct("attic"),native=pct("adaptive"),from5=pct("from5"),
                oracle=pct("oracle"),mean_iou=mean(r["native_iou"] for r in rows),
                changes=sum(r["native_host"]!=r["fixed_host"] for r in rows),
                varied=sum(len(s)>1 for s in within.values()),multi=sum(1 for k in within if sum(v["task"]==k for v in rows)>=2),
                total_attic=sum(r["native_host"]=="attic" for r in rows),
                differing=sum(r["kvzip"]!=r["attic"] for r in rows),
                wrong=sum(r["adaptive"]<r["oracle"] for r in rows))


def main():
    entries=[]
    for row in sample(2).values():
        if all(original(x,row).exists() for x in ("kvzip","attic")):entries.extend(inspect(row))
    if not entries:return
    summary={k:summarize([r for r in entries if r["budget"]==k]) for k in BUDGETS}
    lines=["# 重合度选择对预算是否敏感","",
      "只使用提出阈值的前两个开发区组。直接复用原始的生成回答。每个预算都使用固定的 0.28 阈值。"
      "本预算列根据该预算下的两张掩码选择。沿用 5% 列固定 5% 时选择的方法，只换到相应预算下的回答。"
      "上限为逐题查看结果再挑高分方法。各行是同一批题，不代表新增独立样本。","",
      "|保留|题数|平均交并比|选 Attic|与 5% 选择不同|KVzip+|Attic|本预算|沿用 5%|上限|异分里选错|同题型切换|",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,t in summary.items():
        lines.append(f"|{key:.0%}|{t['n']}|{t['mean_iou']:.3f}|{t['total_attic']}|{t['changes']}|{t['kvzip']:.2f}|"
                     f"{t['attic']:.2f}|{t['native']:.2f}|{t['from5']:.2f}|{t['oracle']:.2f}|"
                     f"{t['wrong']} / {t['differing']}|{t['varied']} / {t['multi']}|")
    lines+=["","最后一列的分母是至少各有两题的题型数，分子是同一题型内执行过两种选择的题型数。"
      "预算扩大时，两个掩码偶然重合的机会和 Attic 探针的内容都有可能改变。"
      "这一分析不重新校准阈值，也不能用跨预算表现替代新题检验。",""]
    out=ROOT/"results"
    put(out/"gate_transfer.md","\n".join(lines))
    put(out/"gate_transfer.csv",csv_text(entries))
    put(out/"gate_transfer.json",json.dumps(summary,indent=2)+"\n")
    print("\n".join(lines[-7:-3]))


if __name__=="__main__":main()
