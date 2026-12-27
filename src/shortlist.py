"""Development-only, balanced paired comparisons. Never select on the confirmation split."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json

from devpanel import MODEL, ROOT, sample, original, dest
from pilot_report import put, csv_text, read

OUT=ROOT/"results"
REFERENCE=("restore_attic","restore","attic","kvgrad","kvzip","snap","stream","random")
DISCOVERY_BLOCK="327"
VOLUME={"neighbors":16,"recovery":3,"boundaries":10,"compact":16}


def scores(doc):
    if doc["split"]!="dev" or doc["id"] not in sample(): raise ValueError("development only")
    full={}
    arms={}
    for source in ("kvzip","attic"):
        filename=original(source,doc)
        if not filename.is_file(): return None
        for r in read(filename):
            if r["keep"] in (1.,.05) and r["arm"]=="base":
                if r["id"]!=doc["id"] or r["split"]!="dev" or r["model"]!=MODEL:
                    raise ValueError("mislabeled baseline")
                full[r["method"]]=r
    if set(full)!={"full",*REFERENCE}: raise ValueError("incomplete baselines")
    baselines={k:full[k]["score"] for k in (*REFERENCE,"full")}
    cap=full["restore_attic"]["kv_bytes"]
    for source in ("kvzip","attic"):
        file=dest(MODEL,source,doc)
        if file.is_file():
            for r in read(file):
                if r["method"]=="reference": continue
                if r["kv_bytes"]!=cap: raise ValueError("unequal pilot")
                arms[f"neighbors/{source}/{r['method']}"]=r["score"]
    for suite in ("factor","boundary","compact"):
        path=OUT/suite/"raw"/f"{MODEL}_{doc['id']}.jsonl"
        if not path.is_file(): continue
        for r in read(path):
            if r["split"]!="dev" or r["id"]!=doc["id"] or r["model"]!=MODEL:
                raise ValueError("unmatched arm")
            if suite=="compact":
                if r["cap"]!=cap or r["image_bytes"]>cap: raise ValueError("storage")
                arms["compact/"+r["method"]]=r["score"]
            elif suite=="factor":
                if r["arm"]!="restore" or r["host"] in ("kvzip","attic"): continue
                if r["kv_bytes"]!=cap: raise ValueError("unmatched receiver")
                arms["recovery/"+r["host"]]=r["score"]
            else:
                if r["arm"] in ("reference","shifted","shuffled"): continue
                if r["arm"]=="left" and r["selector"]!="kvgrad": continue
                if r["kv_bytes"]!=cap: raise ValueError("unmatched boundary")
                arms[f"boundaries/{r['selector']}/{r['arm']}"]=r["score"]
    return baselines,arms


def rank(data,suite):
    ready={}
    groups=Counter()
    for identifier, (base, candidates) in data.items():
        options={k:v for k,v in candidates.items() if k.startswith(suite+"/")}
        if len(options)!=VOLUME[suite]: continue
        ready[identifier]=(base,options)
        groups[identifier.rsplit("-",1)[1]]+=1
    blocks=[i for i,n in groups.items() if n==13]
    ids=sorted(i for i in ready if i.rsplit("-",1)[1] in blocks)
    if not ids:
        return len(ready),[],{}
    configs=sorted(ready[ids[0]][1])
    if any(sorted(ready[i][1])!=configs for i in ids): raise ValueError("candidate mismatch")
    comp={k:mean(ready[i][0][k] for i in ids) for k in REFERENCE}
    top=max(comp,key=comp.get)
    details=[]
    for name in configs:
        y=[ready[i][1][name] for i in ids]
        pairs=[(i,v-ready[i][0][top]) for i,v in zip(ids,y,strict=True)]
        clean=[v for i,v in pairs if i.rsplit("-",1)[1]!=DISCOVERY_BLOCK]
        details.append(dict(suite=suite,name=name,documents=len(ids),blocks=len(blocks),mean_pct=100*mean(y),
             ref=top,reference_pct=100*comp[top],gain_pp=100*mean(d for _,d in pairs),
             gain_without_first_block=100*mean(clean) if clean else None,
             gains=sum(d>0 for _,d in pairs),losses=sum(d<0 for _,d in pairs),
             lost_from_full=sum(ready[i][0]["full"]==1 and v<1 for i,v in zip(ids,y,strict=True))))
    details.sort(key=lambda x:(-x["mean_pct"],x["name"]))
    evaluation={}
    if len(blocks)>=3:
        for index in blocks:
            train=[i for i in ids if i.rsplit("-",1)[1]!=index]
            valid=[i for i in ids if i.rsplit("-",1)[1]==index]
            pick=max(configs,key=lambda k:mean(ready[i][1][k] for i in train))
            control=max(REFERENCE,key=lambda k:mean(ready[i][0][k] for i in train))
            d=100*mean(ready[i][1][pick]-ready[i][0][control] for i in valid)
            evaluation[index]=dict(pick=pick,control=control,gain_pp=d)
    return len(ready),details,evaluation


def main():
    data={}
    for row in sample().values():
        entry=scores(row)
        if entry: data[row["id"]]=entry
    lines=["# 开发面板筛查","",
           "每个子表只比较同样的题，要求同序号 13 项齐全。候选对照为同题平均分最高的原始 5% BF16 方法。"
           "排除首次发现区组时，保持原对照不变。量化面板仅供存储预算对照，不能用它证明选择算法优于同量化器。",
           "","确认集不参与。至少有三个完整区组时，用其余区组选择规则和对照，列出留出区组的平均差。"
           "开发结果仅用于选方法，不能替代独立验证。",""]
    summary={}
    csv=[]
    labels=dict(neighbors="局部与跨头",recovery="恢复模块与其他选择器",boundaries="边界选择",compact="按物理字节压缩")
    for suite,label in labels.items():
        n,rows,blocks=rank(data,suite)
        summary[suite]=dict(ready=n,rank=rows,holdouts=blocks)
        lines.append(f"## {label} · 已有 {n}/65 题")
        lines.append("")
        if not rows:
            lines+=["没有齐全的区组，暂不排名。",""]
            continue
        lines+=[f"同题 {rows[0]['documents']} 道，对照 {rows[0]['ref']} 得 {rows[0]['reference_pct']:.2f}。","",
                "|规则|分数 %|差 pp|剔除区组 327 后 pp|增 / 减|","|---|---:|---:|---:|---:|"]
        for r in rows:
            clean=r["gain_without_first_block"]
            s="—" if clean is None else f"{clean:+.2f}"
            lines.append(f"|{r['name']}|{r['mean_pct']:.2f}|{r['gain_pp']:+.2f}|{s}|{r['gains']} / {r['losses']}|")
        if blocks:
            val=mean(z["gain_pp"] for z in blocks.values())
            lines+=["",f"留一区组交叉验证的平均差为 {val:+.2f} 个百分点。"]
        lines+=[""]
        csv+=rows
    put(OUT/"shortlist.json",json.dumps(summary,indent=2)+"\n")
    put(OUT/"shortlist.csv",csv_text(csv))
    put(OUT/"shortlist.md","\n".join(lines))
    print("paired dev panels",{k:v["ready"] for k,v in summary.items()})


if __name__=="__main__": main()

