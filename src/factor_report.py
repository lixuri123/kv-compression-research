"""Verify masks and read out a telescoping decomposition for each selector."""
from collections import defaultdict
from statistics import mean
import json
import numpy as np

from audit_masks import ARCH, require
import grade
from devpanel import MODEL, ROOT, sample, original
from factor_plan import CASES, SELECTORS, TAILS, ARMS, cost_offset, MATCHES, OUT
from pilot_report import put, csv_text, read


def inspect(doc, path):
    batch=read(path)
    n=batch[0]["n_ctx"]
    l,h=ARCH[MODEL]
    require([(r["host"],r["arm"]) for r in batch]==CASES,"arms")
    archive=OUT/"masks"/(path.stem+".npz")
    with np.load(archive,allow_pickle=False) as f:
        masks=f["masks"]
        pos=f["positions"]
        require(int(f["x"])==8 and int(f["n"])==n and len(f["ordinary"])==8
                and np.array_equal(f["fields"],np.asarray(CASES)),"tail header")
    require(masks.shape==(len(CASES),l,h,(n+24+7)//8),"shape")
    fixed={}
    ref_info=[]
    for i,r in enumerate(batch):
        s,a=CASES[i]
        d,p=cost_offset(a,8)
        require(r["id"]==doc["id"] and r["split"]=="dev" and r["task"]==doc["task"]
                and r["model"]==MODEL and r["mask_index"]==i and ROOT/r["mask_file"]==archive
                and n==r["n_ctx"] and n+p==r["position"]==pos[i],"identifiers")
        require(grade.score(doc,r["pred"])==r["score"],"scoring")
        bits=np.unpackbits(masks[i],axis=-1,bitorder="little").astype(bool,copy=False)
        slots=l*h*(round(.05*n)+d)
        require(slots==bits.sum()==r["slots"] and r["kv_bytes"]==slots*512,"budget")
        require(bits[...,:4].all() and not bits[...,n+24:].any(),"sink or padding")
        for j,tail in enumerate(TAILS):
            require((bits[...,n+8*j:n+8*(j+1)]==(tail==a)).all(),"tail mismatch")
        src=bits[...,:n]
        if a!="plain": require(np.array_equal(fixed.setdefault(s,src),src),"source mask changed")
        if (s,a) in MATCHES:
            kind,method=MATCHES[s,a]
            ref,=[x for x in read(original(kind,doc)) if x["method"]==method and x["keep"]==.05]
            with np.load(ROOT/ref["mask_file"],allow_pickle=False) as file:
                old=np.unpackbits(file["masks"][ref["mask_index"]],axis=-1,bitorder="little",count=n)
            overlap=np.count_nonzero(src&old)/np.count_nonzero(src)
            require(overlap>=.99,"original input overlap")
            require(r["original_same_text"]==(r["pred"]==ref["pred"]) and r["original_score"]==ref["score"],
                    "original reference")
            ref_info.append((float(overlap),r["original_same_text"],r["original_score"]==r["score"]))
    return batch,ref_info


def report():
    records=defaultdict(list)
    checks=[]
    issues=[]
    for row in sample().values():
        path=OUT/"raw"/(MODEL+"_"+row["id"]+".jsonl")
        if not path.exists(): continue
        try:
            batch,refs=inspect(row,path)
        except Exception as e:
            issues.append((row["id"],repr(e)))
            continue
        checks+=refs
        for r in batch:
            records[r["host"],r["arm"]].append(r["score"])
    n=len(records.get(CASES[0],[]))
    lines=["# 选择和恢复分解","",f"已核验 {n}/65 份开发文档、{n*len(CASES)}/1300 条生成，{len(issues)} 个问题。",
           "薄缓存和仅后移位置两种分支少 8 个位置，只用于拆解效应。不同环节的增量随干预顺序变化。"]
    summary=[]
    effects=[]
    if checks:
        lines+=[f"与首轮对照的最小选位重合 {min(x[0] for x in checks):.4%}，"
                f"同回答 {sum(x[1] for x in checks)}/{len(checks)}，同分 {sum(x[2] for x in checks)}/{len(checks)}。"]
        lines+=["","|选择|分支|平均得分 %|","|---|---|---:|"]
        for (s,a),ys in records.items():
            v=mean(ys)*100
            summary.append(dict(selector=s,arm=a,n=n,score_pct=v))
            lines.append(f"|{s}|{a}|{v:.2f}|")
        lines+=["","|选择|分支差|百分点|升 / 降|","|---|---|---:|---:|"]
        for s in SELECTORS:
            for a,b in [*zip(ARMS[1:],ARMS[:-1]),("restore","plain"),("restore","ordinary")]:
                d=np.array(records[s,a])-np.array(records[s,b])
                value=float(100*d.mean())
                pos,neg=int((d>0).sum()),int((d<0).sum())
                effects.append(dict(selector=s,contrast=a+"-"+b,n=n,gain_pp=value,positive=pos,negative=neg))
                lines.append(f"|{s}|{a}−{b}|{value:+.2f}|{pos}/{neg}|")
    status=dict(n=n,records=n*len(CASES),issues=issues,complete=n==65 and not issues)
    put(OUT/"summary.csv",csv_text(summary))
    put(OUT/"effects.csv",csv_text(effects))
    put(OUT/"status.json",json.dumps(status,indent=2)+"\n")
    put(OUT/"report.md","\n".join(lines)+"\n")
    print("factor",n,"/65, issues",issues[:2])
    if issues: raise ValueError("inconsistent factorial panel")


if __name__=="__main__": report()

