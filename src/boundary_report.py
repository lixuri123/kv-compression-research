"""CPU verification of boundary selectors and within-batch references."""
import json
from statistics import mean
from collections import defaultdict

import numpy as np
import boundary as b
import grade
from audit_masks import ARCH,require
from devpanel import MODEL,ROOT,sample
from factor_plan import OUT as FACTOR
from pilot_report import read,put,csv_text

FOUND="niah_multikey_1-327"


def inspect(path,row):
    batch=read(path)
    refs={r["host"]:r for r in read(FACTOR/"raw"/path.name) if r["arm"]=="restore"}
    require([(r["selector"],r["arm"]) for r in batch]==b.CASES,"arms")
    n=batch[0]["n_ctx"]
    l,h=ARCH[MODEL]
    slots=round(.05*n)*l*h
    arc=b.OUT/"masks"/(path.stem+".npz")
    with np.load(arc,allow_pickle=False) as f:
        require(int(f["n"])==n and int(f["x"])==8 and np.array_equal(f["fields"],b.CASES),"metadata")
        masks=f["masks"]
        mark=f["mark"]
    require(mark.shape==(n,) and mark.dtype==bool,"marker shape")
    with np.load(ROOT/refs[b.HOSTS[0]]["mask_file"],allow_pickle=False) as f:
        matched=f["masks"]
    for i,r in enumerate(batch):
        ref=refs[r["selector"]]
        require(r["id"]==row["id"] and r["split"]=="dev" and r["task"]==row["task"] and
                r["n_ctx"]==n and r["position"]==n+8 and r["mask_index"]==i and r["model"]==MODEL
                and ROOT/r["mask_file"]==arc and r["revision"]==b.revision(),"row mismatch")
        require(r["score"]==grade.score(row,r["pred"]) and r["original_score"]==ref["score"] and
                r["same_text"]==(r["pred"]==ref["pred"]),"grade")
        actual=np.unpackbits(masks[i],axis=-1,bitorder="little")
        require(actual[...,:4].all() and actual[...,n:n+8].all() and not actual[...,n+8:].any(),"tail")
        require(actual.sum()==slots==r["slots"] and r["kv_bytes"]==slots*512,"budget")
        old=np.unpackbits(matched[ref["mask_index"]],axis=-1,bitorder="little",count=n)
        if r["arm"]=="reference": require(np.array_equal(old,actual[...,:n]),"reference drift")
        matched_row=actual[...,:n]
        r["added"]=int(np.count_nonzero(matched_row>old))
        r["mark_retention"]=int(matched_row[...,mark].sum())/max(1,int(mark.sum())*l*h)
    return batch


def report():
    rows=defaultdict(list)
    issues=[]
    for row in sample().values():
        path=b.target(MODEL,row["id"])
        if not path.exists(): continue
        try:
            batch=inspect(path,row)
        except Exception as e:
            issues.append((path.name,repr(e)))
            continue
        for r in batch: rows[r["selector"],r["arm"]].append(r)
    n=len(rows.get(b.CASES[0],[]))
    lines=["# 分隔位置配对初筛","",f"开发集 {n}/65 个文档，共 {n*21}/1365 条生成，核验异常 {len(issues)} 个。",
           "增量为同一批次中相对于各自恢复基线的配对得分差。排除初始案例后单列。"
           "只报告已测样本，不能外推未完成的任务。","",
           "|打分|规则|分数 %|增量 pp|排除发现例 pp|增 / 减|换入 %|边界保留 %|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    summary=[]
    for (s,a),data in rows.items():
        ref=rows[s,"reference"]
        d=[r["score"]-base["score"] for r,base in zip(data,ref,strict=True)]
        other=[x for r,x in zip(data,d,strict=True) if r["id"]!=FOUND]
        clean=mean(other)*100 if other else None
        gain=mean(d)*100
        score=mean(r["score"] for r in data)*100
        pos,neg=sum(x>0 for x in d),sum(x<0 for x in d)
        changed=mean(r["added"]/r["slots"] for r in data)*100
        cover=mean(r["mark_retention"] for r in data)*100
        summary.append(dict(host=s,arm=a,n=n,score=score,gain_pp=gain,excluding_first_pp=clean,positive=pos,
                            negative=neg,added_pct=changed,boundary_pct=cover))
        clean_str="—" if clean is None else f"{clean:+.2f}"
        lines.append(f"|{s}|{a}|{score:.2f}|{gain:+.2f}|{clean_str}|{pos}/{neg}|{changed:.2f}|{cover:.2f}|")
    tests=[r for (s,a),data in rows.items() if a=="reference" for r in data]
    diff=sum(not r["same_text"] for r in tests)
    changed=sum(r["original_score"]!=r["score"] for r in tests)
    lines.extend(["",f"与已有恢复实验比较，{len(tests)} 个同掩码原始分支中有 {diff} 个回答文本改变，{changed} 个得分改变。"])
    status=dict(n=n,records=n*21,issues=issues,complete=n==65 and not issues,
                reference_text_changes=diff,reference_score_changes=changed)
    put(b.OUT/"status.json",json.dumps(status,indent=2)+"\n")
    put(b.OUT/"summary.csv",csv_text(summary))
    put(b.OUT/"report.md","\n".join(lines)+"\n")
    print("boundary",n,"/65 issues",issues[:2])
    if issues: raise ValueError("boundary panel mismatch")


if __name__=="__main__":
    report()

