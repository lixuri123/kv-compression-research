"""Equal-weight paired reporting on complete 13-task blocks only."""
import json
from collections import defaultdict
from statistics import mean
from pathlib import Path
import argparse
import numpy as np
from transformers import AutoTokenizer

import cpu_replication as cr
from packed import template,pack_context,local_model
from rank_store import digest
from audit_masks import ARCH,require
from pilot_report import read,csv_text,put
from paired import paired
import grade

OUT=cr.OUT


def split(label):
    if label=="full":return 1,"full",0
    fields=label.split(".")
    return int(fields[0].rstrip("x")),(fields[2] if "x" in fields[0] else fields[1]),0 if fields[-1]=="bare" else 8


def audit(name,row,tok,version):
    rows=read(cr.path(name,row))
    require([r["arm"] for r in rows]==cr.ARMS,"actions")
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    l,h=ARCH[name]
    lh=l*h
    source=digest(name,prefix,doc)
    with np.load(cr.path(name,row,"masks"),allow_pickle=False) as obj:
        meta=json.loads(str(obj["meta"]))
        require(int(obj["n"])==int(meta["n"])==n and obj["arms"].tolist()==cr.ARMS[1:],"masks")
        require((meta["signature"],meta["digest"],meta["model"],meta["split"],meta["id"])==
                (version["bank"],source,name,"dev",row["id"]),"bank signature")
        dims=obj["actions"]
        costs=obj["cost"]
        require(dims.shape==(l,h) and costs.shape==(lh,2) and np.isfinite(costs).all() and
                np.array_equal(dims.ravel(),costs[:,1]<costs[:,0]) and
                np.array_equal(obj["shuffle"].sum(1),dims.sum(1)),"direction")
        masks=dict(zip(cr.ARMS[1:],obj["masks"],strict=True))
        require(all(np.array_equal(masks[v],masks["64.v32"]) for v in
                    ("64.v23","64.learned","64.shuffle")),"mixed slots")
    for r in rows:
        label=r["arm"]
        ratio,fmt,tail=split(label)
        require((r["model"],r["id"],r["task"],r["n_ctx"],r["source"],r["split"],r["revision"])==
                (name,row["id"],row["task"],n,source,"dev",version["code"]),"subject or code")
        require(r["restore_error"]<=.003 and r["first_error"]<=.002 and
                0<len(r["tokens"])<=row["max_new"] and
                r["pred"]==tok.decode(r["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                and grade.score(row,r["pred"])==r["score"],"prediction")
        limit=min(n*lh*512//ratio,round(n/ratio)*lh*512)
        if ratio==1:
            require(r["slots"]==n*lh and r["payload"]==r["cap"]==limit,"Full")
            continue
        raw=np.unpackbits(masks[label],axis=-1,bitorder="little")
        require(raw.shape==(l,h,(n+7)//8*8) and raw[...,:4].all() and not raw[...,n:].any(),"mask geometry")
        slots=int(raw.sum())+tail*lh
        size=64+4*lh
        if fmt=="bf16":
            per=512
            size+=slots*per
        else:
            per={"rot44":160,"rot33":128,"v32":84,"v23":84,"v33":100,"v22":68,"learned":84,"shuffle":84}[fmt]
            size+=lh*(5+tail)*512+per*(slots-(tail+4)*lh)
        require((slots,size,limit)==(r["slots"],r["payload"],r["cap"]) and
                len(r["sha"])==64 and 0<=limit-size<per,"slot count or bytes")
    return {r["arm"]:r for r in rows}


def tables(name,observations):
    ids=sorted(observations)
    groups=defaultdict(list)
    for k in ids:groups[k.rsplit("-",1)[-1]].append(k)
    use=[k for k in ids if len(groups[k.rsplit("-",1)[-1]])==13]
    if not use:return [],[],[],{}
    number=len(use)
    points={m:{k:observations[k][m]["score"] for k in use} for m in cr.ARMS}
    baseline=points["full"]
    metrics=[]
    taskrows=[]
    for label,by in points.items():
        a=[observations[k][label] for k in use]
        metrics.append(dict(model=name,arm=label,n=number,score=100*mean(by.values()),
               bytes=100*mean(r["payload"]/observations[k]["full"]["payload"] for k,r in zip(use,a,strict=True)),
               positions=100*mean(r["slots"]/observations[k]["full"]["slots"] for k,r in zip(use,a,strict=True)),
               original_correct=sum(x==1 for x in baseline.values()),
               missed=sum(baseline[k]==1 and by[k]<1 for k in by),
               fixed=sum(baseline[k]<1 and by[k]==1 for k in by),truncated=sum(not r["stopped"] for r in a)))
        for task in sorted({r["task"] for r in a}):
            selected=[r for r in a if r["task"]==task]
            taskrows.append(dict(model=name,arm=label,task=task,n=len(selected),score=100*mean(r["score"] for r in selected)))
    tests=[]
    outcomes={}
    for arm,comparison in cr.PRIMARY+cr.EXTRA:
        diffs={k:100*(points[arm][k]-points[comparison][k]) for k in use}
        subsets=sorted({k.rsplit("-",1)[-1] for k in use})
        by={g:round(mean(v for k,v in diffs.items() if k.endswith("-"+g)),4) for g in subsets}
        tests.append(dict(model=name,a=arm,b=comparison,primary=int([arm,comparison] in cr.PRIMARY),
                      n=number,delta=mean(diffs.values()),up=sum(v>0 for v in diffs.values()),
                      down=sum(v<0 for v in diffs.values()),blocks=json.dumps(by)))
    if len(use)==39:
        for target,cmp in cr.PRIMARY:
            ratio=split(target)[0]
            alternatives={label:val for label,val in points.items() if split(label)[0]==ratio and label!=target}
            outcomes[target]=paired(baseline,points[target],alternatives)
    return metrics,taskrows,tests,outcomes


def summarize(name,progress,table,tests,details):
    lines=[f"## {name} · {progress}/39",""]
    if not table:return lines+["尚无完整的 13 题区组。",""]
    lines+=[f"以下纳入 {table[0]['n']} 题，按任务等权。","",
           "|方案|得分 %|存储 %|位置 %|Full 满分后损失|挽回满分|触顶|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        lines.append(f"|{row['arm']}|{row['score']:.2f}|{row['bytes']:.4f}|{row['positions']:.2f}|"
                     f"{row['missed']}/{row['original_correct']}|{row['fixed']}|{row['truncated']}|")
    lines+=["","### 预先指定的主比较","",
            "|候选|对照|差 pp|升 / 降|分任务重抽 95%|分区组重抽 95%|",
            "|---|---|---:|---:|---:|---:|"]
    for item in tests:
        if not item["primary"]:continue
        a,b=item["a"],item["b"]
        outcome=details[a]["pairwise"][b] if details else {}
        def ci(k):return "[%.2f, %.2f]"%tuple(outcome[k]) if k in outcome else "—"
        lines.append(f"|{a}|{b}|{item['delta']:+.2f}|{item['up']} / {item['down']}|{ci('strata_ci')}|{ci('block_ci')}|")
    if details:
        lines+=["","### 同倍率的其余方法取最强","","|候选|最高分对照|分差 pp|按任务 95%|按区组 95%|","|---|---|---:|---:|---:|"]
        for a,v in details.items():
            d=v["against_best"]
            lines.append(f"|{a}|{v['best']}|{d['gain_pp']:+.2f}|"+"[%.2f, %.2f]|[%.2f, %.2f]|"%tuple(
                d["strata_ci"]+d["block_ci"]))
    return lines+[""]


def main():
    version=cr.plan()
    require((OUT/"protocol.json").read_text()==json.dumps(version,sort_keys=True,indent=2)+"\n","frozen program")
    count=0
    alarms=[]
    panels=[]
    methods=[]
    breakdown=[]
    tests=[]
    outcomes={}
    complete_by_model={}
    for name in cr.bank.MODELS:
        obs={}
        tok=None
        for row in cr.jobs():
            if not cr.path(name,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:
                obs[row["id"]]=audit(name,row,tok,version)
                count+=len(cr.ARMS)
            except Exception as ex: alarms.append([name,row["id"],repr(ex)])
        table,subtasks,pairs,detail=tables(name,obs)
        methods+=table
        breakdown+=subtasks
        tests+=pairs
        outcomes[name]=detail
        complete_by_model[name]=len(obs)
        panels+=summarize(name,len(obs),table,pairs,detail)
    status=dict(algorithm=version["code"],records=count,expected=version["expected"],issues=alarms,
                contexts=complete_by_model,complete=(count==version["expected"] and not alarms))
    lines=["# 新开发区组的同预算复核","",
           f"审核通过 {count}/{version['expected']} 条。{len(alarms)} 项异常。每组须含全部 13 个任务才参与均分。"
           "每模型 39 题时，给出 5000 次配对重抽样，并在每次抽样内重新取最强对手。"
           "只有 3 个区组，区间只能用来判断开发阶段的稳定性。","",
           "[固定方案](../../docs/replication.md) · [进度](audit.json) · [子任务](tasks.csv) · [全部差异](differences.csv) · "
           "[区间](intervals.json)",""]
    if alarms:panels+=["## 核验失败","",str(alarms)]
    for title,data in (("methods",methods),("tasks",breakdown),("differences",tests)):
        put(OUT/(title+".csv"),csv_text(data))
    put(OUT/"report.md","\n".join(lines+panels)+"\n")
    put(OUT/"intervals.json",json.dumps(outcomes,indent=2,allow_nan=False)+"\n")
    put(OUT/"audit.json",json.dumps(status,indent=2)+"\n")
    print("replication",count,complete_by_model,alarms[:1])
    if alarms:raise ValueError("replication audit")


if __name__=="__main__":main()

