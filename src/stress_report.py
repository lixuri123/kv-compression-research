"""Independent arithmetic for strict byte caps and future-query attribution."""
from statistics import mean
import json
import math
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer

from packed import local_model,template,pack_context
from audit_masks import ARCH,require
from pilot_report import read,csv_text,put
import precision_stress as st
import cpu_replay_bank as bank
from cpu_prefix import cases
import grade

OUT=st.OUT
CONTROLS=("64.v32","64.v23","64.shuffle","64.plain","64.opposite","64.rot44","64.v33","64.v22")
LABELS=("v32","v23","learned","plain","shuffle","opposite","oracle")


def diag(doc,model,a):
    learned=a["swap_64.learned"]
    future=a["future"]
    scores=a["risk_64.learned"]
    plain=a["risk_64.plain"]
    l,h=learned.shape
    require(l>0 and h>0 and all(z.shape==(l*h,2) and np.isfinite(z).all() and (z>=0).all()
                          for z in (future,scores,plain)),"invalid costs")
    require(np.array_equal(learned.ravel(),scores[:,1]<scores[:,0]),"action disagreement")
    require(np.array_equal(a["swap_64.plain"].ravel(),plain[:,1]<plain[:,0]),"plain orientation")
    require(np.array_equal(a["swap_64.shuffle"].sum(-1),learned.sum(-1)),"unbalanced shuffle")
    require(np.array_equal(a["swap_64.opposite"],~learned),"inverse orientation")
    require(np.array_equal(a["swap_32.learned"].ravel(),
                           a["risk_32.learned"][:,1]<a["risk_32.learned"][:,0]),"32 orientation")
    oracle=future[:,1]<future[:,0]
    index=np.arange(l*h)
    result=[]
    for name in LABELS:
        if name=="v32":swap=np.zeros(l*h,bool)
        elif name=="v23":swap=np.ones(l*h,bool)
        elif name=="oracle":swap=oracle
        else:swap=a["swap_64."+name].ravel()
        mask=swap.astype(int)
        result.append(dict(model=model,id=doc["id"],arm=name,
            value=float(swap.mean()),agreement=float((swap==oracle).mean()),
            calibration=float(scores[index,mask].mean()),risk=float(future[index,mask].mean()),
            median_risk=float(np.median(future[index,mask]))))
    return result


def verify(row,model,tok,rev):
    doc=read(st.dest(model,row))
    l,h=ARCH[model]
    n=doc[0]["n"]
    prefix,_=template(tok)
    data=pack_context(row["context"],tok,prefix)
    digest=bank.digest(model,prefix,data)
    require(n==len(prefix)+len(data),"length")
    require([d["arm"] for d in doc]==st.TARGETS,"method mismatch")
    lh=l*h
    with np.load(st.dest(model,row,"traces"),allow_pickle=False) as a:
        require(int(a["n"])==n and a["arms"].tolist()==st.TARGETS,"trace mismatch")
        extra=diag(row,model,a)
        for r in doc:
            require((r["id"],r["task"],r["model"],r["source"],r["n"],r["split"],r["revision"])==
                     (row["id"],row["task"],model,digest,n,"dev",rev),"identity")
            require(r["first_error"]<=.002 and r["restore_error"]<=.003,"numeric check")
            require(0<len(r["tokens"])<=row["max_new"] and tok.decode(r["tokens"],skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)==r["pred"] and grade.score(row,r["pred"])==r["score"],"response")
            if r["arm"]=="full":
                require(r["payload"]==lh*n*512 and r["slots"]==lh*n,"full")
                continue
            factor,branch=r["arm"].split(".")
            factor=int(factor)
            limit=min(lh*n*512//factor,round(n/factor)*lh*512)
            mask=a["mask_"+r["arm"]]
            z=np.unpackbits(mask,axis=-1,bitorder="little")
            require(z.shape==(l,h,(n+7)//8*8) and z[...,:4].all() and not z[...,n:].any(),"mask")
            entries=int(z.sum())-lh*4
            fixed=64+4*lh+512*lh*12
            if branch in ("bf16","reference"):
                per=512
            else:
                fixed+=lh*512
                per={"rot44":160,"rot33":128,"v44":132,"v33":100,"v22":68}.get(branch,84)
            actual=fixed+entries*per
            require((r["ratio"],r["slots"],r["payload"],r["cap"])==(factor,entries+lh*12,actual,limit)
                    and len(r["sha"])==64,"accounting")
            if branch!="reference":require(0<=limit-actual<per,"unfilled budget")
            if branch in {"reference","v23",*st.DYNAMIC}:
                require(np.array_equal(mask,a["mask_"+str(factor)+".v32"]),"mask changed")
    return doc,extra


def summarize(model,group,details):
    rows=[]
    risk=[]
    for name in st.TARGETS:
        docs=[{r["arm"]:r for r in d} for d in group]
        data=[d[name] for d in docs]
        stt=dict(model=model,arm=name,n=len(data),score=100*mean(r["score"] for r in data),
                pct=100*mean(d[name]["payload"]/d["full"]["payload"] for d in docs),
                positions=100*mean(d[name]["slots"]/d["full"]["slots"] for d in docs),
                capped=sum(not r["stopped"] for r in data),
                breaks=sum(d["full"]["score"]==1 and d[name]["score"]<1 for d in docs),
                gains=sum(d[name]["score"]==1 and d["full"]["score"]<1 for d in docs))
        rows.append(stt)
    for name in LABELS:
        sub=[k for k in details if k["arm"]==name]
        risk.append(dict(model=model,arm=name,n=len(sub),**{key:mean(k[key] for k in sub)
                     for key in ("value","agreement","risk","calibration","median_risk")}))
    ablation=[]
    for control in CONTROLS:
        diff=[d[st.MAIN]["score"]-d[control]["score"] for d in docs]
        ablation.append(dict(model=model,control=control,n=len(diff),delta=100*mean(diff),
                     win=sum(v>0 for v in diff),loss=sum(v<0 for v in diff)))
    return rows,risk,ablation


def main():
    rev=st.revision()
    manifest=json.loads((OUT/"pilot.json").read_text())
    require(manifest["code"]==rev and manifest["arms"]==st.TARGETS and manifest["ids"]==[r["id"] for r in cases(0)],
            "manifest")
    measures=[]
    stats=[]
    probes=[]
    pairs=[]
    issues=[]
    count=0
    panels=[]
    for model in bank.MODELS:
        data=[]
        analyses=[]
        tok=None
        for row in cases(0):
            if not st.dest(model,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(model),local_files_only=True)
            try:
                values,local=verify(row,model,tok,rev)
                data.append(values)
                analyses.extend(local)
                count+=len(values)
            except Exception as ex: issues.append((model,row["id"],repr(ex)))
        panels+=[f"## {model} · {len(data)}/13",""]
        if not data:continue
        metric,probe,pair=summarize(model,data,analyses)
        stats.extend(metric)
        probes.extend(probe)
        measures.extend(analyses)
        pairs.extend(pair)
        panels+=["|分支|得分 %|字节 %|位置 %|Full 满分后损失|触顶|","|---|---:|---:|---:|---:|---:|"]
        for d in metric:
            panels.append(f"|{d['arm']}|{d['score']:.2f}|{d['pct']:.4f}|{d['positions']:.2f}|{d['breaks']}|{d['capped']}|")
        panels+=["","### 主方法对各对照","","|64.learned 减去|分差 pp|升 / 降|","|---|---:|---:|"]
        for r in pair:panels.append(f"|{r['control']}|{r['delta']:+.2f}|{r['win']} / {r['loss']}|")
        panels+=["","### 相同位置分配多出的一位","","|分配|V 多一位比例|方向一致率|校准误差|真实问题读出误差|",
            "|---|---:|---:|---:|---:|"]
        for r in probe:
            panels.append(f"|{r['arm']}|{r['value']:.2%}|{r['agreement']:.2%}|{r['calibration']:.6f}|{r['risk']:.6f}|")
        panels.append("")
    lines=["# 严格字节预算下的 64 倍压力测试","",
           f"开发区组 327，共验证 {count}/468 条生成，核验异常 {len(issues)}。每模型每任务 1 题，"
           "只能作为进一步取舍的依据。压缩只计历史存储。解码先展开，不能推断带宽或实际加速。","",
           "64.reference 是使用相同位置的 BF16 诊断，超过字节上限。oracle 使用真实问题后验计算逐头方向，"
           "只列误差下界，没有作为方法生成。高一致率也可能来自固定偏好，需比较统一分配与层内打乱。",
           "读出误差在源位置上归一化，按头平均后再按文档平均，若改善也不等于答案正确率提高。","",
           "[方法](../../docs/stress.md) · [得分](methods.csv) · [对照](paired.csv) · [读出误差](headwise.csv) · [核验](audit.json)",""]
    for title,vals in (("methods",stats),("paired",pairs),("headwise",probes),("diagnostics",measures)):
        put(OUT/(title+".csv"),csv_text(vals))
    if issues:panels+=[str(issues)]
    put(OUT/"report.md","\n".join(lines+panels)+"\n")
    put(OUT/"audit.json",json.dumps(dict(revision=rev,records=count,issues=issues,
        complete=count==468 and not issues),indent=2)+"\n")
    print("verified stress",count,issues[:2])
    if issues:raise ValueError("invalid stress data")


if __name__=="__main__":main()

