"""Same-subject, per-model reporting for the CPU-only reconstruction study."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import hashlib
from statistics import mean,median
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from audit_masks import ARCH,require
import cpu_replay_bank as bank
import cpu_replay_eval as ev
import cpu_prefix
from packed import local_model,template,pack_context
from pilot_report import put,read,csv_text
import grade
from short_probe import PRIMARY,COST_CONTROL
from public_errors import audit as word_labels

OUT=ev.OUT
DIRECTIONS=(PRIMARY,COST_CONTROL,("20x.replay.rot44","20x.replay.rot44.bare"),
            ("20x.learned.rot44","20x.plain.rot44"),
            ("20x.read_unique.rot44","20x.plain_unique.rot44"),
            ("20x.boost.bf16","20x.replay.bf16"),("20x.discount.bf16","20x.replay.bf16"),
            ("20x.boost.rot44","20x.replay.rot44"),("20x.discount.rot44","20x.replay.rot44"),
            ("32x.replay.rot44","32x.replay.bf16"),("32x.read_unique.rot44","32x.replay.rot44"),
            ("32x.replay.rot33","32x.replay.rot44"))
KEYS=["full","20x.replay.bf16","20x.replay.rot44","20x.read_unique.rot44","32x.replay.rot44"]


def counts(mask,n,mandatory,lh):
    bits=np.unpackbits(mask,axis=-1,bitorder="little")
    require(bits.shape[:2]==lh and bits.shape[2]==((n+7)//8)*8,"mask geometry")
    require(bits[...,:4].all() and not bits[...,n:].any(),"sink or padding")
    return int(bits.sum())+mandatory*lh[0]*lh[1]


def verify(model,row,tok,sig,version,rebuild=False):
    data=read(ev.artifact(model,row,"jsonl"))
    require([d["arm"] for d in data]==ev.ALL,"branch order")
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    l,h=ARCH[model]
    lh=l*h
    original=n*lh*512
    named=bank.digest(model,prefix,doc)
    with np.load(ev.artifact(model,row,"npz"),allow_pickle=False) as f:
        meta=json.loads(str(f["metadata"]))
        require((meta["signature"],meta["digest"],meta["model"],meta["id"],meta["split"])==
                (version,named,model,row["id"],"dev"),"cache bank source")
        require(int(meta["n"])==int(f["n"])==n and f["arms"].tolist()==ev.ALL[1:],"input tags")
        masks=f["masks"]
        require(masks.shape[0]==len(ev.ARMS),"mask count")
    for i,d in enumerate(data):
        require((d["model"],d["id"],d["split"],d["task"],d["revision"],d["source"],d["n_ctx"])==
                (model,row["id"],"dev",row["task"],sig,named,n),"subject or revision")
        require(d["first_error"]<=.002 and grade.score(row,d["pred"])==d["score"],"score or logits")
        require(0<len(d["tokens"])<=row["max_new"] and d["pred"]==tok.decode(d["tokens"],
                skip_special_tokens=True,clean_up_tokenization_spaces=False),"decoding")
        if i==0:
            require(d["slots"]==lh*n and d["cap"]==d["payload"]==original,"Full")
            continue
        arm=ev.ARMS[i-1]
        require(all(d[field]==v for field,v in asdict(arm).items()),"arm")
        cap=min(original//arm.factor,round(n/arm.factor)*lh*512)
        slots=counts(masks[i-1],n,arm.tail,(l,h))
        base=64+4*lh
        if arm.schema=="bf16":
            per=512
            actual=base+slots*512
        else:
            prot=4+arm.tail
            per=128 if arm.schema=="rot33" else 160
            actual=base+lh*(prot+(arm.schema!="plain44"))*512+(slots-prot*lh)*per
        require(d["cap"]==cap and slots==d["slots"] and actual==d["payload"] and
                    0<=cap-actual<per and len(d["serialization_sha256"])==64,"byte budget")
    if rebuild:
        raw,_=bank.read(model,row,prefix,doc)
        _,new,check=ev.construct(raw)
        require(np.array_equal(check,masks),"mask replay")
        require(all(x["serialization_sha256"]==y["serialization_sha256"] for x,y in zip(new,data,strict=True)),
                "serialized image hashes")
    return data,meta


def aggregate(model,docs):
    if not docs:return [],[]
    by=defaultdict(dict)
    for entries in docs:
        for d in entries:by[d["arm"]][d["id"]]=d
    rows=[]
    for arm,answers in by.items():
        n=len(answers)
        full=by["full"]
        good=[k for k,r in full.items() if r["score"]==1]
        def size(k):return full[k]["payload"]
        rows.append(dict(model=model,arm=arm,n=n,score=100*mean(x["score"] for x in answers.values()),
                    bytes=100*mean(r["payload"]/size(k) for k,r in answers.items()),
                    positions=100*mean(r["slots"]*512/size(k) for k,r in answers.items()),
                    full_hits=len(good),broken=sum(answers[k]["score"]<1 for k in good),
                    rescued=sum(r["score"]==1 and full[k]["score"]<1 for k,r in answers.items()),
                    capped=sum(not r["stopped"] for r in answers.values())))
    comparisons=[]
    for a,b in DIRECTIONS:
        if not (a in by and b in by):raise ValueError("missing paired methods")
        diffs=[by[a][k]["score"]-by[b][k]["score"] for k in by[a]]
        comparisons.append(dict(model=model,a=a,b=b,n=len(diffs),delta=100*mean(diffs),
                higher=sum(x>0 for x in diffs),lower=sum(x<0 for x in diffs)))
    return rows,comparisons


def panel(model,docs,meta,summaries,changes):
    lines=[f"## {model} · {len(docs)}/13",""]
    if not docs:return lines
    replay=median(float(x["replay_s"]) for x in meta)
    short=median(float(x["learned_s"]) for x in meta)
    lines.extend([f"原重放中位数 {replay:.1f} 秒，8 个学习位置的恢复和打分中位数 {short:.1f} 秒。"
                 "各阶段在共享 CPU 上测量，没有换算成 GPU 加速。","",
                 "|方法|得分 %|存储 %|槽位 %|原满分变错|原未满分变全对|触顶|",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for st in summaries:
        lines.append(f"|{st['arm']}|{st['score']:.2f}|{st['bytes']:.4f}|{st['positions']:.2f}|"
                     f"{st['broken']}/{st['full_hits']}|{st['rescued']}|{st['capped']}|")
    lines+=["","### 预设同题比较","","|方案|对照|分差 pp|升 / 降|","|---|---|---:|---:|"]
    for c in changes:
        lines.append(f"|{c['a']}|{c['b']}|{c['delta']:+.2f}|{c['higher']} / {c['lower']}|")
    lines+=["","### 逐题","","|题目|Full|20 倍 BF16|20 倍 4 位|20 倍短查询加差异|32 倍 4 位|",
            "|---|---:|---:|---:|---:|---:|"]
    for group in docs:
        d={r["arm"]:r["score"] for r in group}
        lines.append("|"+group[0]["id"]+"|"+"|".join(f"{100*d[k]:.2f}" for k in KEYS)+"|")
    return lines+[""]


def main(rebuild=False):
    manifest=json.loads((OUT/"pilot.json").read_text())
    sig,version=ev.revision(),bank.revision()
    jobs=cpu_prefix.cases(0)
    require(manifest["algorithm"]==sig and manifest["bank"]==version and manifest["arms"]==ev.ALL
            and manifest["subjects"]==[r["id"] for r in jobs] and manifest["models"]==list(bank.MODELS),"manifest")
    summary=[]
    paired=[]
    checked=0
    subjects=[]
    issues=[]
    words=[]
    text=[]
    for m in bank.MODELS:
        docs=[]
        metas=[]
        tok=None
        for subject in jobs:
            if not ev.artifact(m,subject,"jsonl").is_file():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(m),local_files_only=True)
            try:
                batch,meta=verify(m,subject,tok,sig,version,rebuild)
                if subject["task"]=="cwe":
                    for d in batch:
                        w=word_labels(subject,d["pred"])
                        words.append(dict(model=m,id=subject["id"],arm=d["arm"],score=d["score"],
                             numbered=w["numbered"],repeats=w.get("repeat"),repeated_correct=w.get("repeated_target"),
                             matched=w["matched_current"],demo=w["matched_demo"]))
                docs.append(batch)
                metas.append(meta)
                checked+=len(batch)
                subjects.append(meta)
            except Exception as ex:issues.append([m,subject["id"],repr(ex)])
        rows,pairs=aggregate(m,docs)
        summary+=rows
        paired+=pairs
        text+=panel(m,docs,metas,rows,pairs)
    lines=["# 独立 CPU 验证 · 查询与位置分配","",
           f"已核对 {checked}/546 条生成，{len(issues)} 个异常。仅开发区组 327，每任务一篇。"
           "未覆盖全部任务时，当前均值不能作为 13 项宏平均。题量不足以证明领先。","",
           "replay 使用 KVzip+，learned 使用恢复查询，plain 是同长普通提示，unique 衡量键差异。"
           "bare 无恢复位置。其余压缩分支均含 8 个恢复位置。主比较固定原重放方法，改变同预算的存储精度。"
           "表中位置按原 BF16 历史总槽数归一化。输出区和临时工作区单列讨论。","",
           "[实验协议](../../docs/cpu_replay.md) · [方法表](methods.csv) · [差值](comparisons.csv) · "
           "[词频错误](cwe.csv) · [计算日志](contexts.csv) · [核验](audit.json)",""]+text
    if issues:lines+=["## 异常","",str(issues)]
    record=dict(signature=sig,records=checked,contexts=len(subjects),issues=issues,
                complete=checked==546 and not issues,rebuilt=bool(rebuild))
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"audit.json",json.dumps(record,indent=2)+"\n")
    if rebuild:put(OUT/"rebuild_audit.json",json.dumps(record,indent=2)+"\n")
    for title,arr in (("methods",summary),("comparisons",paired),("contexts",subjects),("cwe",words)):
        put(OUT/(title+".csv"),csv_text(arr))
    print("CPU probe",checked,"/546",issues[:2])
    if issues:raise ValueError("unverified CPU outcomes")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--rebuild",action="store_true")
    main(args.parse_args().rebuild)

