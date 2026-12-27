"""Independent storage audit and matched comparisons for sealed studies."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import json
from statistics import mean

import numpy as np

import grade
from audit_masks import ARCH, CORE, EXTRA, require
from devpanel import ROOT, MODEL
from paired import paired
from pilot_report import put, read
import study_plan as plan
from overlap import decide

BASE=(*CORE,*EXTRA)
REPLAY={"kvzip.raw.bf16":"restore","attic.raw.bf16":"restore_attic"}
PREFIX={MODEL:3,plan.SECOND:30}


def baseline(model,row):
    entries={}
    for f in plan.sources(model,row):
        for r in read(ROOT/"results"/"raw"/(f.stem+".jsonl")):
            if r["arm"]!="base" or r["keep"] not in (1.,.05):continue
            require((r["id"],r["task"],r["split"],r["model"])==
                    (row["id"],row["task"],row["split"],model),"unpaired original")
            require(grade.score(row,r["pred"])==r["score"],"reference grading")
            require(r['method'] not in entries,"duplicate reference")
            entries[r["method"]]=r
    require(set(entries)=={"full",*BASE},"incomplete controls")
    return entries


def payload_bytes(geometry,extra,store):
    # Recompute from field widths rather than trusting the encoder's byte counter.
    from compact_plan import QUANTIZERS
    layers,heads,n=geometry
    pieces=layers*heads
    cap=round(.05*n)*pieces*512
    if store=="bf16":
        return cap,cap//512,cap
    cap=min(cap,n*pieces*512//20)
    spec=QUANTIZERS[store]
    overhead=64+pieces*(4+512*(4+extra+int(spec.center)))
    stride=(spec.k+spec.v)*16+32
    count=min((cap-overhead)//stride,pieces*(n-4))
    return cap,pieces*(extra+4)+count,overhead+count*stride


def verify(p,model,row,path):
    arms=read(path)
    controls=baseline(model,row)
    n=controls["full"]["n_ctx"]
    l,h=ARCH[model]
    x=p["restore"]
    require([r["method"] for r in arms]==p["arms"],"wrong trial arms")
    maskfile=path.parent.parent/"masks"/(path.stem+".npz")
    with np.load(maskfile,allow_pickle=False) as buf:
        packed=buf["masks"]
        require((int(buf["n"]),int(buf["extra"]))==(n,x) and buf["fields"].tolist()==p["arms"],"mask labels")
    require(packed.dtype==np.uint8 and packed.shape==(len(arms),l,h,(n+7)//8),"invalid mask geometry")
    for source in plan.sources(model,row):
        with np.load(source,allow_pickle=False) as data:
            require(str(data["digest"])==arms[0]["context_hash"],"changed context")
    all_scores={s:e["score"] for s,e in controls.items()}
    repeat={}
    by_batch=defaultdict(list)
    for i,r in enumerate(arms):
        name=r["method"]
        store=name.split(".")[-1]
        require((r["manifest"],r["study"],r["mask_file"],r["mask_index"])==(
                p["sha256"],p["label"],str(maskfile.relative_to(ROOT)),i),"unsealed trial")
        require((r["id"],r["task"],r["model"],r["split"],r["n_ctx"],r["extra"],r["position"],r["store"])==
                (row["id"],row["task"],model,p["split"],n,x,n+x,store),"unexpected inputs")
        require(r["context_hash"]==arms[0]["context_hash"],"context hash mismatch")
        cap,slots,size=payload_bytes((l,h,n),x,store)
        require(controls["restore"]["kv_bytes"]>=cap==r["cap"] and slots==r["slots"]
                and size==r["payload_bytes"] and size<=cap,"budget")
        if store!="bf16":require(size*20<=l*h*n*512,"not a 20x compression")
        mask=np.unpackbits(packed[i],axis=-1,bitorder="little")
        require(mask[...,:4].all() and not mask[...,n:].any() and int(mask.sum())+l*h*x==slots,"source slots")
        require(r["score"]==grade.score(row,r["pred"]) and 1<=r["n_gen"]<=row["max_new"],"invalid output")
        if row["id"]==p["ids"][0] and store!="bf16":require(len(r["check"])==64,"no physical roundtrip")
        if name.split('.')[1] in ("switch","reverse"):
            def origin(s):
                at=p["arms"].index(s+".raw."+store)
                return np.unpackbits(packed[at],axis=-1,bitorder="little",count=n).astype(bool)
            k,a=origin("kvzip"),origin("attic")
            gate=decide(k,a,PREFIX[model])
            use=gate.use_attic==(".switch." in name)
            require(np.array_equal(mask[...,:n],a if use else k),"wrong overlap route")
        if name in REPLAY:
            ref=controls[REPLAY[name]]
            with np.load(ROOT/ref["mask_file"],allow_pickle=False) as b:
                before=np.unpackbits(b["masks"][ref["mask_index"]],axis=-1,bitorder="little")
            require(np.array_equal(before[...,:n],mask[...,:n]) and before[...,n:n+x].all(),"replay mask mismatch")
            repeat[name]=dict(text=ref["pred"]==r["pred"],score=ref["score"]==r["score"])
        all_scores[name]=r["score"]
        by_batch[store=="bf16"].append(r)
    for branch in by_batch.values():
        room=sum(v["slots"] for v in branch)*512
        for r in branch:
            require(r["workspace_bytes"]==room and r["workspace_reserve"]>=room and
                    r["batch"]==len(branch),"decode workspace")
    return all_scores,repeat


def subset(data,exclude=()):
    return {k:v for k,v in data.items() if k.rsplit("-",1)[1] not in exclude}


def judge(data,method,peers):
    def vals(name):return {i:v[name] for i,v in data.items()}
    a=paired(vals("full"),vals(method),{k:vals(k) for k in BASE})
    store=method.split(".")[-1]
    fixed=[x for x in peers if x.endswith(".raw."+store) and x!=method]
    a["same_storage"]=paired(vals("full"),vals(method),{k:vals(k) for k in fixed}) if fixed else None
    a["is_original_selector"]=method in {"attic.raw."+store,"kvzip.raw."+store,"kvgrad.raw."+store}
    return a


def ranked(data,arms):
    count=Counter(k.rsplit("-",1)[-1] for k in data)
    complete={i:r for i,r in data.items() if count[i.rsplit("-",1)[-1]]==13}
    if not complete:return {}
    names=("full",*BASE,*arms)
    ref=max(BASE,key=lambda m:sum(r[m] for r in complete.values()))
    result={}
    for m in names:
        changes=[v[m]-v[ref] for v in complete.values()]
        result[m]=dict(mean=100*mean(v[m] for v in complete.values()),gain=100*mean(changes),
                       positive=sum(x>0 for x in changes),negative=sum(x<0 for x in changes))
    return dict(documents=len(complete),ref=ref,results=result)


def headline(metric):
    v=metric["against_best"]
    a,b=v["strata_ci"]
    c,d=v["block_ci"]
    return (f"相对最强对照 {metric['best']} 的差为 {v['gain_pp']:+.2f} 个百分点，"
            f"分任务 95% 区间 [{a:+.2f}, {b:+.2f}]，同序号区组区间 [{c:+.2f}, {d:+.2f}]。")


def report(label):
    out=plan.location(label)
    p=plan.load(label)
    observed={m:{} for m in p["models"]}
    issues=[]
    replay=defaultdict(list)
    good=0
    subjects=plan.docs(p["phase"])
    expected={plan.key(m,row) for m in p["models"] for row in subjects.values()}
    for file in sorted((out/"raw").glob("*.jsonl")):
        try:
            require(file.stem in expected,"unexpected subject")
            model,idx=file.stem.split("_",1)
            result,repeat=verify(p,model,subjects[idx],file)
            observed[model][idx]=result
            for k,r in repeat.items():replay[model+" "+k].append(r)
            good+=len(p["arms"])
        except Exception as e:
            issues.append([file.name,repr(e)])
    complete=good==p["planned_records"] and not issues and not list((out/"error").glob("*.txt"))
    reveal=p['phase']!='confirm' or complete
    stats=dict(verified=good,expected=p["planned_records"],issues=issues,complete=complete,
               label=label,manifest=p["sha256"],reveal=reveal,models={})
    lines=[f"# 预先登记的实验 {label}","",p["note"],"",
           f"已核验 {good}/{p['planned_records']} 条，异常 {len(issues)} 条。[固定配置和代码摘要](manifest.json) · [逐项统计](stats.json)","",
           "仅用 13 个子任务均已完成的整组。各百分比分数为宏均分，增减按同题对照计算。"
           "原始 BF16 基线和低比特缓存分别评价。低比特方法需另行与同一量化方案的原始选择器比较。",""]
    if not reveal: lines.append("所有候选和两个模型尚未共同完成核验，确认集分数暂时隐藏。")
    if reveal:
        if p["phase"]=="confirm":
            import public_matrix
            published=public_matrix.load()
        stats["replay"]={k:dict(count=len(s),same_text=sum(v["text"] for v in s),
                               same_score=sum(v["score"] for v in s)) for k,s in replay.items()}
        for model,scores in observed.items():
            lines.extend([f"## {model}",""])
            rank=ranked(scores,p['arms'])
            stats["models"][model]=rank
            if not rank:continue
            lines.extend([f"配对 {rank['documents']} 题，原始 5% BF16 最高对照 {rank['ref']}。","",
                          "|方法|分数 %|差值 pp|增 / 减|","|---|---:|---:|---:|"])
            for name,r in rank["results"].items():
                lines.append(f"|{name}|{r['mean']:.2f}|{r['gain']:+.2f}|{r['positive']} / {r['negative']}|")
            lines.append("")
            for name in p["primary"] if complete else ():
                comp=judge(scores,name,p['arms'])
                rank.setdefault("primary",{})[name]=comp
                lines.extend([f"### {name}","",headline(comp),""])
                if comp["same_storage"]:
                    lines.extend(["同量化或同批次复测时，"+headline(comp["same_storage"]),""])
                if comp["is_original_selector"] and not name.endswith(".bf16"):
                    lines.extend(["此方法沿用原有选择器，不能将效果归结为选择算法的创新。",""])
                if p["sensitivity_exclude"]:
                    comp["sensitivity"]=judge(subset(scores,p["sensitivity_exclude"]),name,p["arms"])
                    lines.extend(["去掉预先指定的第 190 组后，"+headline(comp["sensitivity"]),""])
                if p["phase"]=="confirm":
                    comp["public"]=public_matrix.compare(published,model,scores,{k:r[name] for k,r in scores.items()})
                    lines.extend(["同题公开 6.25% 基线仅供参照。"+headline(comp["public"]),""])
    put(out/"stats.json",json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    put(out/"report.md","\n".join(lines)+"\n")
    if complete:
        put(out/"COMPLETE",p["sha256"]+"\n")
        if p["phase"]=="confirm":
            put(ROOT/"results"/"confirmation"/"VISIBLE",label+" "+p["sha256"]+"\n")
    print(label,"audited",good,"/",p["planned_records"],"issues",issues[:3],flush=True)
    if issues:raise ValueError("study audit failed")
    return stats


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label",nargs="*")
    args=cli.parse_args()
    for label in args.label or [p["label"] for p in plan.sealed()]:
        report(label)
