"""Audit store geometry and linkage to the same 39-document FP32 reproduction."""
from collections import defaultdict
from statistics import mean
import argparse
import json
import numpy as np
import torch
from safetensors.torch import safe_open
from transformers import AutoTokenizer

import anchor_repeat as a
from anchor_report import budget
from pilot_report import read,put,csv_text
from audit_masks import ARCH,require
from packed import local_model,template,pack_context
from rank_store import digest
from paired import paired
from grade import score


def scoremaps(name,row,source,ver,n):
    with safe_open(str(a.bank.path(name,row)),framework="pt",device="cpu") as bank:
        meta=bank.metadata()
        require((meta["signature"],meta["digest"],meta["model"],meta["split"],meta["id"])==
                (ver["source"],source,name,"dev",row["id"]),"origin")
        x=bank.get_tensor("kvzip")
    require(x.shape==(*ARCH[name],n) and x.isfinite().all(),"map shape")
    eps=torch.rand(x.shape,generator=torch.Generator().manual_seed(601944))*2-1
    maps={"main":x.numpy().copy(),"noise_a":(x*(1+eps*ver["jitter"])).numpy(),
          "noise_b":(x*(1-eps*ver["jitter"])).numpy()}
    for y in maps.values():y[...,:4]=np.inf
    return maps


def audit(name,row,tok,ver,rebuild=False):
    data=read(a.dest(name,row))
    require([z["label"] for z in data]==a.ARMS,"actions")
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    source=digest(name,prefix,doc)
    l,h=ARCH[name]
    lh=l*h
    with np.load(a.dest(name,row,"masks"),allow_pickle=False) as archive:
        require(int(archive["n"])==n and archive["labels"].tolist()==a.ARMS[1:],"mask labels")
        bits=archive["masks"]
    masks=np.unpackbits(bits,axis=-1,bitorder="little").astype(bool)
    require(masks.shape==(len(a.ARMS)-1,l,h,8*((n+7)//8)) and not masks[...,n:].any(),"mask geometry")
    masks=masks[...,:n]
    maps=scoremaps(name,row,source,ver,n)
    if rebuild:
        x,_=a.bank.read(name,row,prefix,doc)
        states,expected,raw=a.prepare(x)
        require(np.array_equal(bits,raw),"recomputed masks")
        require(all(all(u[k]==v for k,v in z.items()) for u,z in zip(data,expected,strict=True)),"byte hashes")
        del x,states
    branches={arm.name:arm for arm in a.pilot.ARMS}
    by_size={}
    values={}
    for i,item in enumerate(data):
        label=item["label"]
        require((item["id"],item["version"],item["digest"],item["n"],item["model"],item["split"],item["task"])==
              (row["id"],ver["version"],source,n,name,"dev",row["task"]),"mixed runs")
        require(0<=item["gap"]<.002 and 0<len(item["tokens"])<=row["max_new"] and
                item["pred"]==tok.decode(item["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                and score(row,item["pred"])==item["score"],"text or score")
        item["changed_slots"]=0.
        values[label]=item
        if not i:
            require(item["slots"]==n*lh and item["size"]==item["limit"]==n*lh*512,"uncompressed")
            continue
        f,kind=label.split(".")
        arm=branches[kind] if kind in branches else branches["both4"]
        cap,fixed,rate,num=budget(n,lh,int(f),arm.policy)
        if arm.restrict:num=budget(n,lh,int(f),branches["exact22"].policy)[-1]
        require((item["slots"],item["limit"],item["fixed"],item["size"])==
                (num+lh*(4+arm.policy.tail),cap,fixed,fixed+rate*num) and item["size"]<=cap
                and len(bytes.fromhex(item["sha"]))==32,"accounting")
        key=kind if kind.startswith("noise_") else "main"
        code=(key,num)
        m=masks[i-1]
        if code in by_size:require(np.array_equal(by_size[code],m),"slot identity")
        else:
            require(m.sum()==num+4*lh and m[...,:4].all(),"sinks or count")
            require(maps[key][m].min()>=maps[key][~m].max(),"selection")
            by_size[code]=m
        if key!="main":
            item["changed_slots"]=float((m&~by_size["main",num]).sum())/num
    cross=[]
    if a.rep.path(name,row).is_file():
        ref={z["arm"]:z for z in read(a.rep.path(name,row))}
        with np.load(a.rep.path(name,row,"masks"),allow_pickle=False) as archive:
            for k,j in (("full","full"),("64.exact22","64.v22"),("64.exact32","64.v32")):
                prev=ref[j];v=values[k]
                require((prev["source"],prev["revision"],prev["payload"],prev["slots"])==
                        (source,a.rep.revision(),v["size"],v["slots"]),"cross-panel identity")
                if k!="full":
                    require(np.array_equal(bits[a.ARMS.index(k)-1],archive["masks"][archive["arms"].tolist().index(j)]),
                            "independent encoder mismatch")
                cross.append(dict(model=name,id=row["id"],arm=k,original=j,
                         same=int(prev["tokens"]==v["tokens"]),diff=100*(v["score"]-prev["score"])))
    return values,cross


def tables(name,obs):
    groups=defaultdict(list)
    for k in sorted(obs):groups[k.rsplit("-",1)[-1]].append(k)
    ids=[k for g in groups.values() if len(g)==13 for k in g]
    if not ids:return [],[],[],{},[]
    scores={m:{k:obs[k][m]["score"] for k in ids} for m in a.ARMS}
    metrics=[];delta=[];outcomes={};individual=[];taskrows=[]
    for tag,points in scores.items():
        actual=[obs[k][tag] for k in ids]
        metrics.append(dict(model=name,n=len(ids),arm=tag,score=100*mean(points.values()),
                fixed=100*mean(x["fixed"]/x["limit"] for x in actual),
                slots=100*mean(obs[k][tag]["slots"]/obs[k]["full"]["slots"] for k in ids),
                bytes=100*mean(obs[k][tag]["size"]/obs[k]["full"]["size"] for k in ids),
                full_lost=sum(scores["full"][k]==1 and points[k]<1 for k in ids),
                full_gained=sum(scores["full"][k]<1 and points[k]==1 for k in ids),
                swap=100*mean(z["changed_slots"] for z in actual),truncated=sum(not z["stopped"] for z in actual)))
        for k in ids:
            z=obs[k][tag]
            individual.append({v:z[v] for v in ("model","id","task","label","slots","score","size",
                                                  "fixed","limit","changed_slots","n","gap","stopped")})
        for task in sorted({r["task"] for r in actual}):
            chosen=[r["score"] for r in actual if r["task"]==task]
            taskrows.append(dict(model=name,arm=tag,task=task,n=len(chosen),score=100*mean(chosen)))
    for x,y in a.PRIMARY+a.OTHER:
        diffs={k:100*(scores[x][k]-scores[y][k]) for k in ids}
        block={tag:mean(diffs[k] for k in g) for tag,g in groups.items() if len(g)==13}
        delta.append(dict(model=name,n=len(ids),a=x,b=y,delta=mean(diffs.values()),up=sum(v>0 for v in diffs.values()),
                   down=sum(v<0 for v in diffs.values()),changed=sum(obs[k][x]["tokens"]!=obs[k][y]["tokens"] for k in ids),
                   by_block=json.dumps(block),primary=int((x,y) in a.PRIMARY)))
    if len(ids)==39:
        for f in a.pilot.BUDGET:
            for v in ("both4","dual"):
                target=f"{f}.{v}"
                alternatives={m:t for m,t in scores.items() if m.startswith(f"{f}.") and m!=target}
                outcomes[target]=paired(scores["full"],scores[target],alternatives)
    return metrics,delta,individual,outcomes,taskrows


def show(name,n,results,cross):
    stats,delta,rows,report,tasks=results
    lines=[f"## {name} · {n}/39 篇",""]
    if cross:
        lines+=[f"与原复算逐个比对 {len(cross)} 个重复对照。"
                f"完整输出 token 有 {sum(not c['same'] for c in cross)} 个不同，"
                f"评分不同 {sum(c['diff']!=0 for c in cross)} 个。",""]
    if not stats:return lines+["尚无完整区组。",""]
    lines += [f"以下共 {stats[0]['n']} 道，按任务等权。","",
              "|方案|得分 %|历史存储 %|保留位置 %|固定开销占预算 %|丢满分 / 新满分|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in stats:
        lines.append("|{arm}|{score:.2f}|{bytes:.4f}|{slots:.2f}|{fixed:.1f}|{full_lost} / {full_gained}|".format(**r))
    lines+=["","|候选|对照|差 pp|改善 / 退步|完整输出变动|任务内重抽 95%|按区组重抽 95%|",
            "|---|---|---:|---:|---:|---:|---:|"]
    for r in delta:
        x,y=r["a"],r["b"]
        if not (r["primary"] or x.endswith(("same","dual")) or y.endswith(("same","both2"))):continue
        d=report.get(x,{}).get("pairwise",{}).get(y,{})
        def ci(k):return "[%.2f, %.2f]"%tuple(d[k]) if k in d else "—"
        lines.append(f"|{x}|{y}|{r['delta']:+.2f}|{r['up']} / {r['down']}|{r['changed']}|{ci('strata_ci')}|{ci('block_ci')}|")
    if report:
        lines+=["","|候选|最强同预算对照|差 pp|重取最强后的任务内区间|重取最强后的区组区间|","|---|---|---:|---:|---:|"]
        for target,s in report.items():
            v=s["against_best"]
            lines.append(f"|{target}|{s['best']}|{v['gain_pp']:+.2f}|"+"[%.2f, %.2f]|[%.2f, %.2f]|"%tuple(
                    v["strata_ci"]+v["block_ci"]))
    return lines+[""]


def report(rebuild=False):
    init=a.seal()
    issues=[];panels=[];count=0
    sheets=dict(methods=[],differences=[],details=[],tasks=[],overlap=[])
    intervals={}
    for name in a.bank.MODELS:
        obs={};cross=[];tok=None
        for row in a.rep.jobs():
            if not a.dest(name,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:
                data,links=audit(name,row,tok,init,rebuild)
                obs[row["id"]]=data
                count+=len(data);cross+=links
            except Exception as e:issues.append((name,row["id"],repr(e)))
        results=tables(name,obs)
        for k,arr in zip(["methods","differences","details","tasks","overlap"],[*results[:3],results[4],cross],strict=True):
            sheets[k]+=arr
        intervals[name]=results[3]
        panels+=show(name,len(obs),results,cross)
    status=dict(version=init["version"],records=count,expected=init["expected"],issues=issues,rebuilt=rebuild,
                       overlap=len(sheets["overlap"]),complete=count==init["expected"] and not issues and len(sheets["overlap"])==234)
    front=["# 固定位置精度与覆盖增益复核","",
           f"已核验 {count}/{init['expected']} 份开发生成。覆盖 39 题时，每个模型单独做 5000 次配对重抽样。"
           "3 个区组只能初步估计方向。只显示完整的 13 题区组。固定 4 位后不补充正文的 same 是刻意留空的机制对照。"
           "丢满分和新满分相对未压缩缓存统计。","","[方案](../../docs/anchor_repeat.md) · [审核](audit.json) · "
           "[逐条](details.csv) · [分任务](tasks.csv) · [分差](differences.csv) · [重复对照](overlap.csv) · [区间](intervals.json)",""]
    if issues:panels+=[str(issues)]
    for k,values in sheets.items():put(a.OUT/(k+".csv"),csv_text(values))
    put(a.OUT/"report.md","\n".join(front+panels)+"\n")
    for file,obj in (("audit",status),("intervals",intervals)):
        put(a.OUT/(file+".json"),json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(status)
    if issues:raise ValueError("audit")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rebuild",action="store_true")
    report(ap.parse_args().rebuild)
