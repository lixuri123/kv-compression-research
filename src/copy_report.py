"""Check actual bytes, predicted tokens and readout-related positional changes."""
import argparse
import hashlib
from collections import defaultdict
from statistics import mean
import json
import numpy as np
from safetensors.torch import safe_open
from transformers import AutoTokenizer
from audit_masks import ARCH,require
from paired import paired
from packed import template,pack_context,local_model
from pilot_report import put,csv_text
from grade import score
from needle_audit import locate
from strict_readout import key_bindings,rescore
import copy_trial as t

OUT=t.OUT


def metrics(bits,left,right):
    start=left//8
    a=np.unpackbits(bits[...,start:(right+7)//8],axis=-1,bitorder="little")
    block=a[...,left-8*start:right-8*start]
    require(block.shape[-1]==right-left>0,"range")
    return float(block.mean()),int(block.sum((0,1)).min()),int(block.all(2).sum())


def audit(name,row,init,tok,rebuild):
    l,h=ARCH[name];lh=l*h
    prefix,_=template(tok);doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    data,meta=t.bank.read(name,row,prefix,doc)
    terms=t.rules.weights(data["nll"],doc,len(prefix))
    with safe_open(str(t.bank.bank.path(name,row)),framework="pt",device="cpu") as f:
        ref=f.metadata()
        require(ref["digest"]==meta["source"] and ref["signature"]==t.bank.bank.revision(),"base")
        raw=f.get_tensor("kvzip").numpy()
    with np.load(t.dest(name,row,"masks"),allow_pickle=False) as f:
        masks=f["masks"];elapsed=f["elapsed"]
        require(f["arms"].tolist()==list(t.ARMS[1:]) and int(f["n"])==n and
            json.loads(str(f["meta"]))==meta,"wrong metadata")
    require(masks.shape==(len(t.ARMS)-1,l,h,(n+7)//8) and np.isfinite(elapsed).all() and (elapsed>0).all(),"files")
    v=[json.loads(s) for s in t.dest(name,row).read_text().splitlines()]
    require([q["arm"] for q in v]==list(t.ARMS),"arm labels")
    if rebuild:
        (states,rawstats,other),_=t.prepare(name,row,prefix,doc)
        require(np.array_equal(other,masks) and all(all(o[k]==z for k,z in info.items())
            for info,o in zip(rawstats,v,strict=True)),"byte reconstruction")
        del states,other
    old="anchors" if row["id"].endswith("-327") else "anchor_repeat"
    refpath=OUT.parent/old/"raw"/(name+"_"+row["id"]+".jsonl")
    comp={}
    if refpath.exists():
        ctrl={z["label"]:z for z in map(json.loads,refpath.read_text().splitlines())}
        comp={"full":ctrl["full"],"128.ls.base":ctrl["128.both4"],"128.norm.base":ctrl["128.norm"],
              "128.dual.base":ctrl["128.dual"]}
    targets=[]
    if row["task"].startswith("niah_"):
        p,off,_,targets=locate(row,name)
        require(p==n and off==len(prefix),"needle source")
    pairs=key_bindings(row)
    details=[];support=[];base={};registered={}
    for j,x in enumerate(v):
        arm=x["arm"]
        require((x["id"],x["model"],x["n"],x["version"],x["split"],x["task"],x["source"])==
                   (row["id"],name,n,init["version"],"dev",row["task"],meta["source"]),"alignment")
        require(0<=x["gap"]<.002 and 0<len(x["tokens"])<=row["max_new"] and
                tok.decode(x["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)==x["pred"]
                and score(row,x["pred"])==x["score"],"scores")
        changed=None
        if arm in comp:
            z=comp[arm]
            require(x["sha"]==z["sha"] and (x["payload"],x["slots"])==(z["size"],z["slots"]),"preexisting bytes")
            changed=int(x["score"]!=z["score"])
        info={k:x[k] for k in ("model","id","task","arm","n","slots","payload","limit","stopped","score","swapped")}
        info.update(strict=rescore(row,x["pred"],pairs)["careful"],tokens=len(x["tokens"]),overlap_diff=changed,
            position=x["slots"]/(n*lh),storage=x["payload"]/(n*lh*512),swap_fraction=0.)
        if j==0:
            require(x["slots"]==lh*n and x["payload"]==x["limit"]==512*lh*n and not x["sha"],"full")
        else:
            b,method,mode=arm.split(".")
            limit=min(lh*n*512//int(b),round(n/int(b))*lh*512)
            overhead=64+lh*(4+512+12*132)
            size=(limit-overhead)//68
            require((limit,overhead+68*size,size+12*lh)==(x["limit"],x["payload"],x["slots"])
                    and len(bytes.fromhex(x["sha"]))==32,"bytes")
            bits=masks[j-1]
            a=np.unpackbits(bits,axis=-1,bitorder="little")
            mask=a[...,:n].astype(bool)
            require(not a[...,n:].any() and int(mask.sum())==size+4*lh and mask[...,:4].all(),"sinks")
            if (b,mode) in registered:require(np.array_equal(bits,registered[b,mode]),"unequal positions")
            else:
                y=raw*terms[mode].numpy()
                y[...,:4]=np.inf
                require(y[mask].min()>=y[~mask].max(),"ranking")
                registered[b,mode]=bits
            if mode=="base":base[b]=mask
            require(x["swapped"]==int((mask&~base[b]).sum()),"swap")
            info["swap_fraction"]=x["swapped"]/size
            for p,(_,ans,s) in enumerate(targets):
                cov,low,heads=metrics(bits,*s["value"])
                check=terms[mode][slice(*s["value"])]
                support.append(dict(model=name,id=row["id"],task=row["task"],target=p,arm=arm,
                   hit=int(ans.lower() in x["pred"].lower()),coverage=cov,minimum=low,complete_heads=heads,
                   boost=float(check.mean())))
        details.append(info)
    profile=dict(model=name,id=row["id"],wall=float(meta["elapsed"]),replay_diff=float(meta["relative"]),
             overlap=float(meta["match"]),prefix_kv=float(data["delta"].max()),
             prep=float(elapsed[0]),decode=float(elapsed[1]),causal=float(data["nll"][0,len(prefix):].mean()),
             reread=float(data["nll"][1,len(prefix):].mean()),boost=float(terms["gain"][len(prefix):].mean()))
    return details,support,profile


def view(name,rows,support):
    grid=defaultdict(dict);spans=defaultdict(lambda:defaultdict(list))
    for z in rows:grid[z["arm"]][z["id"]]=z
    for z in support:spans[z["arm"]][z["id"]].append(z)
    lines=[];out=[];contrasts=[];ci={}
    if not grid:return ["还没有完整区组。",""],out,contrasts,ci
    keep=sorted(grid["full"])
    require(all(sorted(v)==keep for v in grid.values()),"paired")
    n=len(keep)
    lines += [f"按完整区组的 {n} 道题计算。覆盖率先在同一问题内平均目标，每篇等权。","",
         "|方案|主评分|较严格|存储 %|替换行 %|目标值覆盖 %|最少副本均值|相对同倍率 peak 基线 pp|升 / 降|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,series in grid.items():
        def avg(k):return mean(z[k] for z in series.values())
        def target(k):
            if arm=="full":return 1 if k=="coverage" else ARCH[name][0]*ARCH[name][1]
            return mean(mean(w[k] for w in hits) for hits in spans[arm].values())
        ref=arm.split(".")[0]+".peak.base" if arm!="full" else arm
        delta=[series[k]["score"]-grid[ref][k]["score"] for k in keep]
        item=dict(model=name,n=n,arm=arm,score=100*avg("score"),strict=100*avg("strict"),
              storage=100*avg("storage"),position=100*avg("position"),swap=100*avg("swap_fraction"),
              coverage=100*target("coverage"),minimum=target("minimum"),delta=100*mean(delta),
              up=sum(d>0 for d in delta),down=sum(d<0 for d in delta))
        out.append(item)
        lines.append("|{arm}|{score:.2f}|{strict:.2f}|{storage:.4f}|{swap:.2f}|{coverage:.2f}|{minimum:.1f}|"
            "{delta:+.2f}|{up} / {down}|".format(**item))
    if n==26:
        lines+=["","|主比较|最强其他方法|差 pp|任务内 95%|区组 95%|","|---|---|---:|---:|---:|"]
    scores={arm:{k:d["score"] for k,d in s.items()} for arm,s in grid.items()}
    for arm in t.rules.PRIMARY:
        others={key:s for key,s in scores.items() if key!=arm and key.startswith(arm.split(".")[0]+".")}
        if n==26:
            ci[arm]=paired(scores["full"],scores[arm],others)
            diag=ci[arm]["against_best"]
            lines.append(f"|{arm}|{ci[arm]['best']}|{diag['gain_pp']:+.2f}|"
                  +"[%+.2f, %+.2f]|[%+.2f, %+.2f]|"%tuple(diag["strata_ci"]+diag["block_ci"]))
        for label,y in others.items():
            for block in sorted({k[-3:] for k in keep})+["all"]:
                d=[100*(scores[arm][k]-y[k]) for k in keep if block=="all" or k[-3:]==block]
                contrasts.append(dict(model=name,block=block,n=len(d),candidate=arm,reference=label,
                    delta=mean(d),up=sum(x>0 for x in d),down=sum(x<0 for x in d)))
    return lines+[""],out,contrasts,ci


def report(rebuild=False):
    init=t.freeze()
    details=[];profiles=[];spans=[];summary=[];diff=[];checks={};issues=[]
    lines=["# 初读与重放的概率差能改进压缩吗","",
       "这里的所有主分数均用实际自由生成，已知目标仅用于事后核对保留位置。"
       "先记录 KVzip+ 原始分数和前缀，再验证两组同样字节的重排。"
       "每个模型共 26 个开发题，13 个任务，每题 23 路。仅两个序号，5,000 次配对重抽样区间只描述开发集。"
       "重新选择最强同预算对照。","",
       "[方案](../../docs/copy_cpu.md) · [核验](audit.json) · [逐题](details.csv) · [分差](comparisons.csv) · "
       "[区间](intervals.json) · [目标](spans.csv) · [构建](construction.csv)",""]
    for name in t.MODELS:
        tok=None
        used=[];targets=[]
        for block in t.bank.BLOCKS:
            docs=[];values=[];ss=[]
            for row in t.bank.subjects([block]):
                if not t.dest(name,row).exists():continue
                if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
                try:
                    obs,s,prof=audit(name,row,init,tok,rebuild)
                    docs.append(row["id"]);values+=obs;ss+=s
                    profiles.append(prof);details+=obs;spans+=s
                except Exception as ex:issues.append((name,row["id"],repr(ex)))
            if len(docs)==13:
                used+=values;targets+=ss
        introduction,stats,delta,ci=view(name,used,targets)
        lines += [f"## {name} · {len(used)//len(t.ARMS)} 题",""]+introduction
        summary+=stats;diff+=delta;checks[name]=ci
    info=dict(records=len(details),expected=init["expected"],issues=issues,complete=not issues and
         len(details)==init["expected"],overlap=sum(d["overlap_diff"] is not None for d in details),
         overlap_diff=sum(d["overlap_diff"] or 0 for d in details),rebuilt=rebuild)
    for key,data in (("methods",summary),("comparisons",diff),("construction",profiles),("details",details),("spans",spans)):
        put(OUT/(key+".csv"),csv_text(data))
    put(OUT/"intervals.json",json.dumps(checks,indent=2,allow_nan=False)+"\n")
    put(OUT/"audit.json",json.dumps(info,indent=2)+"\n")
    put(OUT/"report.md","\n".join(lines)+"\n")
    print(info)
    if issues:raise ValueError("copy diagnostic")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rebuild",action="store_true")
    report(ap.parse_args().rebuild)

