"""Independent replay of slot counts, byte images and scoring."""
import json
from statistics import mean
from hashlib import sha256
import argparse
import torch
import numpy as np
from safetensors.torch import safe_open
from transformers import AutoTokenizer
from packed import template,pack_context,local_model
from pilot_report import read,put,csv_text
from audit_masks import require,ARCH
from rank_store import digest
import fit_trial as trial
from fit_trial import OUT,ARMS,MODELS,methods,fb
from grade import score


def verify(name,row,tok,ver,rebuild=False):
    entries=read(trial.dest(name,row))
    require([k["arm"] for k in entries]==list(ARMS),"arms")
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    l,h=ARCH[name]
    lh=l*h
    parent=digest(name,prefix,doc)
    with safe_open(str(fb.path(name,row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        maps={k:f.get_tensor(k) for k in fb.moments.FIELDS}
    require(meta["version"]==fb.signature() and float(meta["delta"])<.002 and
            float(meta["match"])>=.998 and float(meta["tail"])<.003 and
            float(meta["changed"])>.01 and meta["digest"]==parent,"preparation")
    with np.load(trial.dest(name,row,"diagnostics"),allow_pickle=False) as archive:
        require(json.loads(str(archive["meta"]))==meta and archive["tags"].tolist()==list(ARMS[1:]),"tags")
        data=archive["masks"]
        obs=archive["observed"].tolist()
        stats=archive["stats"]
    require(stats.shape==(16,lh,3) and np.isfinite(stats).all() and stats.min()>=0 and
            obs==[f"{b}.code.{m}" for b in (64,128) for m in methods.SAME],"diagnostics")
    require(data.shape==(len(ARMS)-1,l,h,(n+7)//8),"shape")
    if rebuild:
        db,_=fb.read(name,row,prefix,doc)
        states,values,masks=methods.prepare(db)
        require(np.array_equal(masks,data) and all(u["sha"]==v["sha"] for u,v in
                 zip(values,entries,strict=True)),"regeneration")
        del states,db,values,masks
    seen={}
    additional=[]
    for i,u in enumerate(entries):
        require((u["model"],u["task"],u["split"],u["id"],u["source"],u["version"],u["n"])==
                (name,row["task"],"dev",row["id"],parent,ver,n),"signature")
        require(0<=u["gap"]<.002 and 0<len(u["tokens"])<=row["max_new"] and
                tok.decode(u["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)==u["pred"]
                and score(row,u["pred"])==u["score"],"answer")
        if i==0:
            require(u["slots"]==lh*n and u["payload"]==u["limit"]==512*lh*n,"capacity")
            continue
        f,group,m=methods.unpack_label(u["arm"])
        limit=min(512*lh*n//f,512*lh*round(n/f))
        # Independent from the compressor's capacity routine.
        if group=="bf":
            header=64+4*lh
            slots=(limit-header)//512
            actual=slots*512+header
        else:
            overhead=64+lh*(4+512+12*132)
            ordinary=(limit-overhead)//68
            slots=ordinary+12*lh
            actual=ordinary*68+overhead
        require((slots,actual,limit)==(u["slots"],u["payload"],u["limit"]) and
                actual<=limit and len(bytes.fromhex(u["sha"]))==32,"budget")
        raw=np.unpackbits(data[i-1],axis=-1,bitorder="little")
        mask=raw[...,:n].astype(bool)
        require(mask[...,:4].all() and not raw[...,n:].any() and mask.sum()+8*lh==slots,"location count")
        key=(f,group,m if m not in methods.SAME else "ls")
        if key in seen:
            require(np.array_equal(seen[key],mask),"mask agreement")
        else:
            s=methods.selector(maps,m).numpy().copy()
            s[...,:4]=np.inf
            require(s[mask].min()>=s[~mask].max(),"rank order")
            seen[key]=mask
        if u["arm"] in obs:
            index=obs.index(u["arm"])
            moment=stats[index].mean(0)
            additional.append(dict(model=name,id=row["id"],arm=u["arm"],logit=float(moment[0]),
                               k_mse=float(moment[1]),joint_mse=float(moment[2])))
        if group=="code" and m in methods.SAME:
            require(0<=u["fitted"]<=u["replay"]+1e-5,"projection loss")
    swaps=[]
    for f in (64,128):
        gold=seen[f,"code","ls"]
        b=gold[...,4:].sum()
        for alias in ("noise_a","noise_b","plusgm","balance","gm"):
            other=seen[f,"code",alias]
            refs={r["arm"]:r for r in entries}
            lhs=refs[f"{f}.code.ls"];rhs=refs[f"{f}.code.{alias}"]
            swaps.append(dict(model=name,id=row["id"],budget=f,kind=alias,change=float((gold&~other).sum()/b),
                             new_answer=int(lhs["tokens"]!=rhs["tokens"]),gain=rhs["score"]-lhs["score"]))
    return entries,additional,swaps


def report(rebuild=False):
    init=trial.seal()
    rows=[];errors=[];aux=[];perturb=[];values=[];count=0
    page=["# 重放查询校准与同字节强对照","",
          "区组 327，两种 8B 模型各 13 个任务各一题。每个问题 37 路。先冻结字节流再读取真实问题。"
          "数据不完整时不给宏均。所有分数用于开发筛查。","",
          "[设计](../../docs/replay_fit.md) · [按题诊断](distortion.csv) · [掩码变化](changes.csv) · [审核](audit.json)",""]
    for name in MODELS:
        done=[];tok=None
        for row in trial.subjects():
            if not trial.dest(name,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:
                r,d,p=verify(name,row,tok,init["revision"],rebuild)
                done.append({v["arm"]:v for v in r});aux+=d;perturb+=p;count+=len(r)
                for v in r:values.append({k:v[k] for k in ("id","model","arm","score","payload","slots","limit","n","gap","stopped")})
            except Exception as ex:errors.append([name,row["id"],repr(ex)])
        page+=[f"## {name}","",f"通过核验 {len(done)}/13 题。",""]
        if len(done)<13:continue
        page+=["|分支|分数 %|相对同组基线 pp|提升 / 降低|存储 %|位置 %|只换 K 的读取误差|",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for key in ARMS:
            control=key if key=="full" else key.rsplit(".",1)[0]+(".ls" if ".code." in key else ".max")
            gap=[r[key]["score"]-r[control]["score"] for r in done]
            dist=[r["k_mse"] for r in aux if r["model"]==name and r["arm"]==key]
            record=dict(model=name,arm=key,score=100*mean(r[key]["score"] for r in done),control=control,
                    change=100*mean(gap),wins=sum(x>0 for x in gap),losses=sum(x<0 for x in gap),
                    pct=100*mean(r[key]["payload"]/r["full"]["payload"] for r in done),
                    slots=100*mean(r[key]["slots"]/r["full"]["slots"] for r in done),read=mean(dist) if dist else None)
            rows.append(record)
            shown=f"{record['read']:.5f}" if dist else "—"
            page.append("|{arm}|{score:.2f}|{change:+.2f}|{wins} / {losses}|{pct:.4f}|{slots:.2f}|".format(**record)+shown+"|")
        page+=["","BF16 的分差以同预算原版 max 为参照。低位宽以 ls 为参照。读取误差只在相同位置、各自保持原 V 时比较。","",
               "|倍率|换位条件|替换普通位置 %|回答不同|得分不同|", "|---|---|---:|---:|---:|"]
        for f in (64,128):
            for tag in ("noise_a","noise_b","plusgm","balance","gm"):
                sel=[p for p in perturb if p["model"]==name and p["budget"]==f and p["kind"]==tag]
                page.append(f"|{f}|{tag}|{100*mean(p['change'] for p in sel):.3f}|"
                    f"{sum(p['new_answer'] for p in sel)}/{len(sel)}|{sum(p['gain']!=0 for p in sel)}/{len(sel)}|")
        page.append("")
    status=dict(count=count,expected=init["records"],complete=count==init["records"] and not errors,
                issues=errors,revision=init["revision"],rebuilt=rebuild)
    if errors:page.append(str(errors))
    for k,v in (("details",values),("methods",rows),("distortion",aux),("changes",perturb)):
        put(OUT/(k+".csv"),csv_text(v))
    put(OUT/"audit.json",json.dumps(status,indent=2)+"\n")
    put(OUT/"report.md","\n".join(page)+"\n")
    print(status)
    if errors:raise ArithmeticError("audit failed")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--rebuild",action="store_true")
    report(cli.parse_args().rebuild)
