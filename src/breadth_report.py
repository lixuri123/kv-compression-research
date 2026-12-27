"""Audit positional masks, within-head bit choices, SHA-256 and true-query diagnostics."""
import argparse
import json
from statistics import mean
import numpy as np
import torch
from transformers import AutoTokenizer
from safetensors.torch import safe_open
from packed import local_model,template,pack_context
from rank_store import digest
from pilot_report import read,put,csv_text
from audit_masks import ARCH,require
from grade import score
import breadth_trial as t
import breadth_methods as m


def check(name,row,tok,init,rebuild=False):
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    sha=digest(name,prefix,doc)
    l,h=ARCH[name]
    lh=l*h
    with safe_open(str(t.bank.path(name,row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        s=f.get_tensor("kvzip")
    require((meta["signature"],meta["digest"],meta["model"],meta["split"],meta["id"])==
            (init["source"],sha,name,"dev",row["id"]),"bank")
    data=read(t.dest(name,row))
    require([r["arm"] for r in data]==list(t.ARMS),"labels")
    with np.load(t.dest(name,row,"diagnostics"),allow_pickle=False) as view:
        require(view["labels"].tolist()==list(t.ARMS[1:]) and int(view["n"])==n,"panel")
        bits=view["masks"]
        high=view["high"]
        errors=view["errors"]
        diag=view["diagnostics"].tolist()
    require(bits.shape==high.shape==(len(t.ARMS)-1,l,h,(n+7)//8) and not (high&~bits).any(),"shape")
    require(diag==[f"{b}.{k}" for b in m.FACTORS for k in m.SAME] and errors.shape==(len(diag),lh)
        and np.isfinite(errors).all() and errors.min()>=0,"diagnostics")
    if rebuild:
        src,_=t.bank.read(name,row,prefix,doc)
        states,info,bm,hg=m.prepare({"plus":src["kvzip"],"rows":src["rows"]})
        require(np.array_equal(bm,bits) and np.array_equal(hg,high) and
                all(all(z[k]==v for k,v in u.items()) for z,u in zip(data,info,strict=True)),"reconstruction")
        del states,src
    scores=s.numpy().copy()
    scores[...,:4]=-np.inf
    info={}
    same={}
    seen={}
    for i,r in enumerate(data):
        key=r["arm"]
        require((r["model"],r["split"],r["task"],r["id"],r["source"],r["n"],r["version"])==
            (name,"dev",row["task"],row["id"],sha,n,init["code"]),"experiment")
        require(0<=r["gap"]<.002 and 0<len(r["tokens"])<=row["max_new"] and
                tok.decode(r["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)==r["pred"] and
                score(row,r["pred"])==r["score"],"scoring")
        r["read_mse"]=float(errors[diag.index(key)].mean()) if key in diag else None
        info[key]=r
        if i==0:
            require(r["slots"]==lh*n and r["bytes"]==r["limit"]==lh*n*512,"full")
            continue
        f,arm=key.split(".");factor=int(f)
        cap=min(lh*n*512//factor,round(n/factor)*lh*512)
        base=64+lh*(4+512+132*12)
        b=np.unpackbits(bits[i-1],axis=-1,bitorder="little")
        u=np.unpackbits(high[i-1],axis=-1,bitorder="little")
        mask=b[...,:n].astype(bool)
        upper=u[...,:n].astype(bool)
        k=int(b.sum());nhi=int(u.sum())
        require(not b[...,:4].any() and not b[...,n:].any() and 0<k,"positions")
        require((k,nhi,k+12*lh,cap)==(r["regular"],r["high"],r["slots"],r["limit"]) and
                len(bytes.fromhex(r["sha"]))==32,"membership")
        if k not in seen:
            require(scores[mask].min()>=scores[~mask].max(),"score ordering")
            seen[k]=bits[i-1]
        else:require(np.array_equal(bits[i-1],seen[k]),"different equal-size masks")
        if arm in m.SAME:
            if factor in same:require(k==same[factor],"matched")
            same[factor]=k
        if arm in m.MIX:
            price=36*k+32*nhi
            if arm in ("rank","reverse","shuffle"):require(k==(cap-base)//52 and nhi==k//2,"paired counts")
            if nhi and nhi<k and arm!="shuffle":
                low=mask&~upper
                if arm=="reverse":require(scores[upper].max()<=scores[low].min(),"reverse")
                else:require(scores[upper].min()>=scores[low].max(),"rank first")
        else:
            unit=dict(binary=36,ternary=56,ls=68,dual=68,norm=68,key_ternary=62,value_ternary=62).get(arm,52)
            price=unit*k
            require(k==(cap-base)//unit,"fill")
            if arm in m.UNIFORM:require(nhi==k,"ordinary stream count")
        require(r["bytes"]==base+price<=cap,"byte count")
    for factor in m.FACTORS:
        def label(k):return f"{factor}.{k}"
        def head(k):
            j=t.ARMS.index(label(k))-1
            return np.unpackbits(high[j],axis=-1).sum(-1)
        require(np.array_equal(head("angular"),head("angular_shuffle")),"within-head controls")
        p=info[label("angular")]["proxy"]
        require(all(p>=info[label(k)]["proxy"]-1e-6 for k in m.SPLIT),"direction")
    return info


def export_rows(observations):
    # The angular controls alone have a proxy score. Keep a blank field for
    # all other rows so the full-cache reference also defines that CSV column.
    for row in observations.values():
        data={k:v for k,v in row.items() if k not in ("tokens","pred","source","version")}
        data.setdefault("proxy",None)
        yield data


def report(rebuild=False):
    init=t.freeze()
    lines=["# 低于每坐标两位时的保留位置和误差","",
           "双模型各 13 道开发题。只在该模型所有任务完备时给出均分。"
           "每组的额外 1 位可给 K 或 V，每条普通位置包含两个 BF16 缩放。"
           "表中信号为去掉恢复位置后的相同历史选位上，用实际问题做的注意力输出相对均方误差。"
           "只比较选位严格相同的分支。实验含同组多次比较。","",
           "[设计](../../docs/breadth.md) · [逐条](details.csv) · [分差](differences.csv) · [核验](audit.json)",""]
    errors=[];details=[];table=[];pairs=[]
    for name in t.MODELS:
        tok=None
        group=[]
        for row in t.cases():
            if not t.dest(name,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:
                obs=check(name,row,tok,init,rebuild)
                group.append(obs)
                details.extend(export_rows(obs))
            except Exception as e:errors.append([name,row["id"],repr(e)])
        lines+=[f"## {name} · {len(group)}/13",""]
        if len(group)!=13:continue
        lines+=["|方案|得分 %|相对 norm 的差 pp|历史字节 %|位置 %|第一组占比 %|读取信号|",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in t.ARMS:
            docs=[r[arm] for r in group]
            tag=arm.split(".")[0]+".norm" if arm!="full" else "full"
            val=dict(model=name,arm=arm,score=100*mean(r["score"] for r in docs),
                delta=100*mean(r[arm]["score"]-r[tag]["score"] for r in group),
                storage=100*mean(r[arm]["bytes"]/r["full"]["bytes"] for r in group),
                positions=100*mean(r[arm]["slots"]/r["full"]["slots"] for r in group),
                first=100*mean(r["high"]/r["regular"] for r in docs),
                error=mean(r["read_mse"] for r in docs) if docs[0]["read_mse"] is not None else None)
            table.append(val)
            shown="—" if val["error"] is None else "%.4f"%val["error"]
            lines.append("|{arm}|{score:.2f}|{delta:+.2f}|{storage:.4f}|{positions:.2f}|{first:.1f}|".format(**val)+shown+"|")
        lines+=["","|主比较|对照|得分差 pp|升 / 降|","|---|---|---:|---:|"]
        for a,b in m.PRIMARY+m.SECONDARY:
            delta=[r[a]["score"]-r[b]["score"] for r in group]
            v=dict(model=name,a=a,b=b,delta=100*mean(delta),up=sum(x>0 for x in delta),down=sum(x<0 for x in delta),
                   primary=int((a,b) in m.PRIMARY))
            pairs.append(v)
            if v["primary"]:lines.append("|{a}|{b}|{delta:+.2f}|{up} / {down}|".format(**v))
        lines+=[""]
    status=dict(code=init["code"],count=len(details),expected=init["count"],issues=errors,rebuilt=rebuild,
                complete=len(details)==init["count"] and not errors)
    for name,data in (("details",details),("differences",pairs),("methods",table)):put(t.OUT/(name+".csv"),csv_text(data))
    put(t.OUT/"audit.json",json.dumps(status,indent=2)+"\n")
    if errors:lines.append(str(errors))
    put(t.OUT/"report.md","\n".join(lines)+"\n")
    print(status)
    if errors:raise ValueError("audit failure")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--rebuild",action="store_true")
    report(cli.parse_args().rebuild)
