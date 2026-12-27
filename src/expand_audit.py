"""Recover and independently validate each full expansion observation."""
import json
import hashlib
import math
import numpy as np
import torch
from safetensors.torch import safe_open
from audit_masks import require,ARCH
from packed import template,pack_ids,pack_context
from rank_store import digest
from grade import score
from pilot_report import read
import expand_trial as t
import expand_methods as cfg


def counts(label,lh,n,mask,slots):
    f,group,method=label.split(".")
    limit=min(n*lh*512//int(f),round(n/int(f))*lh*512)
    basic=64+4*lh
    rem=slots-12*lh
    if group=="bf":
        price=512
        size=basic+slots*price
    elif method=="channel":
        cost=64+lh*(4+132*12)
        num=mask.sum(2,dtype=np.int64)-4
        size=cost+80*rem+int(((num+31)//32).sum())*512
        price=80+512
    elif method in ("rot44","exact22","v32"):
        price={"rot44":160,"exact22":68,"v32":84}[method]
        size=basic+lh*13*512+price*rem
    else:
        price=68
        size=basic+lh*(512+132*12)+price*rem
    require(rem>0 and 0<=limit-size<price,"unspent capacity")
    return limit,size


def check_trajectory(view,data,lh):
    labels=["full"];indices=[0];heads=[]
    for b in (64,128):
        number=len(labels)
        labels.append(f"{b}.oracle")
        indices.append(number)
        for m in cfg.SAME:
            label=f"{b}.code.{m}"
            labels.append(label);heads.append(label);indices.append(number)
    require(view["head_names"].tolist()==heads and view["teacher_names"].tolist()==labels and
            view["oracle"].tolist()==indices,"diagnostic layout")
    obs=view["heads"]
    traces=view["trajectory"]
    source=data[0]["tokens"][:cfg.MAX_STEPS]
    require(view["teacher_ids"].tolist()==source and obs.shape==(len(heads),lh,3) and
            traces.shape==(len(labels),len(source),4),"teacher identity")
    require(np.isfinite(obs).all() and (obs>=0).all() and np.isfinite(traces).all() and
            traces[:,:,:2].min()>=-1e-4 and traces[:,:,2].min()>=0 and np.isin(traces[:,:,3],[0,1]).all()
            and abs(traces[0,:,0]).max()<1e-6,"diagnostic range")
    require(all(np.abs(traces[j,:,1]).max()<1e-6 for j,k in enumerate(indices) if j==k),"self KL")
    table={}
    for j,lab in enumerate(labels):
        k0,k1,nll,same=traces[j].astype(np.float64).mean(0)
        table[lab]=dict(arm=lab,steps=len(source),full_kl=k0,exact_kl=k1,nll=nll,match=same,
                        full_kl_first=float(traces[j,0,0]),oracle=labels[indices[j]])
        if lab in heads:
            z,k,v=obs[heads.index(lab)].astype(np.float64).mean(0)
            table[lab].update(logit=z,key=k,joint=v)
    return table


def check(name,row,tok,init,rebuild=False):
    source=t.dest(name,row)
    vals=read(source)
    require([r["arm"] for r in vals]==list(t.ARMS),"branch names")
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    l,h=ARCH[name];lh=l*h
    sha=digest(name,prefix,doc)
    maps={}
    with safe_open(str(t.bank.path(name,row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        require((meta["version"],meta["id"],meta["model"],meta["digest"],meta["n"])==
               (init["bank"],row["id"],name,sha,str(n)),"wrong bank")
        require(meta["base"]=="internal" and float(meta["changed"])>.01,"source or adapter")
        for key in ("gm","plus","plusgm","balance"):
            table=f.get_tensor(key).numpy().copy()
            require(table.shape==(l,h,n) and np.isfinite(table).all() and table.min()>=0,"score map")
            table[...,:4]=np.inf
            maps[key]=table
    with np.load(t.dest(name,row,"masks"),allow_pickle=False) as f:
        require(f["labels"].tolist()==list(t.ARMS[1:]) and int(f["context"])==n and int(f["q_length"])==len(q)
                  and json.loads(str(f["source"]))==meta,"diagnostics")
        times=f["elapsed"]
        require(times.shape==(3,) and np.isfinite(times).all() and (times>0).all(),"timing")
        readings=check_trajectory(f,vals,lh)
        packed=f["masks"]
    require(packed.shape==(len(t.ARMS)-1,l,h,(n+7)//8) and packed.dtype==np.uint8,"packed mask shape")
    if rebuild:
        x,_=t.bank.read(name,row,prefix,doc)
        stores,meta2,m=cfg.prepare(x)
        require(np.array_equal(packed,m) and all(all(v[k]==d for k,d in details.items())
                for details,v in zip(meta2,vals,strict=True)),"byte hash or placement")
        del x,stores,m
    seen={}
    obs={}
    for j,d in enumerate(vals):
        label=d["arm"]
        require((d["id"],d["task"],d["model"],d["version"],d["n"],d["split"],d["source"])==
                 (row["id"],row["task"],name,init["code"],n,"dev",sha),"wrong observation")
        require(0<=d["gap"]<.002 and 0<len(d["tokens"])<=row["max_new"] and
                tok.decode(d["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)==d["pred"]
                and score(row,d["pred"])==d["score"],"output")
        obs[label]=d
        if j==0:
            require(d["slots"]==n*lh and d["limit"]==d["payload"]==n*lh*512 and d["sha"]=="","full")
            continue
        factor,group,method=label.split(".")
        bits=packed[j-1]
        expanded=np.unpackbits(bits,axis=-1,bitorder="little")
        mask=expanded[...,:n].astype(bool)
        slots=int(mask.sum())+8*lh
        require(not expanded[...,n:].any() and mask[...,:4].all(),"sinks or padding")
        rank=method if group=="bf" else "balance" if method=="balanced_peak" else "plus"
        key=(rank,slots)
        if key in seen:require(np.array_equal(bits,seen[key]),"same-slot controls")
        else:
            s=maps[rank]
            require(s[mask].min()>=s[~mask].max(),"score top positions")
            seen[key]=bits
        lim,used=counts(label,lh,n,mask,slots)
        require((lim,used,slots)==(d["limit"],d["payload"],d["slots"]) and len(bytes.fromhex(d["sha"]))==32,
                "storage accounting")
    return obs,readings,dict(model=name,id=row["id"],construct_s=times[0],free_s=times[1],diagnostics_s=times[2],
           file_sha=hashlib.sha256(source.read_bytes()).hexdigest())

