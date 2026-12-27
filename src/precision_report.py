"""Audit the separate CPU results without using any GPU confirmation rows."""
from collections import defaultdict
import json
from statistics import mean

import numpy as np
from transformers import AutoTokenizer

import grade, cpu_prefix
from audit_masks import require
from devpanel import original,HOSTS,MODEL
from packed import local_model
from pilot_report import read,put,csv_text
from precision_cpu import OUT,BRANCHES,PROBES,PRIMARY,revision,archived


def verify(r,tok,rev):
    rows=read(OUT/"raw"/(r["id"]+".jsonl"))
    require([d["arm"] for d in rows]==BRANCHES,"arm labels")
    with np.load(OUT/"traces"/(r["id"]+".npz"),allow_pickle=False) as a:
        n=rows[0]["n"]
        lh=36*8
        full=n*lh*512
        cap=min(round(.05*n)*lh*512,full//20)
        fixed=64+lh*(4+512*(4+8+1))
        m=(cap-fixed)//160
        require(a["methods"].tolist()==BRANCHES,"arm order")
        for key in PROBES:
            pos=np.unpackbits(a[key],axis=-1,bitorder="little")
            require(pos.shape[:2]==(36,8) and pos[...,:4].all() and not pos[...,n:].any()
                    and pos.sum()==m+lh*4,"number of positions")
            if key!="joint":
                base=np.unpackbits(a[key+"_base"],axis=-1,bitorder="little",count=n+8)
                require(np.array_equal(base,archived(r,key,n).numpy()),"host mask differs")
        metrics=a["trace"]
        require(metrics.shape==(len(BRANCHES),len(rows[0]["tokens"]),4) and np.isfinite(metrics).all(),
                "teacher geometry")
        require(metrics[0,:,3].mean()>=.95 and metrics[:,:,:2].min()>=-1e-4 and
                np.isin(metrics[:,:,3],[0.,1.]).all(),"teacher stats")
        for i,d in enumerate(rows):
            name=d["arm"]
            key,_,rule=name.partition(".")
            require((d["model"],d["id"],d["task"],d["split"],d["cpu_revision"])==
                    (MODEL,r["id"],r["task"],"dev",rev),"unexpected subject or revision")
            require(d["full_bytes"]==full and cap==d["storage_cap"] and d["n"]==n,"budget setup")
            require(d["first_token_max_error"]<=.002 and d["score"]==grade.score(r,d["pred"]),"HF or score")
            require(0<len(d["tokens"])<=r["max_new"] and d["pred"]==tok.decode(d["tokens"],
                    skip_special_tokens=True,clean_up_tokenization_spaces=False),"generation")
            require(np.allclose([d[x] for x in ("kl_full","kl_ref","nll","agreement")],
                                metrics[i].mean(0),rtol=1e-4,atol=1e-6),"trace averages")
            reference=name if key=="full" or rule=="base" else key+".ceiling"
            require(d["ref"]==reference,"wrong paired reference")
            if name==reference:require(abs(d["kl_ref"])<1e-6,"self divergence")
            if key=="full":
                count=lh*n
                size=full
            elif rule=="base":
                count=round(.05*n)*lh
                size=count*512
            else:
                count=m+lh*12
                if rule=="ceiling":size=count*512
                elif rule=="flat":size=fixed+160*m
                else:
                    high=np.unpackbits(a[key+"_"+rule],bitorder="little")
                    require(high.sum()==m//5 and not high[m:].any() and d["high"]==m//5 and
                            d["normal"]==m and d["uniform_bytes"]==fixed+160*m,"precision count")
                    size=fixed+288*(m//5)+128*(m-m//5)
                if rule!="ceiling":
                    require(size<=min(cap,full//20) and len(d["hash"])==64,"20x limit")
            require(size==d["payload"] and count==d["slot_count"],"physical bytes or rows")
    for source,host in HOSTS.items():
        gpu=next(d for d in read(original(source,r)) if d["method"]==host and d["keep"]==.05)
        cpu=next(d for d in rows if d["arm"]==source+".base")
        cpu["gpu_same"]=int(cpu["score"]==gpu["score"])
    return rows


def summarize(records):
    groups=defaultdict(list)
    for row in records:
        groups[row["arm"]].append(row)
    stats=[]
    for name,items in groups.items():
        selector,_,rule=name.partition(".")
        control=name if selector=="full" or rule in ("base","ceiling") else selector+".flat"
        pairs=list(zip(items,groups[control],strict=True))
        require(all(a["id"]==b["id"] for a,b in pairs),"paired units")
        stats.append(dict(arm=name,documents=len(items),mean_score=100*mean(r["score"] for r in items),
            control=control,change=100*mean(a["score"]-b["score"] for a,b in pairs),
            wins=sum(a["score"]>b["score"] for a,b in pairs),losses=sum(a["score"]<b["score"] for a,b in pairs),
            kl_ref=mean(r["kl_ref"] for r in items),kl_full=mean(r["kl_full"] for r in items),
            nll=mean(r["nll"] for r in items),agreement=mean(r["agreement"] for r in items),
            kl_wins=sum(a["kl_ref"]<b["kl_ref"] for a,b in pairs),
            percent=100*mean(r["payload"]/r["full_bytes"] for r in items),
            position=100*mean(r["slot_count"]*512/r["full_bytes"] for r in items),
            gpu_matches=sum(r.get("gpu_same",0) for r in items)))
    return stats


def report(block=0):
    frame=cpu_prefix.cases(block)
    target=OUT if block==0 else OUT/f"block_{block}"
    rev=revision()
    records=[]
    issues=[]
    bydoc=[]
    tok=AutoTokenizer.from_pretrained(local_model(MODEL),local_files_only=True)
    for r in frame:
        p=OUT/"raw"/(r["id"]+".jsonl")
        if not p.exists():continue
        try:rows=verify(r,tok,rev)
        except Exception as ex:issues.append((r["id"],repr(ex)));continue
        records.extend(rows)
        bydoc.append(dict(id=r["id"],**{x["arm"]:100*x["score"] for x in rows}))
    n=len(bydoc)
    stats=summarize(records)
    lines=["# CPU 独立复算 · 精度与覆盖","",
           f"区组 {frame[0]['id'].split('-')[-1]}，通过 {n}/13 题，{len(records)}/234 条实际生成。"
           f"未通过核验 {len(issues)} 题。FP32 计算，输入缓存 BF16。每子任务至多一题。"
           "这里只检查同题精度和解码行为，不能作排名或显著性证据。","",
           "[方法说明](../../docs/precision.md) · [按方法](methods.csv) · [按文档](scores.csv) · [审核](audit.json)",""]
    if records:
        bounds=[r["payload"]/r["full_bytes"] for r in records if "hash" in r]
        gap=max(r["first_token_max_error"] for r in records)
        lines += [f"Full 首 token 相对 Hugging Face 的 logits 最大绝对误差为 {gap:.6g}。"
                  f"低比特分支的最大实际存储比为 {max(bounds):.7%}。"
                  "base 是原 BF16 位置对照，ceiling 是相同选位的未量化参照，后者超过预算。"
                  "flat 是 4 位对照。主检验为 joint.risk 相对 joint.flat。除 Full 与 base 外，"
                  "同一选择器的所有分支保留完全相同位置。","",
                  "|分支|存储 %|位置 %|得分 %|对 flat 变化 pp|升 / 降|KL 同位置|KL 更小题数|KL Full|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for d in stats:
            real=d['arm']!=d['control']
            diff=f"{d['change']:+.2f}" if real else "—"
            wl=f"{d['wins']} / {d['losses']}" if real else "—"
            kl_wins=str(d["kl_wins"]) if real else "—"
            kl_val=f"{d['kl_ref']:.5f}" if d['arm'].split('.')[-1] not in {"base","full","ceiling"} else "—"
            lines.append(f"|{d['arm']}|{d['percent']:.4f}|{d['position']:.2f}|{d['mean_score']:.2f}|{diff}|{wl}|"
                         f"{kl_val}|{kl_wins}|{d['kl_full']:.5f}|")
        same=[d["gpu_matches"] for d in stats if d["arm"].endswith(".base")]
        lines+=["","同前缀 KL 单位为 nats，参照分布到各候选分布。每篇先对 Full 输出序列各位置平均，"
                "再按文档等权。KL 更小指相对对应 flat 有更低的同选位 KL。"
                f"以存档掩码复算的两条 BF16 分支与原 GPU 同题得分一致数为 KVzip+ {same[0]}/{n}，"
                f"Attic {same[1]}/{n}。","",
                "## 主比较逐题","","|题目|Full|joint.ceiling|joint.flat|joint.risk|","|---|---:|---:|---:|---:|"]
        for a in bydoc:
            lines.append("|"+a["id"]+"|"+"|".join(f"{a[k]:.2f}" for k in
                          ("full","joint.ceiling","joint.flat",PRIMARY))+"|")
    if issues:lines+=["","## 错误",str(issues)]
    put(target/"methods.csv",csv_text(stats))
    put(target/"scores.csv",csv_text(bydoc))
    put(target/"report.md","\n".join(lines)+"\n")
    put(target/"audit.json",json.dumps(dict(revision=rev,records=len(records),issues=issues,
                          complete=n==len(frame) and not issues),indent=2)+"\n")
    print("precision CPU",n,len(records),issues[:2])
    if issues:raise ValueError("precision verification failed")


if __name__=="__main__":report()

