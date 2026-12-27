"""Verify physical capacity, artifacts, rankings, lengths and answers separately."""
import json
from statistics import mean
import numpy as np
from transformers import AutoTokenizer
import anchor_trial as a
from packed import local_model,template,pack_context
from pilot_report import put,read,csv_text
from audit_masks import ARCH,require
from grade import score


def budget(n,heads,f,cfg):
    limit=min(n*heads*512//f,round(n/f)*heads*512)
    fixed=64+heads*(4+512)
    for b,c in [(cfg.sinks,4),(cfg.restore,8)]:
        if b:fixed+=heads*c*(512 if b==16 else 32*b+4)
    price=16*cfg.k+16*cfg.v+4
    return limit,fixed,price,(limit-fixed)//price


def verify(name,row,tok,version):
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    l,h=ARCH[name]
    lh=l*h
    x,meta=a.bank.read(name,row,prefix,doc)
    scoremap=x["kvzip"].numpy().copy()
    scoremap[...,:4]=np.inf
    del x
    data=read(a.dest(name,row))
    require([v["label"] for v in data]==a.LABELS,"order")
    with np.load(a.dest(name,row,"mask"),allow_pickle=False) as archive:
        require(archive["labels"].tolist()==a.LABELS[1:] and int(archive["n"])==n,"labels")
        masks=np.unpackbits(archive["masks"],axis=-1,bitorder="little").astype(bool)
    require(masks.shape==(len(a.LABELS)-1,l,h,8*((n+7)//8)) and not masks[...,n:].any(),"shape")
    matches={}
    for j,r in enumerate(data):
        require((r["id"],r["model"],r["version"],r["split"],r["task"],r["digest"],r["n"])==
               (row["id"],name,version,"dev",row["task"],meta["digest"],n),"data")
        require(0<=r["gap"]<.002 and 0<len(r["tokens"])<=row["max_new"] and
                tok.decode(r["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False)==r["pred"]
                and score(row,r["pred"])==r["score"],"score")
        if not j:
            require(r["slots"]==lh*n and r["size"]==r["limit"]==lh*n*512,"reference")
            continue
        f=int(r["label"].split(".")[0])
        arm=a.ARMS[(j-1)%len(a.ARMS)]
        cfg=arm.policy
        limit,fixed,price,m=budget(n,lh,f,cfg)
        if arm.restrict:m=budget(n,lh,f,a.ARMS[0].policy)[3]
        mask=masks[j-1,:,:,:n]
        require(mask[...,:4].all() and mask.sum()==m+lh*4,"slots")
        if m in matches:require(np.array_equal(matches[m],mask),"identical mask")
        else:
            require(scoremap[mask].min()>=scoremap[~mask].max(),"top selections")
            matches[m]=mask
        require(r["slots"]==m+lh*(4+cfg.tail) and r["limit"]==limit and r["fixed"]==fixed and
                r["size"]==fixed+m*price<=limit and len(bytes.fromhex(r["sha"]))==32,"price")
    return data


def report():
    init=a.freeze()
    lines=["# 固定位置开销与极限压缩","",
           "两个倍率按文档的实际字节单独限制。标为 same 的对照与 exact22 使用相同的普通位置，未用满预算。"
           "每模型 13 个子任务各一篇。下表只在该模型 13 篇全部到齐后显示宏均。","",
           "[设计](../../docs/anchors.md) · [逐项](details.csv) · [审核](audit.json)",""]
    summaries=[];details=[];errors=[]
    for name in a.MODELS:
        checked=[]
        tok=None
        for row in a.subjects():
            if not a.dest(name,row).is_file():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:checked.append(verify(name,row,tok,init["version"]))
            except Exception as e:errors.append((name,row["id"],repr(e)))
        lines+=[f"## {name}","",f"已核对 {len(checked)}/13 题。",""]
        for data in checked:
            for r in data:
                details.append({k:r[k] for k in ("model","id","label","score","size","fixed","limit","slots","n","gap","stopped")})
        if len(checked)!=13:continue
        lines+=["|方案|分数 %|比相同倍率 exact22 高 pp|改善 / 下降|位置 %|存储 %|固定开销占预算 %|",
                "|---|---:|---:|---:|---:|---:|---:|"]
        matrix={z:[doc[i] for doc in checked] for i,z in enumerate(a.LABELS)}
        for label,rows in matrix.items():
            control="full" if label=="full" else label.split(".")[0]+".exact22"
            delta=[x["score"]-y["score"] for x,y in zip(rows,matrix[control])]
            data=dict(model=name,arm=label,n=len(rows),score=100*mean(r["score"] for r in rows),
                    gap=100*mean(delta),wins=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),
                    positions=100*mean(x["slots"]/y["slots"] for x,y in zip(rows,matrix["full"])),
                    pct=100*mean(x["size"]/y["size"] for x,y in zip(rows,matrix["full"])),
                    fixed=100*mean(x["fixed"]/x["limit"] for x in rows))
            summaries.append(data)
            lines.append("|{arm}|{score:.2f}|{gap:+.2f}|{wins} / {losses}|{positions:.2f}|{pct:.4f}|{fixed:.2f}|".format(**data))
        lines.append("")
    status=dict(count=len(details),expected=init["count"],issues=errors,
                complete=len(details)==init["count"] and not errors,version=init["version"])
    if errors:lines.append(str(errors))
    put(a.OUT/"report.md","\n".join(lines)+"\n")
    put(a.OUT/"details.csv",csv_text(details));put(a.OUT/"methods.csv",csv_text(summaries))
    put(a.OUT/"audit.json",json.dumps(status,indent=2)+"\n")
    print(status)
    if errors:raise ValueError("anchor integrity")


if __name__=="__main__":report()
