"""Report first 65 development documents for actual page-size-constrained caches."""
from collections import defaultdict
import hashlib
import json
from statistics import mean

import numpy as np

from audit_masks import ARCH,require
import grade
from compact_plan import OUT, PANEL, QUANTIZERS, method_name, identifier
from devpanel import MODEL, ROOT, sample, original, HOSTS
from pilot_report import put, read, csv_text
import codec


def inspect(path, doc):
    batch=read(path)
    n=batch[0]["n_ctx"]
    names=[method_name(*p) for p in PANEL]
    l,h=ARCH[MODEL]
    cap=round(n*.05)*l*h*512
    require(len(batch)==len(PANEL) and [r["method"] for r in batch]==names,"arms")
    disk=OUT/"masks"/(path.stem+".npz")
    with np.load(disk,allow_pickle=False) as f:
        require(list(f["fields"])==names and int(f["n"])==n and int(f["extra"])==8,"mask labels")
        masks=f["masks"]
    require(masks.shape==(len(PANEL),l,h,(n+7)//8),"mask shape")
    cols={}
    for i,r in enumerate(batch):
        require((r["model"],r["split"],r["task"],r["id"],r["n_ctx"],r["mask_index"],r["restore_n"])==
                (MODEL,"dev",doc["task"],doc["id"],n,i,8) and ROOT/r["mask_file"]==disk,"identity")
        require(r["score"]==grade.score(doc,r["pred"]) and r["cap"]==cap,"labels or cap")
        spec=QUANTIZERS[r["codec"]]
        require((r["selector"],r["codec"])==PANEL[i] and (r["k_bits"],r["v_bits"])==(spec.k,spec.v),"configuration")
        bits=np.unpackbits(masks[i],axis=-1,bitorder="little")
        require(bits[...,:4].all() and not bits[...,n:].any(),"anchors or padding")
        m=int(bits[...,4:n].sum())
        slots=m+12*l*h
        require(m==r["n_normal"] and slots==r["slots"],"actual slots")
        require(m==spec.slots(n,l,h,8,cap) and r["ordinary_bytes"]==spec.row_bytes,"selection quota")
        terms=dict(exact_bytes=l*h*12*512,overhead_bytes=64+l*h*4,
                   codes_bytes=m*16*(spec.k+spec.v),center_bytes=l*h*512*int(spec.center),params_bytes=m*32)
        require(all(r[k]==v for k,v in terms.items()),"breakdown")
        require(r["image_bytes"]==sum(terms.values()) and 0<=cap-r["image_bytes"]<spec.row_bytes,"too many bytes")
        require(abs(r["actual_ratio"]-r["image_bytes"]/(n*l*h*512))<1e-12,"rate")
        key=(r["selector"],m)
        require(np.array_equal(cols.setdefault(key,masks[i]),masks[i]),"matched quantizers used different masks")
        if r["image_sha256"]:
            data=(OUT/"checks"/(r["id"]+".kv")).read_bytes()
            require(hashlib.sha256(data).hexdigest()==r["image_sha256"],"hash mismatch")
            image=codec.Image.parse(data)
            require(image.size==r["image_bytes"] and image.info()==(n,l,h,8,spec,m),"compact header")
            require(np.array_equal(image.counts.numpy(),bits[...,4:n].sum(-1)),"compact counts")
    return batch


def report():
    arms=defaultdict(list)
    issues=[]
    revs=set()
    for row in sample().values():
        path=OUT/"raw"/(MODEL+"_"+row["id"]+".jsonl")
        if not path.exists(): continue
        try:
            batch=inspect(path,row)
            base={k:next(r for r in read(original(k,row)) if r["method"]==name and r["keep"]==.05)
                  for k,name in HOSTS.items()}
            require(all(r["kv_bytes"]==batch[0]["cap"] for r in base.values()),"matched host caps")
        except Exception as e:
            issues.append((row["id"],repr(e)))
            continue
        for rec in batch:
            arms[rec["method"]].append(rec)
            revs.add(rec["revision"])
        for k,rec in base.items(): arms["bf16_"+k].append(rec)
    if revs and revs!={identifier()}: issues.append(("revision",str(revs)))
    docs=len(arms.get("bf16_attic",[]))
    count=docs*len(PANEL)
    lines=["# 实体字节预算试验","",f"开发集 {docs}/65 题，{count}/1040 条新生成，{len(issues)} 个核验问题。",
           "报告按同一批题与 BF16 RestoreKV+ 配 Attic 比较。压缩前看不到真实问题，解码需临时展开到 BF16。",
           "未覆盖全体子任务前只反映当前样本。单列储存和计算的差异，不能由储存量推断推理峰值显存。","",
           "|分支|得分 %|相对参照 pp|增 / 减|存储 %|位置 %|",
           "|---|---:|---:|---:|---:|---:|"]
    summary=[]
    for name,rows in arms.items():
        score=mean(r["score"] for r in rows)*100
        diff=[r["score"]-a["score"] for r,a in zip(rows,arms["bf16_attic"],strict=True)]
        gain=mean(diff)*100
        pos,neg=sum(x>0 for x in diff),sum(x<0 for x in diff)
        cost=mean(r.get("actual_ratio",r.get("actual_keep")) for r in rows)*100
        positions=mean(r.get("slot_ratio",r.get("actual_keep")) for r in rows)*100
        summary.append(dict(name=name,n=docs,score=score,gain_pp=gain,positive=pos,negative=neg,
                            cost_pct=cost,positions_pct=positions))
        lines.append(f"|{name}|{score:.2f}|{gain:+.2f}|{pos}/{neg}|{cost:.4f}|{positions:.2f}|")
    data=dict(n=docs,records=count,issues=issues,revision=sorted(revs),complete=docs==65 and not issues)
    put(OUT/"summary.csv",csv_text(summary))
    put(OUT/"status.json",json.dumps(data,indent=2)+"\n")
    put(OUT/"report.md","\n".join(lines)+"\n")
    print("compact",docs,"/65, issues",issues[:3])
    if issues:
        raise ValueError("inconsistent storage study")


if __name__=="__main__":
    report()

