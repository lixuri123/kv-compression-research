"""Post-hoc support audit on the fixed-cost ablation. Does a rebound require filling a literal hole?

Never pass spans to a compressor. Each expanded mask is compared to the cheaper
same-format mask with the original number of slots, where available.
"""
from statistics import mean
import json
from collections import defaultdict
import numpy as np
from devpanel import ROOT,sample
from needle_audit import locate
from audit_masks import ARCH,require
from pilot_report import put,csv_text
from strict_readout import completed,NUMBER,UUID

OUT=ROOT/"results"/"support_gain"


def geometry(small,large,spans):
    """Lengths × attention slots. Require full inclusion, not a different support of equal size."""
    require(small.ndim==3 and small.shape==large.shape,"shape")
    out={}
    for k in ("key","value","record"):
        left,right=spans[k]
        require(0<=left<right<=small.shape[-1],"bound")
        before=small[...,left:right];after=large[...,left:right]
        require(np.logical_or(~before,after).all(),"non-nested")
        out[k+"_length"]=right-left
        for name,x in [("small",before),("large",after)]:
            tokens=x.sum((0,1))
            out[k+"_"+name+"_votes"]=int(tokens.min())
            out[k+"_"+name+"_complete"]=int(x.all(2).sum())
            out[k+"_"+name+"_mean"]=float(x.mean())
        out[k+"_delta"]=int(after.sum())-int(before.sum())
    v=slice(*spans["value"]);k=slice(*spans["key"])
    for name,x in (("small",small),("large",large)):
        out["joint_"+name]=int((x[...,k].all(2)&x[...,v].all(2)).sum())
        layers=x[...,v].any(1).all(1)
        out["layers_"+name]=int(layers.sum())
    return out


def hits(text,ans,ref):
    candidates=(UUID if len(ans)>10 else NUMBER).findall(text.lower())
    return dict(hit=int(ans.lower() in text.lower()),first=int(ans.lower() in candidates[:len(ref)]))


def measure(model,folder,r,outputs):
    n,prefix,rec,targets=locate(r,model)
    item=r["id"]
    fn=ROOT/"results"/folder/("mask" if folder=="anchors" else "masks")/(model+"_"+item+".npz")
    with np.load(fn,allow_pickle=False) as saved:
        require(int(saved["context" if folder=="expand_cpu" else "n"])==n,"context")
        masks=saved["masks"];arms=saved["labels"].tolist()
    require(set(arms)==set(outputs)-{"full"} and len(arms)==len(masks),"labels")
    def m(tag):
        bits=masks[arms.index(tag)]
        require(bits.shape==(*ARCH[model],(n+7)//8),"geometry")
        return np.unpackbits(bits,axis=-1,count=n,bitorder="little").astype(bool)
    rows=[]
    for fac in ("64","128"):
        tail=folder=="expand_cpu"
        match="ref.exact22" if tail else "same"
        base="ref.exact22" if tail else "exact22"
        large="code.ls" if tail else "both4"
        alt="code.peak" if tail else "norm"
        mapping=dict(base=fac+"."+base,small=fac+"."+match,large=fac+"."+large,alt=fac+"."+alt)
        a=m(mapping["small"]);b=m(mapping["large"])
        require(np.array_equal(a,m(mapping["base"])) and np.array_equal(b,m(mapping["alt"])),"identical support")
        require(np.logical_or(~a,b).all() and a.sum()<b.sum() and a[...,:4].all(),"mask subset")
        for i,(_,answer,span) in enumerate(targets):
            measures=geometry(a,b,span)
            stats=dict(model=model,panel=folder,id=item,task=r["task"],budget=int(fac),target=i,n=n,
                  small_rows=int(a.sum()),large_rows=int(b.sum()),**measures)
            for key,tag in dict(full="full",**mapping).items():
                for field,val in hits(outputs[tag],answer,r["answers"]).items():
                    stats[key+"_"+field]=val
            rows.append(stats)
    return rows


def summarize(data):
    result=[]
    for field in ("hit","first"):
        valid=[z for z in data if z["full_"+field]]
        buckets=defaultdict(list)
        for z in valid:
            a=z["small_"+field]
            b=z["large_"+field]
            buckets[["miss","regain","lose","keep"][a*2+b]].append(z)
        for key in ("miss","regain","lose","keep"):
            group=buckets[key]
            avg=lambda s:mean(z[s] for z in group) if group else 0.
            result.append(dict(field=field,model=data[0]["model"],panel=data[0]["panel"],
                budget=data[0]["budget"],docs=len(set(d["id"] for d in data)),total=len(data),eligible=len(valid),
                case=key,count=len(group),distinct_docs=len(set(d["id"] for d in group)),
                already_all_value=sum(d["value_small_votes"]>0 for d in group),
                already_all_joint=sum(d["joint_small"]>0 for d in group),
                empty_still=sum(d["value_large_votes"]==0 for d in group),
                no_delta=sum(d["record_delta"]==0 for d in group),
                low=avg("value_small_votes"),high=avg("value_large_votes"),
                complete_before=avg("value_small_complete"),complete_after=avg("value_large_complete"),
                alt_difference=sum(z["alt_"+field]!=z["large_"+field] for z in group),
                base_difference=sum(z["base_"+field]!=z["small_"+field] for z in group)))
    return result


def report():
    lines=["# 扩大普通位置覆盖后，找回的值原本缺失吗","",
       "只在完整 13 题区组的 8 项 NIAH 上追踪每个待查值。在全部层和头上合并位置后，"
       "若一个值的每个 token 至少保留一次，记为原值齐全。同头键值齐全要求同一层的一个 KV 头把键和值都存全。"
       "最少副本数是值内投票最少的一个 token 被多少层头保存。只看 Full 原本命中的值，"
       "四个答案共享同一生成，不能当作四篇独立文档。","",
       "前两批按 same → both4 比，固定位置和普通位置量化器保持相同，新增普通位置在原掩码之外。"
       "新 52 题的 exact22 → ls 还改变了固定位置精度，单列。与大掩码同一位置、只改 K 比例的对照，"
       "前两批为 norm，后四组为 peak。计数只能说明覆盖状态与命中关联，不能断言新增的哪几个位置发挥了作用。","",
       "[程序](../../src/support_gain.py) · [各类计数及前 k 个候选](groups.csv) · [逐值](targets.csv)","",
       "|模型|面板|倍率|文档|Full 命中值|找回|原值齐全|原同头键值齐全|找回项最少副本均数|丢失|仍未找回|仍未找回但已无缺位|",
       "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    dev=sample(9);allrows=[];groups=[]
    for name in ARCH:
        for folder in ("anchors","anchor_repeat","expand_cpu"):
            completed_data=completed(folder,name,dev)
            if not completed_data:continue
            bybudget=defaultdict(list)
            for k,pred in completed_data.items():
                if not k.startswith("niah_"):continue
                for row in measure(name,folder,dev[k],pred):
                    bybudget[row["budget"]].append(row)
                    allrows.append(row)
            for fac,table in bybudget.items():
                sub=summarize(table)
                groups+=sub
                loseback={s["case"]:s for s in sub if s["field"]=="hit"}
                regain=loseback["regain"];miss=loseback["miss"];lost=loseback["lose"]
                x="{low:.1f} → {high:.1f}".format(**regain) if regain["count"] else "—"
                lines.append("|{model}|{panel}|{budget}|{docs}|{eligible}|{count}|{already_all_value}|"
                    "{already_all_joint}|".format(**regain)+f"{x}|{lost['count']}|{miss['count']}|"
                    f"{miss['count']-miss['empty_still']}|")
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"groups.csv",csv_text(groups))
    put(OUT/"targets.csv",csv_text(allrows))
    print(len(allrows),"target-budget rows")


if __name__=="__main__":report()

