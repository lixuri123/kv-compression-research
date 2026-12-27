"""Post-hoc, development-only analysis of Attic and full-document rehearsal."""
import json
from statistics import mean
import re

import numpy as np
import grade
from devpanel import ROOT, sample, original, MODEL
from pilot_report import csv_text, read, put
from overlap import decide


def lookup(row,src):
    name={"kvzip":"restore","attic":"restore_attic"}[src]
    r=next(r for r in read(original(src,row)) if r["method"]==name and r["keep"]==.05)
    if r["id"]!=row["id"] or r["split"]!="dev" or r["model"]!=MODEL: raise ValueError("wrong split")
    n=r["n_ctx"]
    with np.load(ROOT/r['mask_file'],allow_pickle=False) as f:
        active=f["masks"][r["mask_index"]]
        dense=np.unpackbits(active,axis=-1,bitorder="little",count=n).astype(bool)
        qa=f["qa"].tolist()
    return r["score"],dense,qa


def echoed_positions(ids,qa,gram=6):
    """Positions in a contiguous six-token substring appearing in generated self-QA."""
    if gram<2: raise ValueError("expected a phrase")
    queries={tuple(qa[k:k+gram]) for k in range(len(qa)-gram+1)}
    found=np.zeros(len(ids),dtype=bool)
    for k in range(len(ids)-gram+1):
        if tuple(ids[k:k+gram]) in queries:found[k:k+gram]=True
    return found


def summarize_mask(k,a,rehearsed):
    # k and a exclude the template and all restoration positions.
    if not (k.shape==a.shape and k.ndim==3 and len(rehearsed)==k.shape[-1]): raise ValueError("geometry")
    route=decide(k,a,0)
    result={"iou":route.iou,"shared":route.shared,"union":route.total,"pick":route.host(),
            "selfqa_fraction":float(rehearsed.mean())}
    def pieces(name,x):
        votes=x.sum((0,1))
        p=votes/max(1,votes.sum())
        n=len(votes)
        top=max(1,round(n*.05))
        result[name+"_coverage"]=float((votes>0).mean())
        result[name+"_top_mass"]=float(np.sort(p)[-top:].sum())
        result[name+"_copy_mass"]=float(p[rehearsed].sum())
        result[name+"_effective"]=float(1/max(1,n*(p@p))) if votes.sum() else 0.
        result[name+"_slots"]=int(votes.sum())
    pieces("kvzip",k)
    pieces("attic",a)
    pieces("added",a&~k)
    pieces("dropped",k&~a)
    return result


def extract(tok,prefix,row):
    from packed import pack_context
    if row["split"]!="dev": raise ValueError("for development only")
    x,k,_=lookup(row,"kvzip")
    y,a,qa=lookup(row,"attic")
    full=next(v["score"] for v in read(original("kvzip",row)) if v["method"]=="full")
    doc=pack_context(row["context"],tok,prefix)
    if a.shape[-1]!=len(prefix)+len(doc) or k.sum()!=a.sum(): raise ValueError("context mismatch")
    info=summarize_mask(k[...,len(prefix):],a[...,len(prefix):],echoed_positions(doc,qa))
    self_text=tok.decode(qa,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    # Exact reference-string overlap is outcome-side analysis, never input to a selector.
    return dict(id=row["id"],task=row["task"],qa_tokens=len(qa),qa_pairs=len(re.findall(r'(?im)^\s*A:',self_text)),
                **info,overlap_credit=grade.score(row,self_text),full=full,kvzip=x,attic=y,delta=y-x)


def measure(name,group):
    def pct(field):return 100*mean(r[field] for r in group)
    if not group:return None
    return dict(name=name,n=len(group),attic=pct("attic"),kvzip=pct("kvzip"),delta=pct("delta"),
                gains=sum(r["delta"]>0 for r in group),losses=sum(r["delta"]<0 for r in group),
                iou=pct("iou"),covered=pct("selfqa_fraction"),new_covered=pct("added_copy_mass"),
                old_covered=pct("dropped_copy_mass"),top_k=pct("kvzip_top_mass"),top_a=pct("attic_top_mass"))


def main():
    from transformers import AutoTokenizer
    from packed import template,local_model
    tok=AutoTokenizer.from_pretrained(local_model(MODEL),local_files_only=True)
    prefix,_=template(tok)
    results=[]
    for row in sample(50).values():
        if not all(original(k,row).is_file() for k in ("kvzip","attic")):continue
        results.append(extract(tok,prefix,row))
    n=len(results)
    groups=[("全部已配对",results),("自问答含任一答案串",[r for r in results if r["overlap_credit"]>0]),
            ("自问答未出现答案串",[r for r in results if r["overlap_credit"]==0])]
    for sign,label in ((1,"Attic 得分更高"),(-1,"KVzip+ 得分更高"),(0,"两者同分")):
        groups.append((label,[r for r in results if np.sign(r["delta"])==sign]))
    for task in sorted({r["task"] for r in results}):
        groups.append((task,[r for r in results if r["task"]==task]))
    data=[measure(name,g) for name,g in groups if g]
    lines=["# 两种重放选择器的差异","",
        f"仅 Qwen 开发集，已配对 {n}/650 题。都使用 RestoreKV+，名义保留 5%。同题比较但覆盖不齐时不是 13 项宏平均。"
        "分组有重叠，不能相加。","",
        "|样本|题数|Attic|KVzip+|差 pp|增 / 减|掩码交并比|复述覆盖|换入中复述|换出中复述|前 5% 占用变化 pp|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in data:
        lines.append(f"|{r['name']}|{r['n']}|{r['attic']:.2f}|{r['kvzip']:.2f}|{r['delta']:+.2f}|"
                     f"{r['gains']} / {r['losses']}|{r['iou']:.1f}%|{r['covered']:.1f}%|"
                     f"{r['new_covered']:.1f}%|{r['old_covered']:.1f}%|{r['top_a']-r['top_k']:+.2f}|")
    lines+=["","复述覆盖按正文中连续 6 个 token 的片段是否出现在自动生成的问答中计算。重复片段的所有出现位置均计入。"
            "换入为仅 Attic 保留的槽，换出为仅 KVzip+ 保留的槽。选位交并比和各占比不计模板及恢复位置。"
            "前 5% 指各自选择器按保留头层数量排序的前 5% 正文位置。","",
            "答案串由生成自问答结束后离线核对，采用 RULER 子串规则。命中可能来自问题、示例、部分答案或巧合，"
            "不代表真实查询被泄露。两种选择器的重放输入还包含不同的正文内容，不能据此认定自问答造成了差异。"
            "这些字段不传给压缩器。","",
            "[逐题指标](replay_disagreement.csv) · [方法来源](https://arxiv.org/html/2610.12133v2)",""]
    out=ROOT/"results"
    put(out/"replay_disagreement.md","\n".join(lines))
    put(out/"replay_disagreement.csv",csv_text(results))
    put(out/"replay_disagreement.json",json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    from gate_report import render
    render(results)
    print("development replay pairs",n)


if __name__=="__main__":main()
