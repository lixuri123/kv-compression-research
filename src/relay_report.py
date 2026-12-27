"""Factors of a change in the teacher-forced prediction at exact answer tokens."""
from pathlib import Path
from collections import defaultdict
import json
import argparse
import hashlib
import numpy as np
from statistics import mean
from audit_masks import require,ARCH
from pilot_report import put,csv_text
from transformers import AutoTokenizer
from packed import local_model
import relay_trial as t
import relay_masks as r

OUT=t.OUT


def decomposition(values):
    """Average over the six insertion orders of record, flank and far regions."""
    v=[values[k] for k in r.CUBE]
    contributions=[]
    for i in (1,2,4):
        phi=0.
        for j in range(8):
            if i&j:continue
            weight=1./(3 if j.bit_count()!=1 else 6)
            phi+=weight*(v[j+i]-v[j])
        contributions.append(phi)
    g=v[7]-v[0]
    require(abs(sum(contributions)-g)<1.e-7,"Shapley additivity")
    d=dict(gain=g,phi_record=contributions[0],phi_flank=contributions[1],phi_far=contributions[2],
           record_only=v[1]-v[0],rest_only=v[6]-v[0],joint=g-(v[1]-v[0])-(v[6]-v[0]),
           value_only=values["value"]-v[0],keyvalue_only=values["keyvalue"]-v[0],
           record_remove=v[7]-v[6],value_remove=v[7]-values["without_value"],
           keyvalue_remove=v[7]-values["without_keyvalue"],
           add_matched=values["match_in"]-values["sham_in"],
           remove_matched=values["sham_out"]-values["match_out"])
    return d


def recover(name,row,tok,init,rebuild):
    f=t.dest(name,row)
    e=json.loads(f.read_text())
    require((e["id"],e["model"],e["split"],e["sha"])==(row["id"],name,"dev",init["sha"]),"commit")
    path=t.dest(name,row,"masks")
    require(e["filehash"]==hashlib.sha256(path.read_bytes()).hexdigest(),"artifact hash")
    org=t.origin(name,row)
    require(e["source"]==hashlib.sha256(org.read_bytes()).hexdigest(),"reference hash")
    prior={a["label"]:a for a in map(json.loads,org.read_text().splitlines())}
    for key,tag in (("first","128.same"),("second","128.both4")):
        require(e["sha_"+key]==prior[tag]["sha"],"mask reference")
    with np.load(path,allow_pickle=False) as src:
        bits=src["masks"];ix=src["indices"];d=src["values"];labels=src["labels"]
        teacher=src["ids"].tolist()
    require(teacher==prior["full"]["tokens"] and np.array_equal(labels,t.targets(tok,teacher,prior["full"]["pred"],row["answers"])),"teacher")
    require(np.array_equal(ix,np.unique(np.r_[0,np.where(labels>0)[0]])) and
       d.shape==(len(r.ARMS),len(ix),len(t.METRICS)),"points")
    require(np.isfinite(d).all() and d[...,0].min()>=0 and d[...,1].min()>=-1.e-4
          and np.max(np.abs(d[0,:,1]))<1.e-6 and np.isin(d[...,2],[0,1]).all(),"distribution")
    require((((d[...,2]==1)==(d[...,3]>0)) | (d[...,3]==0)).all(),"top1")
    n=e["n"];l,h=ARCH[name]
    require(bits.shape==(len(r.ARMS)-1,l,h,(n+7)//8),"mask shape")
    x=np.unpackbits(bits,bitorder="little",axis=-1).astype(bool)
    require(not x[...,n:].any() and x[...,:4].all(),"positions")
    masks=dict(zip(r.ARMS[1:],x[...,:n],strict=True))
    small=masks["small"];large=masks["large"]
    require((~small|large).all() and int(large.sum()-small.sum())==e["added"],"subset")
    require(all((~small|a).all() and (~a|large).all() for a in masks.values()),"out of range")
    require(e["rows"]==[n*l*h]+[int(a.sum())+8*l*h for a in masks.values()],"sizes")
    for a,b in (("record","rest"),("flank","record_far"),("near","far"),("value","without_value"),
                 ("keyvalue","without_keyvalue"),("match_in","match_out"),("sham_in","sham_out")):
        require(np.array_equal(masks[a]&masks[b],small) and np.array_equal(masks[a]|masks[b],large),"partition")
    for a,b in (("match_in","sham_in"),("match_out","sham_out")):
        require(np.array_equal(masks[a].sum(2),masks[b].sum(2)),"within-head matched")
    require((masks["match_in"]<=masks["record"]).all() and (masks["sham_in"]<=masks["rest"]).all()
          and int(masks["match_in"].sum()-small.sum())==e["matched"],"match source")
    if rebuild:
        states,m,seq,y,p,details=t.build(name,row,tok)
        require(np.array_equal(bits,m) and all(e[k]==v for k,v in details.items()),"byte recheck")
        del states
    which=labels[ix]
    active=np.unique(which[which>0])
    tags=dict(model=name,id=row["id"],task=row["task"],block=row["id"][-3:])
    row_info={**tags,**{q:e[q] for q in ("n","record_rows","flank_rows","far_rows","matched","added","direct","sham","wall")},
         "n_values":e["labels"],"scored_values":len(active),"tokens":int((which>0).sum()),
         "full_top":float(d[0,:,2].mean()),"small_score":e["historical"][1],"large_score":e["historical"][2]}
    raw=[];deltas=[]
    if len(active):
        # Equal weight to values in a given doc, then average over documents.
        arr=np.stack([d[:,which==k].astype(np.float64).mean(1) for k in active]).mean(0)
        for arm,v in zip(r.ARMS,arr,strict=True):
            raw.append({**tags,"arm":arm,**dict(zip(t.METRICS,v.tolist(),strict=True))})
        for field in t.METRICS:
            sign=-1 if field in ("nll","kl") else 1
            out=decomposition({v["arm"]:v[field]*sign for v in raw})
            deltas.append({**tags,"field":field,**out})
    return row_info,raw,deltas


def report(rebuild=False):
    init=t.freeze()
    rows=[];stats=[];deltas=[];summary=[];problems=[]
    lines=["# 128 倍固定位置实验的新增行干预","",
       "诊断使用已知目标和 Full 的生成历史，只检验概率，不参与压缩排名。"
       "在各模型、各区组的 8 个 NIAH 文档全部处理后显示。优先看两种匹配干预，再看三部分分摊。"
       "正值表示条件更好。NLL 和 KL 差为原值减新值，其他指标为新值减原值。"
       "每个值内部平均 token，文档内部再平均值，最后按文档等权。","",
       "[实验设计](../../docs/relay_cpu.md) · [审核](audit.json) · [归因](contrasts.csv) · [文档](documents.csv) · [原始值](means.csv) · [明细](effects.csv)",""]
    for name in t.MODELS:
        tok=None
        for block,(code,source) in t.PANELS.items():
            cases=[];allout=defaultdict(list)
            for row in t.subjects([block]):
                if not t.dest(name,row).exists():continue
                if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
                try:
                    doc,raw,tests=recover(name,row,tok,init,rebuild)
                    rows.append(doc);cases.append(doc);stats+=raw;deltas+=tests
                    for z in tests:allout[z["field"]].append(z)
                except Exception as ex:problems.append((name,row["id"],repr(ex)))
            lines+=[f"## {name} · {code} · {len(cases)}/8",""]
            if len(cases)<8:continue
            nr=sum(v["record_rows"] for v in cases)
            nm=sum(v["matched"] for v in cases)
            total=sum(v["n_values"] for v in cases);n=sum(v["scored_values"] for v in cases)
            lines+=[f"目标记录新增行 {nr:,}，同层头匹配 {nm:,}。Full 首次输出可定位的值 {n}/{total}。"
                    "未命中的目标不进入轨迹指标。","",
                 "|指标|文档|总变化|只补记录|只补其余|交互|同头加回差|同头移除差|记录分摊|邻近分摊|远处分摊|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for metric,values in allout.items():
                avg={}
                for key in decomposition({k:0. for k in r.ARMS}):
                    items=[z[key] for z in values]
                    avg[key]=mean(items)
                    loo=[(sum(items)-s)/(len(items)-1) for s in items] if len(items)>1 else items
                    summary.append(dict(model=name,block=code,field=metric,effect=key,count=len(items),
                       estimate=avg[key],up=sum(i>0 for i in items),down=sum(i<0 for i in items),
                       leave_one_min=min(loo),leave_one_max=max(loo)))
                lines.append(f"|{metric}|{len(values)}|"+"|".join("%+.4f"%avg[k] for k in (
                    "gain","record_only","rest_only","joint","add_matched","remove_matched",
                    "phi_record","phi_flank","phi_far"))+"|")
            lines.append("")
    detail=dict(records=len(rows)*len(r.ARMS),expected=init["expected"],docs=len(rows),issues=problems,
             complete=bool(len(rows)*len(r.ARMS)==init["expected"] and not problems),rebuilt=rebuild)
    for key,data in (("documents",rows),("means",stats),("effects",deltas),("contrasts",summary)):
        put(OUT/(key+".csv"),csv_text(data))
    put(OUT/"audit.json",json.dumps(detail,indent=2)+"\n")
    put(OUT/"report.md","\n".join(lines)+"\n")
    print(detail)
    if problems:raise ValueError("errors")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rebuild",action="store_true")
    report(ap.parse_args().rebuild)

