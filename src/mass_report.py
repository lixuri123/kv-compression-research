"""Keys at a fixed budget never change between the decoding interventions."""
from collections import defaultdict
from dataclasses import asdict
import json
from statistics import mean
import numpy as np

from audit_masks import ARCH,require
from devpanel import ROOT
from grade import score
from mass_plan import ARMS,BUDGETS,FREE,TRACE,MODELS,OUT,dest,label,subjects,identity
from pilot_report import read,put,csv_text
from public_errors import audit


def verify(row,model):
    results=read(dest(model,row))
    require([v["arm_index"] for v in results]==FREE,"unexpected free arm")
    name=label(model,row)
    trace=OUT/"traces"/(name+".npz")
    time=results[0]["n_gen"]
    n=results[0]["n_ctx"]
    l,h=ARCH[model]
    fields={}
    with np.load(trace,allow_pickle=False) as data:
        require(int(data["n"])==n and int(data["extra"])==8,"geometry")
        masks=np.unpackbits(data["masks"],axis=-1,bitorder="little")
        require(masks.shape[:3]==(3,l,h) and not masks[...,n+8:].any(),"masks")
        require(masks[0,...,:n].all() and not masks[0,...,n:].any(),"full")
        require(masks[1:,...,n:n+8].all() and masks[1:,...,:4].all(),"tail or sinks")
        for i,r in enumerate(BUDGETS):require(masks[i].sum()==round(r*n)*l*h,"slot budget")
        ids,weights,probs=data["tokens"],data["mass"],data["trace"]
        require(ids.shape[0]==len(ARMS) and ids.shape[1]<=row['max_new'] and
                (ids[TRACE]==ids[0,None]).all(),"prefix")
        require(weights.shape==(time-1,l,3,2) and probs.shape==(time,3,3),"teacher shapes")
        require(np.isfinite(weights).all() and np.isfinite(probs).all() and weights.min()>=0 and
                weights.sum(-1).max()<=1.01,"probability")
        require(np.abs(probs[:,0,1]).max()<.001 and probs[:,:,1].min()>-.001,"KL")
        for i,b in enumerate(BUDGETS):
            w=weights[:,:,i,:].mean((0,1))
            fields[b]=dict(model=model,id=row["id"],keep=b,steps=time,question=float(w[0]),answer=float(w[1]),
                       source=1-float(w.sum()),kl=float(probs[:,i,1].mean()),nll=float(-probs[:,i,0].mean()),
                       mass_seen=float(probs[1:,i,2].mean()))
    signature=identity()
    checked=[]
    for r in results:
        a=ARMS[r["arm_index"]]
        require(all(r[key]==v for key,v in asdict(a).items()),"arm")
        require(r["revision"]==signature and r["model"]==model and r["id"]==row["id"] and
                r["split"]=="dev" and r["task"]=="cwe" and r["trace"]==str(trace.relative_to(ROOT)),"subject")
        require(r["n_ctx"]==n and r["payload_bytes"]==round(n*a.keep)*l*h*512,"payload")
        require(r["score"]==score(row,r["pred"]),"score")
        require(len(r["check"])==3 and all(q["identity"] and q["lse_abs"]<.015 and
                q["relative_max"]<.025 for q in r["check"]),"dense check")
        quality=audit(row,r["pred"])
        checked.append(dict(model=model,id=row["id"],keep=a.keep,action=a.action,score=r["score"],
                     parses=quality["numbered"],repeats=quality.get("repeat"),demo=quality["matched_demo"],
                     current=quality["matched_current"],seen=quality.get("repeated_target"),n_gen=r["n_gen"]))
    return checked,list(fields.values())


def main():
    generated=[]
    traces=[]
    failures=[]
    for m in MODELS:
        for row in subjects():
            if not dest(m,row).exists():continue
            try:
                x,y=verify(row,m)
                generated+=x
                traces+=y
            except Exception as e:failures.append([label(m,row),repr(e)])
    lines=["# 压缩与生成重复的干预检查","",f"已审核 {len(generated)}/160 条自由生成，"
           f"{len(traces)}/30 份固定前缀观测。每模型 5 题，所有分支共享相同正文。"
           "两条跟随完整缓存输出的分支仅用于诊断，没有作为候选计分。"
           "同一预算内所有干预的选位、恢复位置、问题与生成上限相同。","",
           "[实验设置](../../docs/repetition.md) · [逐题生成汇总](responses.csv) · [同前缀对照](traces.csv)",""]
    for model in MODELS:
        responses=[r for r in generated if r["model"]==model]
        obs=[r for r in traces if r["model"]==model]
        if not responses:continue
        lines+=[f"## {model}","",f"使用 {len(obs)//3} 题。下表只在有完整 1 至 10 编号时才计算重复个数。"
               "同一题不同设置的得分差均以同一保留预算的 base 为参照。","",
               "|保留|设置|分数 %|差 pp|可解析|每题重复|含示例答案词|生成长度|",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        for budget in BUDGETS:
            group=[r for r in responses if r["keep"]==budget]
            base=100*mean(x["score"] for x in group if x["action"]=="base")
            for arm in ARMS:
                if arm.keep!=budget or arm.forced:continue
                rows=[x for x in group if x["action"]==arm.action]
                value=100*mean(x["score"] for x in rows)
                parsed=[x["repeats"] for x in rows if x["parses"]]
                dup=f"{mean(parsed):.2f}" if parsed else "—"
                lines.append(f"|{budget:.2%}|{arm.action}|{value:.2f}|{value-base:+.2f}|{len(parsed)}/{len(rows)}|"
                         f"{dup}|{sum(x['demo']>0 for x in rows)}|{mean(x['n_gen'] for x in rows):.1f}|")
        lines+=["","### 相同回答历史","",
                "以下均在完整缓存自己生成的前缀下测量。注意力分布对每个生成步骤、所有层头先求均值，再按文档等权。"
                "问题包括对话后缀与答案前缀。正文列含恢复槽。重复 token 概率质量包含标点和序号，与词级重复率不同。","",
                "|保留|正文|问题|已生成|已生成 token 概率质量|相对 Full 的 KL nats|Full 后续 token NLL|",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for budget in BUDGETS:
            sub=[r for r in obs if r["keep"]==budget]
            parts=[f"{mean(r[k] for r in sub):.2%}" for k in ("source","question","answer","mass_seen")]
            lines.append(f"|{budget:.2%}|"+"|".join(parts)+
                         f"|{mean(r['kl'] for r in sub):.3f}|{mean(r['nll'] for r in sub):.3f}|")
        lines.append("")
    status=dict(generated=len(generated),traces=len(traces),issues=failures,
                complete=(len(generated)==160 and len(traces)==30 and not failures),revision=identity())
    if failures:lines+=["## 未通过检查的文件","",str(failures)]
    put(OUT/"responses.csv",csv_text(generated))
    put(OUT/"traces.csv",csv_text(traces))
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"status.json",json.dumps(status,indent=2)+"\n")
    print("repetition",len(generated),"/160",failures[:3])
    if failures:raise ValueError("repetition audit failed")


if __name__=="__main__":main()
