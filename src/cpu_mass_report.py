"""Cross-check CPU diagnostic arms and traces separately from the GPU panel."""
from dataclasses import asdict
import json
from statistics import mean
import numpy as np
import torch
from transformers import AutoTokenizer
import cpu_mass as cm
from cpu_mass import OUT,MODELS,ARMS,FREE,TRACE,BUDGETS,dest,subjects,label,ROOT
from pilot_report import read,put,csv_text
from audit_masks import ARCH,require
from packed import local_model,template,pack_context,pack_ids
from public_errors import audit
from grade import score
from candidates import select


def verify(model,row,tok,sig):
    l,h=ARCH[model]
    r=read(dest(model,row))
    require([v["arm_index"] for v in r]==FREE,"free arms")
    pr,su=template(tok)
    doc=pack_context(row["context"],tok,pr)
    n=len(doc)+len(pr)
    q=pack_ids(row["question"],tok)+su+pack_ids(row["answer_prefix"],tok)
    x,meta=cm.bank.read(model,row,pr,doc)
    fields=[];observed=[]
    file=OUT/"traces"/(label(model,row)+".npz")
    with np.load(file,allow_pickle=False) as data:
        require(int(data["n"])==n and int(data["extra"])==8 and int(data["qlen"])==len(q),"context")
        masks=np.unpackbits(data["masks"],axis=-1,bitorder="little")
        require(masks.shape[:3]==(3,l,h) and not masks[...,n+8:].any(),"shape")
        for m,b in zip(masks,BUDGETS,strict=True):
            expected=select(x["kvzip"],l*h*(round(b*n)-int(b<1)*8)).numpy()
            require(np.array_equal(m[...,:n],expected) and (m[...,n:n+8]==(b<1)).all(),"rank match")
        del x
        check=data["checks"]
        require(check.shape[1]==3 and check[:,0].sum()==l*h*len(ARMS) and check[:,1:].max()<2e-5,"bias")
        require(float(data["gap"])<.002,"HF agreement")
        ids=data["tokens"]
        w=data["mass"]
        prob=data["trace"]
        t=r[0]["n_gen"]
        require(ids.shape[0]==len(ARMS) and t<=ids.shape[1]<=row["max_new"],"shape")
        require((ids[TRACE]==ids[:1]).all() and w.shape==(t-1,l,3,2) and prob.shape==(t,3,3),"trace")
        require(np.isfinite(prob).all() and prob[:,:,0].max()<=0 and prob[:,:,1].min()>-.001 and
                np.abs(prob[:,0,1]).max()<.0001 and abs(prob[:,:,2]).max()<=1.0001,"probability")
        require(np.isfinite(w).all() and w.min()>=0 and w.sum(-1).max()<=1.0001,"weights")
        for i,b in enumerate(BUDGETS):
            qmass,amass=w[:,:,i].mean((0,1))
            fields.append(dict(model=model,id=row["id"],keep=b,question=qmass,answer=amass,
                          source=1-qmass-amass,kl=prob[:,i,1].mean(),nll=-prob[:,i,0].mean(),
                          seen=prob[1:,i,2].mean(),hf_error=float(data["gap"]),error=check[:,1:].max()))
        for v in r:
            j=v["arm_index"]
            a=ARMS[j]
            require(v["model"]==model and v["id"]==row["id"] and v["split"]=="dev" and
                    v["task"]=="cwe" and v["revision"]==sig and v["digest"]==meta["digest"],"identity")
            require(v["n_ctx"]==n and v["trace"]==str(file.relative_to(ROOT)) and
                    v["payload_bytes"]==l*h*512*round(a.keep*n),"size")
            require(all(v[k]==s for k,s in asdict(a).items()) and 1<=v["n_gen"]<=ids.shape[1],"action")
            pred=tok.decode(ids[j,:v["n_gen"]].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
            require(pred==v["pred"] and score(row,pred)==v["score"],"grade")
            diag=audit(row,pred)
            observed.append(dict(model=model,id=row["id"],keep=a.keep,action=a.action,score=v["score"],
                        parsed=diag["numbered"],repeats=diag.get("repeat"),target=diag.get("repeated_target"),
                        current=diag["matched_current"],demo=diag["matched_demo"],length=v["n_gen"]))
    return observed,fields


def main():
    sig=cm.freeze()["revision"]
    records=[];traces=[];errors=[]
    for m in MODELS:
        tok=None
        for row in subjects():
            if not dest(m,row).is_file():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(m),local_files_only=True)
            try:
                a,b=verify(m,row,tok,sig)
                records.extend(a);traces.extend(b)
            except Exception as e:errors.append([label(m,row),repr(e)])
    stat=dict(free=len(records),traces=len(traces),issues=errors,revision=sig,
              complete=(len(records)==160 and len(traces)==30 and not errors))
    lines=["# 生成历史依赖的独立 CPU 复算","",
           f"核对了 {len(records)}/160 条独立生成及 {len(traces)}/30 份同前缀观测。"
           "每模型最多 5 题。正文预填与重放采用 CPU FP32，已存位置为 BF16。"
           "此处按位置数计费。只在生成阶段改变问题和回答历史的注意力。"
           "每个干预的分差均相对同一预算内的原设定。编号不完整的样本只计分，不估算词级重复率。","",
           "[对照方案](../../docs/cpu_mass.md) · [逐题数据](responses.csv) · [跟随完整缓存生成的记录](traces.csv)",""]
    for m in MODELS:
        s=[x for x in records if x["model"]==m]
        if not s:continue
        lines += [f"## {m}","",f"已复核 {len(s)//16} 题。","",
                  "|保留|干预|分数 %|变化 pp|完整编号|平均重复词位|平均长度|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for b in BUDGETS:
            block=[r for r in s if r["keep"]==b]
            base=mean(r["score"] for r in block if r["action"]=="base")
            for a in ARMS:
                if a.keep!=b or a.forced:continue
                z=[r for r in block if r["action"]==a.action]
                p=mean(v["score"] for v in z)
                dup=[v["repeats"] for v in z if v["parsed"]]
                d=f"{mean(dup):.2f}" if dup else "—"
                lines.append(f"|{b:.2%}|{a.action}|{p*100:.2f}|{(p-base)*100:+.2f}|{len(dup)}/{len(z)}|{d}|{mean(i['length'] for i in z):.1f}|")
        lines+=["","|保留|正文与恢复|问题|已生成|已出现 token 概率|相对完整 KL|完整答案 NLL|",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for b in BUDGETS:
            z=[r for r in traces if r["model"]==m and r["keep"]==b]
            f=[f"{mean(float(r[k]) for r in z):.2%}" for k in ("source","question","answer","seen")]
            f+=[f"{mean(float(r[k]) for r in z):.4f}" for k in ("kl","nll")]
            lines.append(f"|{b:.2%}|"+"|".join(f)+"|")
        lines.append("")
    if errors:lines.append(str(errors))
    put(OUT/"status.json",json.dumps(stat,indent=2)+"\n")
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"responses.csv",csv_text(records));put(OUT/"traces.csv",csv_text(traces))
    print(stat)
    if errors:raise ValueError("audit failed")


if __name__=="__main__":main()
