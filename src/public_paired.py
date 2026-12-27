"""Pair the screened public baselines to the same development documents only."""
from collections import defaultdict
from statistics import mean
import json
import numpy as np
from transformers import AutoTokenizer

import public_matrix
import cpu_replication as rep
from paired import paired
from replication_report import audit
from audit_masks import require
from devpanel import sample,ROOT
from packed import local_model
from pilot_report import put,csv_text

OUT=ROOT/"results"/"replication"
# Public methods with actually released predictions, at the recorded retention.
METHODS={16:("RestoreKV_plus","RestoreKV","kvgrad","kvzip_plus","kvzip"),32:("kvgrad","kvzip_plus","kvzip")}
TARGETS=(("20x.replay.rot44",16),("32x.replay.rot44",32),("32x.replay.rot44",16),
         ("32x.replay.rot33",32),("64.v22",32),("64.v22",16))


def compare(name,frame,raw,candidate,reference):
    ids=sorted(frame)
    if set(ids)-set(sample(50)):raise ValueError("development only")
    def take(model,tag,r):
        src=raw[model,tag,1./r][1]
        return {k:src[k] for k in ids}
    left={k:frame[k]["full"] for k in ids}
    right=take(name,"no_press",1)
    method={k:frame[k][candidate] for k in ids}
    controls={tag:take(name,tag,reference) for tag in METHODS[reference]}
    own=paired(left,method,controls)
    def shifted(x,ctrl):return {k:(x[k]-ctrl[k]+1)/2 for k in ids}
    normalized=paired({k:1. for k in ids},shifted(method,left),{k:shifted(v,right) for k,v in controls.items()})
    adj={k:[2*i for i in v] if isinstance(v,list) else v*2 for k,v in normalized["against_best"].items()}
    return dict(absolute=own,adjusted=adj,external_full=100*mean(right.values()),
               changed_full=sum(left[k]!=right[k] for k in ids),
               both_correct=sum(left[k]==right[k]==1 for k in ids))


def replication_obs(name):
    init=rep.freeze()
    groups=defaultdict(list)
    for row in rep.jobs():
        if rep.path(name,row).exists():groups[row["id"][-3:]].append(row)
    ids=[r for g in groups.values() if len(g)==13 for r in g]
    if not ids:return {}
    tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
    observations={}
    for r in ids:
        data=audit(name,r,tok,init)
        for key,ratio in TARGETS:
            f=int(key.split(".")[0].rstrip("x"))
            require(data[key]["payload"]*f<=data["full"]["payload"] and f>=ratio,"size exceeds reference")
        observations[r["id"]]={k:v["score"] for k,v in data.items()}
    return observations


def report():
    raw=public_matrix.load()
    lines=["# 同一道题上的外部预测比较","",
            "[数据核验与链接](../../docs/public_matrix.md) · [本地复算](report.md) · [全部区间](public.json) · [分差](public.csv)","",
            "本地为 CPU FP32 预填与解码、BF16 缓存及压紧存储。外部使用 NVIDIA KVPress 公布的逐题结果。"
            "所有条目只按本地开发题编号配对。32 倍的同标称预算没有公开的 RestoreKV+ 输出，另将 16 倍档作为更宽预算的参照。"
            "压缩分母和小数取整、模型或提示版本、解码数值类型、额外恢复成本都有可能不同。"
            "此处只比较这些公开输出，不能推断同硬件成本、相同算法条件或公开榜单排名。","",
            "原始差取本地得分减公开最强压缩得分。校正差为两边分别减去各自 Full 后再相减，只做敏感性分析。"
            "两者的均值差都使用相同 13 个任务、相同题号。在每次重抽样内重新选择最强的公开压缩基线。"
            "前三组是开发复核，区间只在 39 题齐全时给出。","",""]
    table=[];all_results={}
    for name in rep.bank.MODELS:
        obs=replication_obs(name)
        lines+=[f"## {name} · {len(obs)}/39 题",""]
        if not obs:continue
        results={}
        for candidate,other in TARGETS:
            result=compare(name,obs,raw,candidate,other)
            results[candidate+"@"+str(other)]=result
            main=result["absolute"]
            best=main["best"]
            if (candidate,other)==TARGETS[0]:
                lines+=[f"本地 Full 为 {main['scores']['full']:.2f}，公开 Full 为 {result['external_full']:.2f}。"
                         f"两侧 Full 的分数在 {result['changed_full']} 道题上不一致。","",
                         "|本地方案|本地得分|公开档|该档最强公开对照|公开得分|原始差 pp|校正差 pp|原始差任务内 95%|原始差区组 95%|",
                         "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
            a=main["against_best"]
            ci=lambda v:"[%+.2f, %+.2f]"%tuple(v) if len(obs)==39 else "—"
            diff=dict(model=name,n=len(obs),candidate=candidate,score=main["scores"]["candidate"],
                      budget=other,best=best,external=main["scores"][best],raw=a["gain_pp"],
                      adjusted=result["adjusted"]["gain_pp"],local_full=main["scores"]["full"],public_full=result["external_full"])
            table.append(diff)
            lines.append("|{candidate}|{score:.2f}|{budget} 倍|{best}|{external:.2f}|{raw:+.2f}|{adjusted:+.2f}|".format(**diff)
                    +ci(a["strata_ci"])+"|"+ci(a["block_ci"])+"|")
        if len(obs)==39:all_results[name]=results
        lines+=[""]
    put(OUT/"public.md","\n".join(lines)+"\n")
    put(OUT/"public.csv",csv_text(table))
    put(OUT/"public.json",json.dumps(all_results,indent=2,allow_nan=False)+"\n")
    print("complete blocks only",[(r["model"],r["n"],r["score"],r["external"]) for r in table if r["candidate"]=="32x.replay.rot44"])


if __name__=="__main__":report()
