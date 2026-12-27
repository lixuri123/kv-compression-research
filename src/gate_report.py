"""Offline dev-only replay of the predeclared gate, plus blocked negative controls."""
from collections import Counter, defaultdict
from statistics import mean
import json
import numpy as np

from devpanel import sample, ROOT
from pilot_report import put
from overlap import Decision
from paired import paired

PHASES={"两组发现样本":(0,2),"后续三组":(2,5),"扩大验证":(5,20),"开发复核":(20,50)}
DRAWS=10000


def decision(r):
    d=Decision(int(r["shared"]),int(r["union"]))
    if d.host()!=r["pick"]:raise ValueError("frozen decision mismatch")
    return d.use_attic


def select(rows):
    """The current row needs only the two mask counts. Labels enter only for reporting."""
    by=defaultdict(list)
    for r in rows:by[r["task"]].append(r)
    n=len(rows)
    if not n:raise ValueError("empty set")
    a=np.array([float(r["attic"]) for r in rows])
    k=np.array([float(r["kvzip"]) for r in rows])
    routing=np.array([decision(r) for r in rows])
    v=np.where(routing,a,k)
    tasks=np.array([r["task"] for r in rows])
    rng=np.random.default_rng(122727)
    totals=np.zeros(DRAWS)
    mixing=0
    heterogeneous=0
    for t in sorted(by):
        mask=tasks==t
        m=int(routing[mask].sum())
        b=int(mask.sum())
        if 0<m<b:
            mixing+=1
            heterogeneous+=b
        alt=a[mask]-k[mask]
        assigned=rng.random((DRAWS,b)).argsort(axis=1)[:,:m]
        totals+=k[mask].sum()+alt[assigned].sum(1)
    observed=float(v.mean())
    return dict(n=n,tasks=len(by),choose_attic=int(routing.sum()),mixed_tasks=mixing,mixed_n=heterogeneous,
                route=100*observed,attic=100*float(a.mean()),kvzip=100*float(k.mean()),
                best_fixed=100*float(max(a.mean(),k.mean())),reverse=100*float(np.where(routing,k,a).mean()),
                oracle=100*float(np.maximum(k,a).mean()),within_task_shuffle=100*float(totals.mean())/n,
                shuffle_p=float((1+np.count_nonzero(totals/n>=observed-1e-12))/(DRAWS+1)) if mixing else None,
                agree_vs_oracle=int(np.sum(v==np.maximum(k,a))))


def task_prior(history,observations):
    """Deliberately privileged baseline with task labels but no target assignments from this stage."""
    g=defaultdict(list)
    for r in history:g[r['task']].append(float(r["delta"]))
    if not g or not all(r['task'] in g for r in observations):return None
    return 100*mean(float(r["attic"] if mean(g[r["task"]])>=0 else r["kvzip"]) for r in observations)


def evaluate(items):
    by={r["id"]:r for r in items}
    if len(by)!=len(items) or not set(by)<=set(sample(50)):raise ValueError("dev only")
    out={}
    history=[]
    for name,(left,right) in PHASES.items():
        pool=sample(right,left)
        ready=[by[k] for k in pool if k in by]
        count=Counter(r["id"].rsplit("-",1)[-1] for r in ready)
        common=[r for r in ready if count[r["id"].rsplit("-",1)[-1]]==13]
        data=dict(ready=len(ready),expected=len(pool),registered=len(common))
        if common:
            data.update(select(common))
            data["prior"]=task_prior(history,common)
            if len(common)>=39:
                source=lambda k:{r["id"]:float(r[k]) for r in common}
                chosen={r["id"]:float(r[r["pick"]]) for r in common}
                data["contrasts"]=paired(source("full"),chosen,
                        {"attic":source("attic"),"kvzip":source("kvzip")})
        history+=common
        out[name]=data
    return out


def render(items):
    data=evaluate(items)
    lines=["# 根据位置重合度选择重放方法","",
           "使用[固定的 0.28 分界](../docs/overlap.md)。只在已获得两个原始回答的开发题上进行离线反事实核算。"
           "路由只读取两个掩码，按选中的方法取已保存的对应分数。两种原始回答的生成批宽不同，还需要同批复跑。"
           "仅展示 13 项完整区组。","",
           "|样本|已配对 / 计划|计分题|选 Attic 次数|路由|Attic|KVzip+|反向|上限|按历史题型偏好|题内打乱|切换的题型|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in data.items():
        lead=f"|{k}|{r['ready']} / {r['expected']}|{r['registered']}|"
        if "route" not in r:
            lines.append(lead+"—|"*9)
            continue
        prior="—" if r["prior"] is None else f"{r['prior']:.2f}"
        lines.append(lead+f"{r['choose_attic']}|{r['route']:.2f}|{r['attic']:.2f}|{r['kvzip']:.2f}|"
                     f"{r['reverse']:.2f}|{r['oracle']:.2f}|{prior}|{r['within_task_shuffle']:.2f}|{r['mixed_tasks']}/13|")
    lines+=["","上限逐题查看两个方法的正确答案得分后选高分，仅用于判断还有多少互补空间。历史题型偏好用此前阶段同题型均分更高的方法，"
            "平分选 Attic。题内打乱指每个子任务内部保持路由到两种方法的题数不变，随机重排 10,000 次取均分。"
            "如果同一子任务总选同一种方法，打乱不会改变结果，不能据此证明存在逐文档选择能力。","",
            "[配对统计与区间](gate.json) · [输入掩码和复述分析](replay_disagreement.md)",""]
    put(ROOT/"results"/"gate.md","\n".join(lines))
    put(ROOT/"results"/"gate.json",json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    return data


if __name__=="__main__":
    import csv
    with open(ROOT/"results"/"replay_disagreement.csv") as f:render(list(csv.DictReader(f)))
