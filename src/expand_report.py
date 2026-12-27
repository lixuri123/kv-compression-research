"""Reports restricted to complete task blocks, without averaging unequal coverage."""
from collections import defaultdict
import argparse
from statistics import mean
import json
import numpy as np
from transformers import AutoTokenizer

from packed import local_model
from paired import paired
from audit_masks import require
from pilot_report import put,csv_text
import expand_trial as t
import expand_methods as cfg
from expand_audit import check

OUT=t.OUT
METRICS=("key","joint","full_kl","exact_kl","nll")


def lower_is_better(table,candidate,comparators,field,count=5000):
    """Mean across documents. Each layer or continuation step is not an independent trial."""
    grid=defaultdict(dict)
    for k,z in table.items():
        task,i=k.rsplit("-",1)
        grid[task][int(i)]=[z[arm][field] for arm in [candidate,*comparators]]
    tasks=sorted(grid)
    indices=sorted(grid[tasks[0]])
    require(len(tasks)==13 and all(sorted(group)==indices for group in grid.values()),"unbalanced")
    x=np.array([[grid[task][i] for i in indices] for task in tasks],dtype=np.float64)
    require(np.isfinite(x).all(),"nonfinite")
    s=x.mean((0,1))
    g=s[1:].min()-s[0]
    rng=np.random.default_rng(122727)
    def gain(y):return y[:,1:].min(1)-y[:,0]
    a=[];b=[]
    for start in range(0,count,128):
        block=min(128,count-start)
        within=rng.integers(0,len(indices),(block,len(tasks),len(indices)))
        draw=rng.integers(0,len(indices),(block,len(indices)))
        a.extend(gain(x[np.arange(len(tasks))[None,:,None],within].mean((1,2))))
        b.extend(gain(x.mean(0)[draw].mean(1)))
    return dict(n=len(table),method=candidate,field=field,mean=float(s[0]),
        control=comparators[int(s[1:].argmin())],best=float(s[1:].min()),gain=float(g),
        strata_ci=np.quantile(a,[.025,.975]).tolist(),block_ci=np.quantile(b,[.025,.975]).tolist(),
        opponents={tag:dict(mean=float(s[j+1]),improved=int((x[:,:,j+1]>x[:,:,0]).sum()),
            hurt=int((x[:,:,j+1]<x[:,:,0]).sum())) for j,tag in enumerate(comparators)})


def completed(frame):
    counts=defaultdict(list)
    for key in sorted(frame):counts[key[-3:]].append(key)
    return {key:frame[key] for grp in counts.values() if len(grp)==13 for key in grp}


def summarize(name,data,obs,external):
    text=[f"## {name} · {len(data)}/52 题",""]
    frame=completed(data)
    stats=[];comp=[];tests={};lower={};tasks=[];pub={}
    n=len(frame)
    if not n:return text+["尚无完整区组。",""],stats,comp,tests,lower,tasks,pub
    scores={m:{i:w[m]["score"] for i,w in frame.items()} for m in t.ARMS}
    shown={i:obs[i] for i in frame}
    final=n==52
    text+=[f"使用 {n} 道完整区组题目。分数按 13 个任务等权。","",
       "|方案|得分 %|历史字节 %|位置 %|丢满分 / 新满分|达到上限|真实 K 误差|联合误差|对 Full 的 KL|对同位置的 KL|",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,s in scores.items():
        row=dict(model=name,arm=label,n=n,score=100*mean(s.values()),
            bytes=100*mean(v[label]["payload"]/v["full"]["payload"] for v in frame.values()),
            slots=100*mean(v[label]["slots"]/v["full"]["slots"] for v in frame.values()),
            lost=sum(scores["full"][i]==1 and s[i]<1 for i in frame),
            fixed=sum(scores["full"][i]<1 and s[i]==1 for i in frame),
            maximum=sum(not v[label]["stopped"] for v in frame.values()))
        for measure in METRICS:
            item=[e[label][measure] for e in shown.values() if label in e and measure in e[label]]
            require(len(item) in (0,n),"incomplete metrics")
            row[measure]=mean(item) if item else None
        stats.append(row)
        def num(v):return "—" if v is None else f"{v:.4f}"
        text.append("|{arm}|{score:.2f}|{bytes:.4f}|{slots:.2f}|{lost} / {fixed}|{maximum}|".format(**row)
                 +"|".join(num(row[k]) for k in METRICS[:4])+"|")
        for task in sorted({k.rsplit("-",1)[0] for k in frame}):
            q=[z for k,z in s.items() if k.rsplit("-",1)[0]==task]
            tasks.append(dict(model=name,arm=label,task=task,n=len(q),score=mean(q)*100))
    text+=["","### 同预算的主候选与最强对照","",
        "|主候选|本组最强其他方法|分差 pp|升 / 降|任务内重选 95%|区组重选 95%|",
        "|---|---|---:|---:|---:|---:|"]
    for candidate in cfg.PRIMARY:
        b=candidate.split(".")[0]
        other={m:z for m,z in scores.items() if m!=candidate and m.startswith(b+".")}
        best=max(other,key=lambda k:mean(other[k].values()))
        if final:
            tests[candidate]=paired(scores["full"],scores[candidate],other)
            target=tests[candidate]["against_best"]
            require(abs(target["gain_pp"]-100*(mean(scores[candidate].values())-mean(other[best].values())))<1e-7,"best")
        for method,s in other.items():
            x={i:100*(scores[candidate][i]-s[i]) for i in s}
            result=dict(model=name,n=n,candidate=candidate,control=method,delta=mean(x.values()),
                       up=sum(v>0 for v in x.values()),down=sum(v<0 for v in x.values()),
                       draws=sum(v==0 for v in x.values()),best=int(method==best))
            comp.append(result)
            if method==best:
                ci=lambda k:"[%.2f, %.2f]"%tuple(target[k]) if final else "—"
                text.append("|{candidate}|{control}|{delta:+.2f}|{up} / {down}|".format(**result)+
                             ci("strata_ci")+"|"+ci("block_ci")+"|")
    if final:
        text+=["","### 在相同码字、位置或等字节球面码本上比较实际误差","",
               "差值为最佳对照减去 peak 的绝对误差，正值代表 peak 更好。"
               "对手集合包括 ls、norm、dual、headmean、permutation、neighbor、sphere。","",
               "|分支|指标|均值|最小误差对照|差|任务内重选 95%|区组重选 95%|",
               "|---|---|---:|---|---:|---:|---:|"]
        for b in (64,128):
            tag=f"{b}.code.peak"
            cols=[f"{b}.code.{k}" for k in cfg.FORECAST]
            for field in METRICS:
                v=lower_is_better(shown,tag,cols,field)
                lower[tag+"."+field]=v
                text.append("|{method}|{field}|{mean:.5f}|{control}|{gain:+.5f}|".format(**v)+
                            "[%+.5f, %+.5f]|[%+.5f, %+.5f]|"%tuple(v["strata_ci"]+v["block_ci"]))
        if external:
            import public_paired
            text+=["","### 同题公开预测","",
                "公开 32 倍档为 KVgrad、KVzip+ 和 KVzip。16 倍档还包括 RestoreKV 与 RestoreKV+。"
                "预算宽于本地的结果单列，公开压缩口径和推理环境可能不同。","",
                "|候选|本地 %|公开档|最强公开方法|公开 %|分差 pp|任务内重选 95%|区组重选 95%|",
                "|---|---:|---:|---|---:|---:|---:|---:|"]
            raw={key:{m:z["score"] for m,z in v.items()} for key,v in frame.items()}
            for cand in cfg.PRIMARY:
                for ratio in (16,32):
                    if int(cand.split(".")[0])<ratio:continue
                    item=public_paired.compare(name,raw,external,cand,ratio)
                    pub[cand+"@"+str(ratio)]=item
                    z=item["absolute"]
                    best=z["best"];delta=z["against_best"]
                    text.append(f"|{cand}|{z['scores']['candidate']:.2f}|{ratio} 倍|{best}|{z['scores'][best]:.2f}|"
                        f"{delta['gain_pp']:+.2f}|"+"[%+.2f, %+.2f]|[%+.2f, %+.2f]|"%tuple(
                            delta["strata_ci"]+delta["block_ci"]))
    return text+[""],stats,comp,tests,lower,tasks,pub


def report(rebuild=False):
    init=t.freeze()
    panel=[];alerts=[];total=0
    rows=dict(methods=[],differences=[],details=[],tasks=[],diagnostics=[],files=[])
    detail={};mech={};outside={};progress={}
    public=None
    for name in t.MODELS:
        frame={};extra={};tok=None
        for row in t.subjects():
            if not t.dest(name,row).exists():continue
            if tok is None:tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
            try:
                arms,diag,meta=check(name,row,tok,init,rebuild)
                frame[row["id"]]=arms
                extra[row["id"]]=diag
                rows["files"].append(meta)
                for z in arms.values():
                    rows["details"].append({k:z[k] for k in ("model","id","task","arm","n","slots","payload","limit","gap","stopped","score")})
                for lab,z in diag.items():
                    rows["diagnostics"].append(dict(model=name,id=row["id"],**{k:z.get(k,"") for k in (
                        "arm","oracle","steps","full_kl","exact_kl","nll","match","full_kl_first","key","joint","logit")}))
                total+=len(arms)
            except Exception as ex:alerts.append([name,row["id"],repr(ex)])
        progress[name]=len(frame)
        if len(frame)==52 and public is None:
            import public_matrix
            public=public_matrix.load()
        text,stats,tests,ci,metrics,sub,pub=summarize(name,frame,extra,public)
        panel+=text
        rows["methods"]+=stats;rows["differences"]+=tests;rows["tasks"]+=sub
        detail[name]=ci;mech[name]=metrics;outside[name]=pub
    audit=dict(records=total,expected=init["expected"],subjects=progress,issues=alerts,rebuilt=rebuild,
            complete=(total==init["expected"] and not alerts),code=init["code"])
    lines=["# 四组新开发题上的实际压缩与误差验证","",
       f"通过核对 {total:,}/{init['expected']:,} 条独立生成记录。每种模型 52 题，每题 44 个分支。"
       "只用完整的 13 题区组计算均分。每个模型满 52 题后单独做 5,000 次任务内和序号区组重抽样。"
       "两个模型共享题目，逐个头和逐个 token 都不增加独立样本数。","",
       "真实 K 误差保留原始 V，联合误差同时量化 K 和 V。两者相对于相同选位的历史读取。"
       "轨迹 KL 跟随本模型完整缓存的最多 12 个实际生成 token，比对各候选与完整缓存、同一选位的额外 BF16 参照。"
       "每道题先取均值，再按题等权。BF16 诊断参照没有进入分数竞争。","",
       "[协议](../../docs/expand_cpu.md) · [核验](audit.json) · [分任务](tasks.csv) · [逐题](details.csv) · "
       "[指标](diagnostics.csv) · [分差](differences.csv) · [分数区间](intervals.json) · "
       "[误差区间](mechanism.json) · [外部比较](public.json)",""]
    if alerts:panel.append(str(alerts))
    for key,data in rows.items():put(OUT/(key+".csv"),csv_text(data))
    for key,data in (("audit",audit),("intervals",detail),("mechanism",mech),("public",outside)):
        put(OUT/(key+".json"),json.dumps(data,indent=2,allow_nan=False)+"\n")
    put(OUT/"report.md","\n".join(lines+panel)+"\n")
    print(audit)
    if alerts:raise ValueError("audit")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rebuild",action="store_true")
    report(ap.parse_args().rebuild)
