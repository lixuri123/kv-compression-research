"""Check failures on public results, using only project development subjects."""
from collections import Counter
import csv
import json
import re
from statistics import mean

import numpy as np

import public_matrix
from public_fetch import experiments,MATRIX,project,QWEN
from devpanel import ROOT,sample,MODEL
from study_plan import SECOND
from pilot_report import put,csv_text

WORD=re.compile(r"[^\W\d_]+(?:[-'’]+[^\W\d_]+)*",re.UNICODE)
NUMBER=re.compile(r"(?<!\w)(10|[1-9])\s*[.)：:]\s*")


def numbered_list(s):
    pairs=re.findall(r'(?<!\w)(\d+)\.\s+(\S+)',s)
    if [int(i) for i,k in pairs]!=list(range(1,1+len(pairs))): raise ValueError("numbering")
    terms=[v.casefold() for i,v in pairs]
    if not all(WORD.fullmatch(k) for k in terms): raise ValueError("unexpected word")
    return terms


def answers(pred):
    # Only count fully numbered 1..10 lists. For malformed answers report
    # separately, without imputing a number of occurrences or changing the score.
    parts=list(NUMBER.finditer(pred))
    if [int(m[1]) for m in parts[:10]]!=list(range(1,11)):return None
    out=[]
    for i,start in enumerate(parts[:10]):
        end=parts[i+1].start() if i+1<len(parts) else len(pred)
        token=WORD.search(pred[start.end():end])
        if not token:return None
        out.append(token[0].casefold())
    return out


def labels(row):
    if row["task"]!="cwe" or row["split"]!="dev":raise ValueError("CWE dev only")
    parts=row["context"].splitlines()
    if len(parts)!=5 or parts[0]!=parts[3]:raise ValueError("not a single demonstration")
    demo=numbered_list(parts[1])
    attempt=answers(parts[2])
    active=numbered_list(parts[4])
    ref={t.casefold() for t in row["answers"]}
    if not attempt or len(attempt)!=len(ref) or len(ref)!=10:raise ValueError("unexpected answer shape")
    if set(Counter(demo).most_common(10))!=set((k,Counter(demo)[k]) for k in attempt):
        raise ValueError("demo mismatch")
    if set(k for k,v in Counter(active).most_common(10))!=ref:raise ValueError("active reference mismatch")
    # Exclude terms that legitimately appear in the new input.
    return ref,set(active),set(demo)-set(active),set(attempt)-set(active)


def audit(row,pred):
    target,current,example,prior=labels(row)
    predset={m.casefold() for m in WORD.findall(pred)}
    slots=answers(pred)
    a=dict(label_count=len(target),matched_current=len(predset&target),matched_demo=len(predset&prior),
           matched_demo_all=len(predset&example),numbered=int(slots is not None))
    if slots is None:return a
    data=Counter()
    seen=set()
    a["repeated_target"]=0
    for w in slots:
        if w in seen:
            k="repeat"
            a["repeated_target"]+=int(w in target)
        elif w in target:k="correct"
        elif w in current:k="wrong_current"
        elif w in prior:k="demo_answer"
        elif w in example:k="other_demo_word"
        else:k="other"
        seen.add(w)
        data[k]+=1
    for item in ("repeat","correct","wrong_current","demo_answer","other_demo_word","other"):
        a[item]=data[item]
    a["repeat_positions"]=[int(w in slots[:i]) for i,w in enumerate(slots)]
    if sum(data.values())!=10:raise AssertionError("slot accounting")
    return a


def summarize(rows):
    parsed=[r for r in rows if r["numbered"]]
    return dict(n=len(rows),official=100*mean(r['score'] for r in rows),
                repeat_targets=sum(r["repeated_target"] for r in parsed),
                repeat_positions=[sum(r["repeat_positions"][i] for r in parsed) for i in range(10)],
                n_demo=sum(r["matched_demo"]>0 for r in rows),n_many_demo=sum(r['matched_demo']>=3 for r in rows),
                n_valid=len(parsed),n_repeated=sum(r["repeat"]>0 for r in parsed),
                slots={k:sum(r[k] for r in parsed) for k in
                       ("correct","repeat","wrong_current","demo_answer","other_demo_word","other")})


def cwe(matrix):
    dev={k:r for k,r in sample(50).items() if r["task"]=="cwe"}
    results=[]
    details=[]
    for spec in experiments():
        model=MODEL if spec[0]==QWEN else SECOND
        method=spec[1]
        keep=1-public_matrix.DISCARD[spec[2]]
        lookup=matrix[model,method,keep][1]
        batch=[]
        # Signatures and source order were already checked by public_matrix.load.
        with (MATRIX/project(spec)/"predictions.csv").open(newline="") as f:
            for i,v in enumerate(r for r in csv.DictReader(f) if r["task"]=="cwe"):
                k=f"cwe-{i:03d}"
                if k not in dev:continue
                batch.append(dict(model=model,method=method,keep=keep,id=k,score=lookup[k],
                                  **audit(dev[k],v["predicted_answer"])))
        if len(batch)!=50:raise ValueError("missing development subjects")
        details+=batch
        results.append(dict(model=model,method=method,keep=keep,**summarize(batch)))
    return results,details


def bootstrap(x):
    # x[task, same-index group]. Paired contrasts share the same resample.
    rng=np.random.default_rng(122727)
    ids=rng.integers(0,x.shape[1],size=(5000,x.shape[1]))
    q=np.quantile(x.mean(0)[ids].mean(1),[.025,.975])
    return [float(x.mean()*100),*list(100*q)]


def contrast(matrix):
    dev=sample(50)
    tasks=sorted({r["task"] for r in dev.values()})
    ix=sorted({k.rsplit("-",1)[1] for k in dev})
    if len(tasks)!=13 or len(ix)!=50:raise AssertionError("block shape")
    out={}
    for m,k,p in (("kvzip",.03125,"kvzip_plus"),("kvzip",.0625,"kvzip_plus"),
                  ("RestoreKV",.0625,"RestoreKV_plus")):
        vals=[]
        for model in (MODEL,SECOND):
            x=matrix[model,p,k][1]
            y=matrix[model,m,k][1]
            vals.append(np.array([[x[t+"-"+i]-y[t+"-"+i] for i in ix] for t in tasks]))
        out[m+"_"+str(k)]=dict(first=bootstrap(vals[0]),second=bootstrap(vals[1]),
                                 interaction=bootstrap(vals[0]-vals[1]))
    return out


def main():
    matrix=public_matrix.load()
    effects=contrast(matrix)
    summary,details=cwe(matrix)
    lines=["# 已公开对照中的错误类型","","[公开预测核对](../docs/public_matrix.md)后只分析本地开发集序号。"
           "每种模型 13 项各 50 题，未查看本地确认集对应的逐题结果。","",
           "## 相同方法的 Plus 版本能增加多少分","",
           "相同预算下用 Plus 版本减基础版本。区间为按同序号整体重抽样 5,000 次的配对 95% 区间。"
           "最后一列比较两种模型上的变化幅度。不同方法可能使用不同权重和推理配置，只能比较已发布系统。","",
           "|比较和保留比例|Qwen3-8B 分差 pp|Llama-3.1-8B 分差 pp|前者减后者 pp|",
           "|---|---:|---:|---:|"]
    for key,d in effects.items():
        method,frac=key.split("_")
        def fmt(values):
            a,b,c=values
            return f"{a:+.2f} [{b:+.2f}, {c:+.2f}]"
        lines.append(f"|{method} {float(frac)*100:g}%|{fmt(d['first'])}|{fmt(d['second'])}|{fmt(d['interaction'])}|")
    lines+=["","## 高频词统计中的示例干扰与重复","",
            "CWE 的正文先展示一份 190 词的示例、问题和答案，接着是需要统计的 630 词新列表。"
            "下表的示例串只计示例答案中出现且新列表里没有的词。检查完整回答里的独立词，排除两份列表共有词。"
            "逐槽诊断限能识别出编号 1 到 10 的回答。每个编号取首个词，二次出现优先归为重复。"
            "十个槽的正确、重复、示例答案、示例其他词、新表低频词和其他互斥且总和等于可解析题数的 10 倍。"
            "官方分数仍按原始子串规则计算，诊断不改变成绩。","",
            "|模型|方法|保留|得分|含示例串题数 / 50|含 ≥3 个示例串|完整编号|有重复|正确槽|重复槽|示例答案|示例其他|新表低频|其他|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(summary,key=lambda t:(t["model"]!=MODEL,-t["keep"],-t["official"])):
        b=r["slots"]
        m="Qwen" if r["model"]==MODEL else "Llama"
        lines.append(f"|{m}|{r['method']}|{r['keep']:.3%}|{r['official']:.1f}|{r['n_demo']}|{r['n_many_demo']}|"
            f"{r['n_valid']}|{r['n_repeated']}|{b['correct']}|{b['repeat']}|{b['demo_answer']}|"
            f"{b['other_demo_word']}|{b['wrong_current']}|{b['other']}|")
    lines+=["","### 保留 6.25% 的 RestoreKV+ 分位置检查",""]
    for r in summary:
        if r['method']!="RestoreKV_plus":continue
        pos="、".join(str(x) for x in r["repeat_positions"])
        lines.extend([f"{r['model']} 的 {r['slots']['repeat']} 个重复位置中，有 {r['repeat_targets']} 个重复了目标词。"
                      f"第 1 到 10 位发生重复的题数依次为 {pos}。",""])
    lines+=["","逐槽统计受格式、拼写及输出语言影响。示例词与错误同现不能证明错误由示例导致。"
            "示例和目标标记不用于选位。要验证因果关系，需要同预算地交换示例与其他区段的 KV，并设置等长对照。",""]
    put(ROOT/"results"/"public_errors.csv",csv_text(details))
    put(ROOT/"results"/"public_errors.json",json.dumps(dict(summary=summary,effects=effects),indent=2)+"\n")
    put(ROOT/"results"/"public_errors.md","\n".join(lines))
    print("development rankings",len(details))
    for r in summary:
        if r["method"] in ("no_press","RestoreKV_plus"):print(r)


if __name__=="__main__":main()
