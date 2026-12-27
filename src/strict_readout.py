"""Sensitivity of substring-based RULER scoring to extra guesses and partial words.

Read only development outputs from complete 13-question blocks. Do not use this
diagnostic in decoding, intervention selection or the primary leaderboard score.
"""
from collections import Counter,defaultdict
import csv
import json
import re
from statistics import mean
from pathlib import Path
from devpanel import ROOT,sample
from audit_masks import ARCH,require
from pilot_report import csv_text,put
from grade import score


OUT=ROOT/"results"/"strict"
# Require an integer-shaped candidate longer than a typical list index.
# Consume wrong-length numbers too, so a wrong 6- or 8-digit guess cannot be skipped.
NUMBER=re.compile(r"(?<![\w.])(?:[+-]?[0-9]{4,})(?!\w|\.[0-9])")
UUID=re.compile(r"(?<![\w-])[0-9a-f]{2,}(?:-[0-9a-f]{2,}){2,}(?![\w-])")
RECORD=re.compile(r"One of the special magic (?:numbers|uuids) for (.+?) is: ([0-9a-f-]+)\.")
PRIMARY={
    "anchors":("full","64.both4","128.exact22","128.same","128.both4","128.norm","128.dual"),
    "anchor_repeat":("full","64.both4","128.exact22","128.same","128.both4","128.norm","128.dual"),
    "replication":("full","20x.replay.rot44","32x.replay.rot44","32x.replay.bf16","64.v22","64.v32"),
    "replay_fit":("full","64.code.peak","128.code.ls","128.code.norm","128.code.dual","128.code.peak"),
    "expand_cpu":("full","20.ref.rot44","32.ref.rot44","64.code.peak","128.code.peak","128.code.norm","128.code.dual")
}
PUBLIC=("no_press@1","RestoreKV_plus@16","kvgrad@32")


def key_bindings(row):
    if row["task"]!="niah_multiquery":return {}
    keys={k.lower():v for k,v in RECORD.findall(row["context"]) if k in row["question"] and v in row["answers"]}
    require(Counter(keys.values())==Counter(row["answers"]),"multiquery targets")
    return keys


def bindings(body,keys):
    """Identify only one-key one-value labelled lines. Do not guess assignments."""
    seen={}
    for line in body.splitlines():
        names=[k for k in keys if k in line]
        vals=NUMBER.findall(line)
        if len(names)==1 and len(vals)==1:seen.setdefault(names[0],vals[0])
    return len(seen),sum(keys[k]!=v for k,v in seen.items())


def word(body,ref,keep_hyphens=False):
    edge=r"[\w-]" if keep_hyphens else r"\w"
    return bool(ref and re.search("(?<!"+edge+")"+re.escape(ref)+"(?!"+edge+")",body))


def rescore(row,pred,keys=None):
    body=pred.lower().strip()
    refs=[v.lower() for v in row["answers"]]
    task=row["task"]
    base=score(row,pred)
    result=dict(score=base,careful=0.,needle=int(task.startswith("niah_")),first=0.,perfect=0,
                extra=0,wrong=0,assigned=0,misbound=0,guesses=0)
    if result["needle"]:
        code=task.endswith("_3")
        candidates=(UUID if code else NUMBER).findall(body)
        require(all((UUID if code else NUMBER).fullmatch(v) for v in refs),"reference format")
        k=len(refs)
        hits=sum((Counter(candidates[:k])&Counter(refs)).values())
        count=sum((Counter(candidates)&Counter(refs)).values())
        labels,bad=bindings(body,key_bindings(row) if keys is None else keys)
        result.update(careful=hits/k,first=hits/k,perfect=int(Counter(candidates)==Counter(refs)),
                  extra=max(0,len(candidates)-k),wrong=len(candidates)-count,
                  assigned=labels,misbound=bad,guesses=len(candidates))
    else:
        hits=[word(body,ref,task in ("cwe","fwe","vt")) for ref in refs]
        result["careful"]=float(any(hits)) if task.startswith("qa_") else mean(hits)
    return result


def completed(folder,name,dev):
    groups=defaultdict(list)
    for i,r in dev.items():
        path=ROOT/"results"/folder/"raw"/(name+"_"+i+".jsonl")
        if path.exists():groups[i[-3:]].append((i,path))
    keep={i:f for g in groups.values() if len(g)==13 for i,f in g}
    if not keep:return {}
    out={}
    for i,f in sorted(keep.items()):
        data=[json.loads(line) for line in f.read_text().splitlines()]
        v={z.get("arm",z.get("label")):z for z in data}
        require(len(v)==len(data) and set(PRIMARY[folder])<=set(v),"missing control")
        require(not out or set(next(iter(out.values())))==set(v),"mismatched arms")
        for k,y in v.items():
            require(y["id"]==i and y["model"]==name and y["split"]=="dev"
              and y["task"]==dev[i]["task"] and score(dev[i],y["pred"])==y["score"],"observation")
        out[i]={k:y["pred"] for k,y in v.items()}
    return out


def public_rows(ids):
    """Verify prediction file hashes and order. Only return requested dev rows."""
    from public_fetch import MATRIX,project,experiments,QWEN,fingerprint
    from leaderboard import signatures
    if not ids:return {}
    require(not ids-set(sample(9)),"unexpected public subjects")
    schema=signatures()
    external=defaultdict(dict)
    files=json.loads((MATRIX/"manifest.json").read_text())
    for alias,method,folder in experiments():
        ratio={"0.00":1,"0.94":16,"0.97":32}[folder]
        tag=method+"@"+str(ratio)
        name="Qwen3-8B" if alias==QWEN else "Meta-Llama-3.1-8B-Instruct"
        path=project((alias,method,folder))
        fp=MATRIX/path/"predictions.csv"
        require(fingerprint(fp.read_bytes())==files[path]["files"]["predictions.csv"],"public hash")
        with fp.open(newline="") as f:
            for z,(k,key,_) in zip(csv.DictReader(f),schema,strict=True):
                if k not in ids:continue
                require((z["task"],z["question"],z["answer_prefix"],int(z["max_new_tokens"]),z["answer"])==key,"public order")
                external[name,k][tag]=z["predicted_answer"]
    return external


def digest(model,panel,dev,predicted,anomalies):
    """Average per document on identical support. Pairwise comparisons use full blocks."""
    arms=sorted(next(iter(predicted.values())))
    def group(tag):return tag.rsplit("-",1)[0]
    n=len(predicted)
    ids=sorted(predicted)
    require(len({group(k) for k in ids})==13 and n%13==0,"unbalanced")
    entries=defaultdict(list)
    for k in ids:
        row=dev[k]
        keys=key_bindings(row)
        require(set(predicted[k])==set(arms),"arms")
        for arm,body in predicted[k].items():
            z=rescore(row,body,keys)
            entries[arm].append(z)
            if z["score"]!=z["careful"] or z["misbound"] or (z["needle"] and z["score"]==1 and not z["perfect"]):
                anomalies.append(dict(model=model,panel=panel,id=k,arm=arm,**z))
    rows=[]
    for arm in arms:
        z=entries[arm];needle=[v for v in z if v["needle"]]
        require(len(needle)==n//13*8,"needle coverage")
        rows.append(dict(model=model,panel=panel,arm=arm,docs=n,ids=" ".join(sorted({k[-3:] for k in ids})),
          score=100*mean(v["score"] for v in z),careful=100*mean(v["careful"] for v in z),
          down=sum(v["careful"]<v["score"] for v in z),up=sum(v["careful"]>v["score"] for v in z),
          niah=len(needle),official_needle=100*mean(v["score"] for v in needle),
          first=100*mean(v["first"] for v in needle),perfect=100*mean(v["perfect"] for v in needle),
          extra=sum(v["extra"]>0 for v in needle),wrong=sum(v["wrong"]>0 for v in needle),
          assigned=sum(v["assigned"] for v in needle),misbound=sum(v["misbound"] for v in needle)))
    return rows


def report():
    dev=sample(9)
    todo=[(name,f,completed(f,name,dev)) for name in ARCH for f in PRIMARY]
    ids=set(k for _,_,panel in todo for k in panel)
    external=public_rows(ids)
    lines=["# 子串评分的稳健性复查","",
      "主结果仍用 NVIDIA KVPress 的评分。下表仅纳入本地已整组生成的 13 任务区组，公开预测按完全相同的题号取出。"
      "分数为百分制。重复面板不叠加为独立样本。","",
      "较严格的补充评分要求数字和 UUID 只在前 k 个候选中计分，k 为所需答案数，重复也占名额。"
      "问答别名和词表要求完整词边界。NIAH 的无多答满分还要求全部提取的值与目标一致，无额外或重复值。"
      "键值错配只数多键查询中单行一个目标键和一个数字的首次绑定，分母是可解析的绑定数。"
      "这些规则有意保守，未覆盖的解释文字、别名或复杂排版仍须人工核对。"
      "例如 qa_1-327 的参考是 skateboard，回答 skateboarding 可以表达正确含义，完整词边界会将其判错。"
      "表格按值的集合计分，键值绑定另外诊断。0 / 0 表示没有可识别绑定。","",
      "[程序](../../src/strict_readout.py) · [所有方法](methods.csv) · [需复查的题号](exceptions.csv)",""]
    entries=[];differences=[]
    for name,panel,data in todo:
        if not data:continue
        ref={k:external[name,k] for k in data}
        lines += [f"## {name} · {panel} · {len(data)} 题","",
             "|方法|标准|较严格|降 / 升|NIAH 标准|前 k 个|无多答满分|键值错配|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for source,tags,collection in [(panel,PRIMARY[panel],data),("public_"+panel,PUBLIC,ref)]:
            rows=digest(name,source,dev,collection,differences)
            entries+=rows
            selected={r["arm"]:r for r in rows}
            for tag in tags:
                r=selected[tag]
                lines.append("|{arm}|{score:.2f}|{careful:.2f}|{down} / {up}|{official_needle:.2f}|{first:.2f}|"
                    "{perfect:.2f}|{misbound} / {assigned}|".format(**r))
        lines.append("")
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"methods.csv",csv_text(entries))
    put(OUT/"exceptions.csv",csv_text(differences))
    info=dict(panel_method_pairs=len(entries),exceptions=len(differences),unique_documents=len(ids))
    put(OUT/"audit.json",json.dumps(info,indent=2)+"\n")
    print(info)


if __name__=="__main__":report()

