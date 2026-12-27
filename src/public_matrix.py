"""Pinned, externally published scores. Do not tune on project confirmation examples."""
import csv
import json
from collections import defaultdict
from statistics import mean

import yaml

from devpanel import sample, ROOT, MODEL
from grade import score
from leaderboard import signatures
from public_fetch import REV, MATRIX, RESOURCES, project, url, matches, fingerprint, experiments, QWEN
from pilot_report import put
from study_plan import SECOND
from ruler_data import TASKS
from paired import paired

DISCARD={"0.00":0.,"0.94":.9375,"0.97":.96875}


def validate(spec,source,files):
    here=MATRIX/project(spec)
    reg=files[project(spec)]
    catalog=here/"index.json"
    assert reg["url"]==url(spec) and fingerprint(catalog.read_bytes())==reg["list_sha"]
    info={rec["path"]:rec for rec in json.loads(catalog.read_text())}
    for file in RESOURCES:
        raw=(here/file).read_bytes()
        if not matches(raw,info[project(spec)+"/"+file]) or fingerprint(raw)!=reg["files"][file]:
            raise ValueError(f"wrong upstream artifact {spec} {file}")
    alias,method,folder=spec
    config=yaml.safe_load((here/"config.yaml").read_text())
    for key,value in (("model",alias.replace("--","/")),("press_name",method),
                      ("compression_ratio",DISCARD[folder]),("dataset","ruler"),
                      ("query_aware",False),("fraction",1.)):
        if config[key]!=value:raise ValueError((key,config[key],spec))
    if str(config["data_dir"])!="4096":raise ValueError("unexpected length")
    gold={k:v["string_match"] for k,v in json.loads((here/"metrics.json").read_text()).items()}
    if set(gold)!=set(TASKS): raise ValueError("wrong tasks")
    tasks=defaultdict(list)
    results={}
    with (here/"predictions.csv").open(newline="") as f:
        for r,(sid,expected,answers) in zip(csv.DictReader(f),source,strict=True):
            key=(r["task"],r["question"],r["answer_prefix"],int(r["max_new_tokens"]),r["answer"])
            if expected!=key or float(r["compression_ratio"])!=DISCARD[folder]:
                raise ValueError("subject mismatch "+sid+" "+str(spec))
            val=score(dict(answers=answers,task=r["task"]),r["predicted_answer"])
            tasks[r["task"]].append(100*val)
            results[sid]=val
    difference=max(abs(mean(v)-gold[t]) for t,v in tasks.items())
    if len(results)!=6500 or difference>.005001:raise ValueError((spec,len(results),difference))
    return dict(url=url(spec),checked=len(results),source_model=config["model"],method=method,keep=1-DISCARD[folder],
                reported=mean(gold.values()),recalculated=100*mean(results.values()),max_error_pp=difference),results


def load():
    upstream=json.loads((MATRIX/"manifest.json").read_text())
    source=signatures()
    return {(MODEL if alias==QWEN else SECOND,method,1-DISCARD[folder]):validate((alias,method,folder),source,upstream)
            for alias,method,folder in experiments()}


def compare(loaded,model,ids,candidate):
    if set(ids)!=set(candidate):raise ValueError("mismatched public comparison")
    def take(name,r):
        lookup=loaded[model,name,r][1]
        return {idx:lookup[idx] for idx in ids}
    peers={k:take(k,.0625) for k in ("RestoreKV_plus","RestoreKV","kvgrad","kvzip_plus","kvzip")}
    return paired(take("no_press",1.),candidate,peers)


def main():
    matrix=load()
    rows=[x[0] for x in matrix.values()]
    assert len(rows)==18
    lines=["# 官方公开结果复算与预算边界","",
           f"固定 [NVIDIA KVPress 榜单版本 {REV[:9]}](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/{REV}/benchmark)。"
           "只检查 RULER 4096，压缩时看不到实际问题，完整缓存和两个相邻预算。表中模型名称取自原始配置。"
           "每个目录逐题核对问题、金标准别名、最大生成长度、任务、回答前缀和顺序，检查逐行压缩比，重新评分并核对 13 个分项。"
           "逐文件用官网下载列表中的 Git 对象或 LFS 标识核验，另存 SHA-256。","",
           "|原始模型|方法及上游目录|保留|记录数|上游宏均分|本地复算|最大分项绝对差 pp|",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in sorted(rows,key=lambda x:(x['source_model'].startswith('meta'),-x['keep'],-x['recalculated'])):
        lines.append(f"|{r['source_model']}|[{r['method']}]({r['url']})|{r['keep']:.3%}|{r['checked']}|"
                     f"{r['reported']:.3f}|{r['recalculated']:.3f}|{r['max_error_pp']:.5f}|")
    lines+=["","这些是官方既有预测的 CPU 复算，同一批 6,500 道题有多个方法和模型的输出。"
            "表中 6.25% 对应压缩 16 倍，3.125% 对应 32 倍。没有将两者插值成 20 倍的成绩。"
            "原始配置未完整给出当时所有环境和权重散列。"
            "[Meta-Llama-3.1-8B-Instruct 旧地址](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)"
            "目前跳转至 [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)。"
            "两种写法按同一模型家族汇总，保留配置原名。","",
            "## 限定到实验开发集的同题对照","",
            "每项 50 题，保留 6.25% 时用 RestoreKV+ 和其他四种压缩基线比较。"
            "差值区间为 5,000 次配对重抽样，每次都重新选择最强对手。全量公开分数只作外部参考，"
            "本地确认集上的对照在候选冻结、验证与数据检查后再展开。",""]
    dev={}
    for model in (MODEL,SECOND):
        ids=sample(50)
        def take(name,r): return {k:matrix[model,name,r][1][k] for k in ids}
        reference=take("RestoreKV_plus",.0625)
        comp=paired(take("no_press",1.),reference,
                    {m:take(m,.0625) for m in ("RestoreKV","kvgrad","kvzip_plus","kvzip")})
        dev[model]=comp
        c=comp["against_best"]
        a,b=c["strata_ci"]
        d,e=c["block_ci"]
        lines.extend([f"### {model}","",f"RestoreKV+ {comp['scores']['candidate']:.2f}，最强其他基线 {comp['best']} "
          f"{comp['scores'][comp['best']]:.2f}，分差 {c['gain_pp']:+.2f} 个百分点。分任务 95% 区间 "
          f"[{a:+.2f}, {b:+.2f}]，区组区间 [{d:+.2f}, {e:+.2f}]。",""])
    put(ROOT/"results"/"public_matrix.json",json.dumps(dict(revision=REV,rows=rows,dev=dev),indent=2)+"\n")
    put(ROOT/"docs"/"public_matrix.md","\n".join(lines))
    print("verified",sum(r["checked"] for r in rows),"max error",max(r["max_error_pp"] for r in rows))
    for k,x in matrix.items():print(k[0][:5],k[1],k[2],round(x[0]["recalculated"],3))
    for model,r in dev.items():print(model,r["best"],{k:round(v,2) for k,v in r["scores"].items()})


if __name__=="__main__":main()
