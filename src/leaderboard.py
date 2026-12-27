"""Validate public, query-hidden RULER results without exposing our held-out predictions."""
import csv
import hashlib
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import yaml

import grade
from ruler_data import ROOT, SOURCE, TASKS, verify
import pyarrow.parquet as pq

DIRECTORY=ROOT / "third_party/leaderboard"
PUBLIC="https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__"
FOLDERS=("no_press__0.00","RestoreKV_plus__0.94","RestoreKV__0.94","kvgrad__0.94","kvzip_plus__0.94","kvzip__0.94")


def check_inputs():
    # Pin individual downloads even when the upstream main branch changes.
    for line in (DIRECTORY/"downloaded.sha256").read_text().splitlines():
        expected,path=line.split(maxsplit=1)
        if hashlib.sha256((DIRECTORY/path).read_bytes()).hexdigest()!=expected:
            raise ValueError(path)


def signatures():
    verify(SOURCE)
    source=pq.read_table(SOURCE,columns=["question","answer_prefix","answer","max_new_tokens","task"]).to_pylist()
    seen=set()
    count=defaultdict(int)
    output=[]
    for r in source:
        t=r["task"]
        key=(t,r["question"],r["answer_prefix"],int(r["max_new_tokens"]),str(np.array(r["answer"],dtype=object)))
        if key in seen: raise ValueError("ambiguous public record")
        seen.add(key)
        output.append((f"{t}-{count[t]:03d}",key,r["answer"]))
        count[t]+=1
    if len(output)!=6500 or set(count)!=set(TASKS) or set(count.values())!={500}:
        raise ValueError("unexpected 4k source")
    return output


def validate(folder, source):
    here=DIRECTORY/folder
    conf=yaml.safe_load((here/"config.yaml").read_text())
    ratio=0.0 if folder.startswith("no_press") else .9375
    if not (conf["model"]=="Qwen/Qwen3-8B" and conf["dataset"]=="ruler"
            and str(conf["data_dir"])=="4096" and conf["compression_ratio"]==ratio
            and conf["fraction"]==1.0 and conf["query_aware"] is False):
        raise ValueError(f"configuration mismatch in {folder}")
    gold={k:v["string_match"] for k,v in json.loads((here/"metrics.json").read_text()).items()}
    if set(gold)!=set(TASKS): raise ValueError("wrong tasks")
    per_item={}
    path=here/"predictions.csv"
    if path.is_file():
        groups=defaultdict(list)
        with path.open(newline="") as f:
            for r,(identifier,sig,answers) in zip(csv.DictReader(f),source,strict=True):
                key=(r["task"],r["question"],r["answer_prefix"],int(r["max_new_tokens"]),r["answer"])
                if key!=sig:
                    raise ValueError(f"misaligned {folder} row")
                s=grade.score({"task":r["task"],"answers":answers},r["predicted_answer"])
                per_item[identifier]=s
                groups[r["task"]].append(100*s)
        for k, values in groups.items():
            if abs(mean(values)-gold[k])>.005001:
                raise ValueError(f"{folder} mismatch on {k}: {mean(values)} vs {gold[k]}")
    return {"folder":folder, "keep":1-ratio, "reported_macro":mean(gold.values()),
            "verified_rows":len(per_item), "url":PUBLIC+folder},per_item


def fetch_verified():
    check_inputs()
    source=signatures()
    return {f:validate(f,source) for f in FOLDERS}


def main():
    rows=[s for s,_ in fetch_verified().values()]
    print(*[(s["folder"],round(s["reported_macro"],3),s["verified_rows"]) for s in rows],sep="\n")
    (ROOT/"results/public.json").write_text(json.dumps(rows,indent=2)+"\n")
    text=["# NVIDIA KVPress 公开结果逐题核对","",
          "模型为 Qwen3-8B，RULER 4096 全量，13 项各 500 题，压缩阶段看不到最终问题。",
          "表中保留比例根据配置文件读取。目录名末尾 0.94 是移除比例 0.9375 取两位小数。",
          "逐题核对检查问题、答案别名、回答前缀、最大生成长度、任务及行顺序，重新计算字符串得分。"
          "全体 6,500 组标识唯一，分项误差不得超过报告保留两位小数的舍入误差。", "",
          "|官方目录|保留比例|13 项均分|逐题复算|","|---|---:|---:|---:|"]
    for item in rows:
        path=item["folder"]
        count=item["verified_rows"] or "仅配置和指标"
        text.append(f'|[{path}]({item["url"]})|{item["keep"]:.2%}|{item["reported_macro"]:.3f}|{count}|')
    text.extend(["", "原始配置、结果和文件散列存于 `third_party/leaderboard`。逐题结果不供压缩器或调参器访问。"
                 "只有实际复算过的条目参加逐题配对。公开 6.25% 与文献 5% 及低比特字节预算分别报告。"
                 "没有提交或改动公开榜单。", ""])
    (ROOT/"docs/public.md").write_text("\n".join(text))


if __name__=="__main__":
    main()

