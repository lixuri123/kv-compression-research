"""Compare generated lists and V votes against their own labels and the opposite mirror."""
from collections import defaultdict
import json
from statistics import mean

from frequency_bank import OUT, MODELS, atomic, cases, sha
from frequency_calibration import VOUT
from frequency_report import csv_text, list_result, require
from frequency_trial import RAW
from frequency_readout import shuffled


def inclusions(votes):
    """Probability of inclusion in top ten if ties are resolved uniformly."""
    cutoff = sorted(votes.values(), reverse=True)[9]
    above = sum(v > cutoff for v in votes.values())
    tied = sum(v == cutoff for v in votes.values())
    return {w: float(n>cutoff) if n != cutoff else (10-above)/tied for w,n in votes.items()}


def check_cross(model, row, twin, votes, obs, b):
    tag = b+".peak"
    truth, mirror = set(row["top"]), set(twin["top"])
    require(len(truth & mirror)==2 and len(truth)==len(mirror)==10, "overlap")
    _, emitted = list_result(obs["lists"][tag]["1.0"]["text"],row)
    alt = {}
    for name,method,penalty in [("full","full","1.0"), ("peak",tag,"1.0"),("penalty",tag,"1.1"),
                                ("exact",b+".exact","1.0")]:
        _, words = list_result(obs["lists"][method][penalty]["text"],row)
        alt[name] = dict.fromkeys(words,1)
    alt.update({"vote_"+k:inclusions(v) for k,v in votes.items()})
    missed = truth - emitted
    out = []
    for kind, a in alt.items():
        total = lambda pool: sum(a.get(w,0) for w in pool)
        out.append(dict(model=model,layout=row["layout"],id=row["id"],budget=b,method=kind,
                   correct=total(truth),opposite=total(mirror),net=total(truth)-total(mirror),
                   only_own=total(truth-mirror),only_other=total(mirror-truth),common=total(mirror&truth),
                   missed_by_peak=len(missed),of_missed=total(missed),shared_hits=total(truth & emitted)))
    return out


def compare():
    rows = cases()
    twins = {(r["layout"],r["mirror"]):r for r in rows}
    study = sha((OUT/"protocol.json").read_bytes())
    extra = sha((VOUT/"protocol.json").read_bytes())
    totals = []
    for model in MODELS:
        for row in rows:
            twin = twins[row["layout"],1-row["mirror"]]
            require(set(row["words"]) == set(twin["words"]), "vocabulary changed")
            stem = f"{model}_{row['id']}.json"
            old = json.loads((RAW/stem).read_text())
            probe = json.loads((VOUT/"raw"/stem).read_text())
            require(old["sizes"] == probe["sizes"] and old["version"] == study and
                    probe["version"] == extra and old["model"] == probe["model"] == model and
                    old["id"] == probe["id"] == row["id"], "unmatched compressed history")
            for b in ("64","128"):
                votes = probe["votes"][b]
                require(shuffled(votes["peak"]) == votes["shuffled"],"shuffle mismatch")
                truth = dict.fromkeys(votes["oracle"],0)
                for w,n in zip(row["words"],old["copies"][b],strict=True):
                    truth[w] += n
                require(truth == votes["oracle"],"oracle count mismatch")
                results = check_cross(model,row,twin,votes,old,b)
                for result in results:
                    if result["method"].startswith("vote_"):
                        method = result["method"][5:]
                        hits = [x["hits"] for x in probe["metrics"] if x["condition"]==method and x["budget"]==b]
                        require(len(hits)==1 and abs(hits[0]-result["correct"]) < 1e-8,"rank mismatch")
                totals.extend(results)
    return totals


def render(rows):
    lines = ["# 用同词汇、不同次数的镜像词表交叉评分", "",
             "[逐份对照](cross.csv) · [读出器结果](report.md) · [模型原始结果](../report.md)", "",
             "每份词表的 120 个词与镜像完全相同，前十名中 2 个共同，8 个换成各自配对的另一个词。"
             "固定生成结果或读出排名，分别按本篇和镜像答案计分。若结果只依赖词汇集合，两份互换后平均差应为零。"
             "差值最多为 8。并列时按入榜概率计分。后四个分支为额外读出，不是语言模型生成。", "",
             "最后一列统计 12 篇合计，分母为该预算 peak 贪心生成漏掉的目标次数，分子为本行结果包含其中多少次。"
             "同一布局内的目标相互关联。该列没有进行干预，不能当作模型错误修复率。", ""]
    for model in MODELS:
        lines += [f"## {model}", "",
                  "|预算|方法|本篇命中|换镜像计分|差值|差值为正的布局|覆盖 peak 漏报|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for b in ("64","128"):
            for mode in ("full","peak","penalty","exact","vote_peak","vote_exact","vote_oracle","vote_shuffled"):
                sub = [x for x in rows if x["model"] == model and x["budget"] == b and x["method"] == mode]
                require(len(sub)==12, "missing comparisons")
                gap = defaultdict(float)
                for x in sub:
                    gap[x["layout"]] += x["net"]
                slots = "|".join(f"{mean(x[k] for x in sub):.2f}" for k in ("correct","opposite","net"))
                n = sum(x["missed_by_peak"] for x in sub)
                r = sum(x["of_missed"] for x in sub)
                lines.append(f"|{b}×|{mode}|{slots}|{sum(v > 1e-8 for v in gap.values())}/6|{r:g}/{n}|")
        lines.append("")
    lines += ["这项事后分析控制了词汇集合和两个固定目标。八对词同时交换了 232 个位置的身份，"
              "高分也可以由局部频率、分布位置或选位差异产生，仍不能单独证明全文计数。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    out = compare()
    atomic(VOUT/"cross.csv",csv_text(out))
    atomic(VOUT/"cross.md",render(out))
