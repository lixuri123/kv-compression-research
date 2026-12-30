"""Report and audit independent questions as a single unit per cache."""
import json
import math
import re
from statistics import mean
from itertools import combinations

from grade import score
from replay_cost import ROOT, OUT, optimal
from usage_report import MODELS

ARMS = ("full", "unique_ls", "unique_peak", "replay_ls", "replay_peak")


def summarize(documents, key):
    a = {k: [[o["outputs"][k][key] for o in doc["results"]] for doc in documents] for k in ARMS}
    n = len(documents)
    averages = {k:mean(map(mean,v))*100 for k,v in a.items()}
    out = dict(average=averages, primary={}, per_doc={})
    changes = []
    by_row = []
    times = []
    for i, doc in enumerate(documents):
        # Main comparison. Other two arms still need a replay for ranking or gain fitting.
        small, large = a["unique_ls"][i], a["replay_peak"][i]
        diff = [j-k for j,k in zip(large,small,strict=True)]
        changes.append(mean(diff))
        by_row.append(diff)
        times.append(doc["historical_replay_stage_s"]-doc["unique_s"])
        out["per_doc"][doc["id"]] = dict(scores={m:sum(v[i]) for m,v in a.items()},delta=diff)
    baseline = sum(doc["unique_s"] for doc in documents)
    mandatory = [i for i,v in enumerate(by_row) if max(v)>0]
    beneficial = [i for i,d in enumerate(changes) if d>0]
    # A score-level break-even may hide regression on some documents and questions.
    def select(ids):
        ids = set(ids)
        routed = [v for i,v in enumerate(by_row) if i not in ids]
        return dict(count=len(ids),score=averages["unique_ls"]+sum(changes[i] for i in ids)*100/n,
                    scoring_proxy_s=baseline+sum(times[i] for i in ids),
                    lost_vs_replay=sum(x>0 for d in routed for x in d),
                    recovered_vs_replay=sum(x<0 for d in routed for x in d))
    flat = [x for d in by_row for x in d]
    same = sum(x==0 for x in flat)
    out["primary"] = dict(n=n, wins=sum(x>0 for x in flat), ties=same, losses=sum(x<0 for x in flat),
                          docs_gain=len(beneficial), docs_loss=sum(x<0 for x in changes),
                          docs_mixed=sum(min(d)<0<max(d) for d in by_row),
                          best_question=averages["unique_ls"]+100*sum(max(0,d) for d in flat)/len(flat),
                          best_document=select(beneficial), protect_all=select(mandatory), all=select(range(n)),
                          none=select([]), half_budget=select(optimal(changes,times,sum(times)/2)["selected"]))
    out["factor"] = dict(
        rank_ls=averages["replay_ls"]-averages["unique_ls"],
        rank_peak=averages["replay_peak"]-averages["unique_peak"],
        scale_unique=averages["unique_peak"]-averages["unique_ls"],
        scale_replay=averages["replay_peak"]-averages["replay_ls"])
    return out


def verify(doc,model,source,extra):
    assert doc["model"]==model and doc["id"]==source["id"] and source["split"]=="dev"
    assert len(set(x["size"] for x in doc["payload"].values()))==1
    assert set(doc["payload"])==set(ARMS[1:])
    assert all(0<x["size"]*64<=doc["full_bytes"] for x in doc["payload"].values())
    assert doc["full_bytes"]==doc["n"]*(36 if model=="Qwen3-8B" else 32)*8*512
    assert 0<doc["unique_s"]<doc["historical_replay_stage_s"]<math.inf
    assert len(doc["results"])==4 and 0<=doc["results"][0]["gap"]<=.002
    def norm(t):
        return " ".join(re.findall("[a-z0-9]+", t.lower().replace(",","")))
    for i,item in enumerate(doc["results"]):
        ref = source if not i else extra[i-1]
        assert item["question"].strip().endswith(ref["question"].strip())
        assert item["answers"]==ref["answers"] and set(item["outputs"])==set(ARMS)
        for arm, r in item["outputs"].items():
            assert 0<len(r["tokens"])<=16 and (r["stopped"] or len(r["tokens"])==16)
            assert score(dict(task=source["task"],answers=ref["answers"]),r["text"])==r["score"]
            assert int(norm(r["text"]) in set(map(norm,ref["answers"])))==r["exact"]


def coverage(documents):
    """On the same four questions, count docs with any positive paired delta."""
    cases = []
    for doc in documents:
        cases.append([(q["outputs"]["unique_ls"],q["outputs"]["replay_peak"]) for q in doc["results"]])

    def protected(indices, complete=False, optimistic=False):
        hits,used = [],0
        for pairs in cases:
            benefits = 0
            for i in indices:
                a,b = pairs[i]
                if complete and not (a["stopped"] and b["stopped"]):
                    continue
                used += 1
                baseline = 1 if optimistic and not a["stopped"] else a["score"]
                benefits += b["score"] > baseline
            hits.append(benefits)
        return dict(pairs=used,wins=sum(hits),documents=sum(n>0 for n in hits))
    return dict(original=protected([0]), added=protected(range(1,4)), all=protected(range(4)),
                complete_only=protected(range(4),complete=True),
                capped_as_hits=protected(range(4),optimistic=True),
                subsets=[mean(protected(c)["documents"] for c in combinations(range(4),k))
                         for k in range(1,5)])


def render(all_docs,summary):
    report = ["# 同一文档四问的 64× 对照", "",
              "每模型 10 篇，每篇原题加新写的 3 道短问题。每问重置后缀，最多生成 16 个 token。"
              "表中前一项按不区分大小写的别名子串匹配，后一项按规范化整句匹配。"
              "下方保留所有回答，✓ 标记子串匹配，† 标记达到长度上限。", "",
              "unique 只用初次 KV 的键差异选位，replay 使用重放选位。ls 不使用重放校准，"
              "peak 需要重放校准。四个压缩分支均保留相同的 8 个恢复位置。", "",
              "|模型|"+"|".join(ARMS)+"|","|---|"+"---:|"*len(ARMS)]
    def safe(s):
        return str(s).replace("|","｜").replace("\n"," ").replace("<","&lt;").strip()
    for model,r in summary.items():
        cells = [f"{r['score']['average'][a]:.1f} / {r['exact']['average'][a]:.1f}" for a in ARMS]
        report.append("|"+model+"|"+"|".join(cells)+"|")
    report += ["","## 按文档选择与逐问选择", "",
               "事后每篇固定选一种方案。逐问取优允许提前获知所有问题和得分，只作为更宽的上限。"
               "保住每问要求在任何一道题上都不低于 replay_peak。对照分支是 unique_ls。", "",
               "|模型|逐问取优|逐篇取优|逐篇取优需要重放|保住每问需要重放|同篇有正有负|",
               "|---|---:|---:|---:|---:|---:|"]
    for model,r in summary.items():
        p = r["score"]["primary"]
        report.append(f"|{model}|{p['best_question']:.1f}|{p['best_document']['score']:.1f}|"
                      f"{p['best_document']['count']} / 10|{p['protect_all']['count']} / 10|{p['docs_mixed']} / 10|")
    report += ["", "## 问题数量与输出长度敏感性", "",
               "同一篇的四问中等概率选择 k 问，穷举全部组合，计算至少一次重放受益的平均篇数。"
               "最后一列假设每个触顶的 unique_ls 回答都能在延长后得分，保持 replay_peak 原分。", "",
               "|模型|原题|任取 1 问|任取 2 问|任取 3 问|全 4 问|触顶全给分后全 4 问|",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for model,r in summary.items():
        c = r["coverage"]
        mid = "|".join(f"{x:.2f}" for x in c["subsets"])
        report.append(f"|{model}|{c['original']['documents']}|{mid}|{c['capped_as_hits']['documents']}|")
    report += ["","## 逐篇命中数","", "|模型|文档|"+"|".join(ARMS)+"|原始输出|",
               "|---|---|"+"---:|"*len(ARMS)+"---|"]
    for model,docs in all_docs.items():
        for d in docs:
            sid = d["id"]
            scores = summary[model]["score"]["per_doc"][sid]["scores"]
            cells = [str(int(scores[a])) for a in ARMS]
            report.append(f"|{model}|{sid}|"+"|".join(cells)+f"|[JSON](multi/{d['model']}_{sid}.json)|")
    for model,docs in all_docs.items():
        for d in docs:
            report += ["", f"### {model} · {d['id']}", "", "|问题|答案示例|"+"|".join(ARMS)+"|",
                       "|---|---|"+"---|"*len(ARMS)]
            for q in d["results"]:
                def entry(output):
                    return ("✓ " if output["score"] else "")+safe(output["text"])+(" †" if not output["stopped"] else "")
                cells = [entry(q["outputs"][a]) for a in ARMS]
                report.append("|"+safe(q["question"].split("Question: ")[-1])+"|"+
                              safe(q["answers"][0])+"|"+"|".join(cells)+"|")
    return "\n".join(report)+"\n"


def main():
    extra = json.loads((ROOT/"data/replay_questions.json").read_text())
    data = {r["id"]:r for r in map(json.loads,(ROOT/"data/ruler.jsonl").read_text().splitlines())
            if r["id"] in extra and r["split"]=="dev"}
    summary, all_docs = {}, {}
    for model,name in MODELS.items():
        docs = [json.loads((OUT/"multi"/f"{model}_{k}.json").read_text()) for k in sorted(extra)]
        assert len(docs)==len(data)==10 and len(set(doc["version"] for doc in docs))==1
        for doc, sid in zip(docs,sorted(extra),strict=True):
            verify(doc,model,data[sid],extra[sid])
        all_docs[name] = docs
        summary[name] = {field:summarize(docs,field) for field in ("score","exact")}
        summary[name]["coverage"] = coverage(docs)
        summary[name]["n_limit"] = {arm:sum(not r["outputs"][arm]["stopped"]
                                    for doc in docs for r in doc["results"]) for arm in ARMS}
        print(name,summary[name]["score"]["average"],summary[name]["score"]["primary"],flush=True)
    (OUT/"multi.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    (OUT/"answers.md").write_text(render(all_docs,summary))


if __name__=="__main__":
    main()
