"""Audit and tabulate the paired word-frequency pilot. Only complete layouts count."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from math import isfinite
import re
from statistics import mean

import torch
from transformers import AutoTokenizer, GenerationConfig

from frequency_bank import MODELS, OUT, atomic, cases, dump, read, sha
import frequency_trial as trial
from packed import local_model

ARMS = trial.ARMS
GROUPS = dict(wide=(30, 24), close=(20, 17), all=(30, 24, 20, 17),
              **{str(h): (h,) for h in (30, 24, 20, 17)})


def require(test, reason):
    if not test:
        raise ValueError(reason)


def score(margin):
    return 1 if margin > 0 else 0 if margin < 0 else .5


def pair_result(pair, tests, i):
    sign = 1 if pair["na"] > pair["nb"] else -1
    q = [tests[f"p{i}.{r}"] for r in (0, 1)]
    d = [x["delta"] for x in q]
    margin = sign * mean(d)
    return dict(d0=d[0], d1=d[1], margin=margin, acc=score(margin),
                disagree=int(score(d[0]) != score(d[1])),
                first_correct=mean(int(x["chosen"] == sign) for x in q),
                in_pair=mean(abs(x["chosen"]) for x in q),
                mass=mean(x["candidate_mass"] for x in q),
                order_acc=mean(score(sign*u) for u in d))


def list_result(text, row):
    targets, vocab = set(row["top"]), set(row["words"])
    all_words = re.findall(r"[a-z]+(?:['-][a-z]+)*", text.casefold())
    first = all_words[:10]
    seen = set(first)
    # Count each wrong word at first occurrence only, then as repetition.
    fields = dict(correct=len(seen & targets), duplicate=len(first)-len(seen),
                  distractor=len((seen & vocab)-targets), outside=len(seen-vocab),
                  missing=10-len(first), extra=max(0, len(all_words)-10),
                  all_hits=len(set(all_words) & targets),
                  without_and=len(set([w for w in all_words if w != "and"][:10]) & targets),
                  first_target=int(bool(first and first[0] in targets)),
                  first_in_doc=int(bool(first and first[0] in vocab)))
    require(sum(fields[k] for k in ("correct","duplicate","distractor","outside","missing")) == 10,
            "slots must sum to ten")
    return fields, seen


def paired(left, right):
    require((left["a"],left["b"],left["na"],left["nb"]) ==
            (right["a"],right["b"],right["nb"],right["na"]), "mirror mismatch")
    x, y = left["margin"], right["margin"]
    # Signed margins use opposite orientations across the two documents.
    return dict(both=int(min(x, y) > 0), shift=(x+y)/2, positive=score(x+y),
                switch=int(x*y > 0), reverse=int(max(x, y) < 0))


def validate_record(data, row, model, version):
    require(data["version"] == version and data["model"] == model and data["id"] == row["id"],
            "different run")
    require(0 <= data["gap"] <= .002 and len(data["seconds"]) == 3 and
            all(0 <= u and isfinite(u) for u in data["seconds"]), "numerical check")
    require(set(data["copies"]) == {"64","128"} and
            all(len(a) == len(row["words"]) and all(isinstance(n,int) and 0 <= n <= 288 for n in a)
                for a in data["copies"].values()), "invalid coverage")
    for key in ("sizes","lists","tests"):
        require(set(data[key]) == set(ARMS), "missing arm")
    for tag in ARMS:
        arm = data["tests"][tag]
        require(set(arm) == ({f"p{i}.{j}" for i in range(8) for j in range(2)} |
                             {f"w{i}" for i in range(4)}), "question mismatch")
        for k, t in arm.items():
            c = t["chosen"]
            require(isfinite(t["delta"]) and 0 <= t["candidate_mass"] <= 1.00001 and
                    c in (-1,0,1) and c*t["delta"] >= 0, "invalid prediction")
            if c:
                p = row["pairs"][int(k[1])] if k[0] == "p" else dict(a="Yes", b="No")
                require(t["first"] == " " + p["a" if c == 1 else "b"], "first token mismatch")
        letters = data["lists"][tag]
        require(set(letters) == {str(z) for z in trial.PENALTIES}, "penalty mismatch")
        require(len({t["tokens"][0] for t in letters.values()}) == 1, "different first tokens")
        for t in letters.values():
            require(1 <= len(t["tokens"]) <= trial.MAX_NEW and
                    (t["stopped"] or len(t["tokens"]) == trial.MAX_NEW), "short list without EOS")


@torch.inference_mode()
def rebuild(data, row, tok, stop):
    x, meta, seq, suffix = read(data["model"], row["id"], row["context"], tok)
    require(all(meta[k] == data["prefix"][k] for k in ("id","version","model","digest","n")),
            "prefill mismatch")
    states, sizes, masks = trial.prepare(x)
    require(sizes == data["sizes"], "cache bytes, masks or codec changed")
    require(trial.positions(tok, seq, row, masks) == data["copies"], "wrong occurrence counts")
    qs, prompt = trial.prompts(tok, row, suffix)
    for arm in data["lists"].values():
        for entry in arm.values():
            ids = entry["tokens"]
            require((ids[-1] in stop) == entry["stopped"] and stop.isdisjoint(ids[:-1]), "EOS")
            require(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    == entry["text"], "saved list differs from tokens")
    return dict(n=int(meta["n"]), pair_length=len(qs[0][1]), presence_length=len(qs[-1][1]),
                list_length=len(prompt), gap=data["gap"], **{a: b["payload"] for a,b in sizes.items()})


def tabulate(obs, row):
    pairs, lists, presence = [], [], []
    by_word = {}
    for b, counts in obs["copies"].items():
        sums = Counter()
        for word, count in zip(row["words"], counts, strict=True):
            sums[word] += count
        by_word[b] = sums
    base = {k: row[k] for k in ("layout","mirror","id")}
    for tag in ARMS:
        key = dict(**base, model=obs["model"], arm=tag)
        tests = obs["tests"][tag]
        members = {}
        for p, entry in obs["lists"][tag].items():
            rated, seen = list_result(entry["text"], row)
            members[p] = seen
            lists.append(dict(**key, penalty=p, **rated, text=entry["text"],
                              stopped=int(entry["stopped"]), tokens=len(entry["tokens"])))
        for i, word in enumerate(row["present"] + row["absent"]):
            test = tests[f"w{i}"]
            sign = 1 if i < 2 else -1
            presence.append(dict(**key, word=word, count=row["words"].count(word),
                                 acc=score(sign * test["delta"]), yes=score(test["delta"]),
                                 in_pair=abs(test["chosen"]), **test))
        for i, pair in enumerate(row["pairs"]):
            a, b = pair["a"], pair["b"]
            win, lose = (a,b) if pair["na"] > pair["nb"] else (b,a)
            if tag == "full":
                unit = obs["sizes"]["full"]["slots"] // len_context(obs)
                high, low = pair["hi"] * unit, pair["lo"] * unit
            else:
                copies = by_word[tag.split(".")[0]]
                high, low = copies[win], copies[lose]
            pairs.append(dict(**key, index=i, **pair, winner=win, loser=lose,
                              **pair_result(pair, tests, i),
                              high_rows=high, low_rows=low, row_rank=score(high-low),
                              hit=int(win in members["1.0"]), intrusion=int(lose in members["1.0"]),
                              hit_penalty=int(win in members["1.1"])))
    return pairs, lists, presence


def len_context(obs):
    return int(obs["prefix"]["n"])


def presence_rank(prs):
    """Post-hoc cue ranking and out-of-layout threshold control, never used by the generator."""
    docs = defaultdict(list)
    for q in prs:
        docs[q["id"]].append(q)
    wins, adjusted, spacing = [], [], []
    for group in docs.values():
        good = [p["delta"] for p in group if p["count"]]
        bad = [p["delta"] for p in group if not p["count"]]
        require(len(good) == len(bad) == 2, "unbalanced presence questions")
        wins.extend(score(x-y) for x in good for y in bad)
        spacing.append(mean(good)-mean(bad))
        # The training subset is balanced within every document. Both mirrors held out.
        other = [q["delta"] for q in prs if q["layout"] != group[0]["layout"]]
        if other:
            midpoint = mean(other)
            adjusted.extend([score(x-midpoint) for x in good] + [score(midpoint-y) for y in bad])
    return dict(auc=mean(wins),gap=mean(spacing),loo=mean(adjusted) if adjusted else None)


def summarize(pairs, lists, presence):
    by = {(p["id"],p["index"],p["arm"]):p for p in pairs}
    require(len(by) == len(pairs), "duplicate pair")
    for p in pairs:
        ref = by[p["id"], p["index"], "full"]
        p["full"] = ref["acc"]
        p["diff"] = p["acc"] - p["full"]
        p["lost"] = int(p["full"] == 1 and p["acc"] == 0)
        p["gained"] = int(p["full"] == 0 and p["acc"] == 1)
        cf = by[p["id"], p["index"], p["arm"].split(".")[0]+".exact"] if p["arm"] != "full" else p
        p["exact"] = cf["acc"]
    stats, per_layout = {}, []
    for arm in ARMS:
        z = stats[arm] = {}
        prs = [p for p in presence if p["arm"] == arm]
        z["presence"] = dict(**presence_rank(prs), acc=mean(p["acc"] for p in prs),
                             yes=mean(p["yes"] for p in prs),
                             in_pair=mean(p["in_pair"] for p in prs),
                             mass=mean(p["candidate_mass"] for p in prs),
                             **{str(k):mean(p["acc"] for p in prs if p["count"] == k) for k in (0,3,30)})
        ls = [p for p in lists if p["arm"] == arm]
        z["lists"] = {}
        for penalty in ("1.0", "1.1"):
            subset = [p for p in ls if p["penalty"] == penalty]
            z["lists"][penalty] = {k: mean(p[k] for p in subset) for k in
                ("correct","duplicate","distractor","outside","missing","extra",
                 "first_target","first_in_doc","tokens","stopped","all_hits","without_and")}
        for group, freq in GROUPS.items():
            sub = [p for p in pairs if p["arm"] == arm and p["hi"] in freq]
            mirrors = defaultdict(dict)
            for p in sub:
                mirrors[p["layout"],p["index"]][p["mirror"]] = p
            changes = [paired(x[0],x[1]) for x in mirrors.values()]
            z[group] = dict(n=len(sub), nm=len(changes),
                **{k:mean(p[k] for p in sub) for k in
                   ("acc","margin","diff","disagree","in_pair","mass","first_correct","order_acc",
                    "row_rank","hit","intrusion","hit_penalty")},
                **{k:mean(p[k] for p in changes) for k in changes[0]},
                lost=sum(p["lost"] for p in sub), gained=sum(p["gained"] for p in sub),
                ties=sum(p["acc"] == .5 for p in sub),
                restored=sum(p["lost"] and p["exact"] == 1 for p in sub),
                lost_despite_rank=sum(p["lost"] and p["row_rank"] == 1 for p in sub),
                miss_when_right=sum(p["acc"] == 1 and not p["hit"] for p in sub),
                right=sum(p["acc"] == 1 for p in sub))
            if group == "wide":
                for layout in sorted({p["layout"] for p in sub}):
                    unit = [p for p in sub if p["layout"] == layout]
                    require(len(unit) == 8, "incomplete cluster")
                    per_layout.append(dict(model=sub[0]["model"],arm=arm,layout=layout,
                        **{k:mean(p[k] for p in unit) for k in ("full","acc","diff","margin")}))
    return stats, per_layout


def local_baselines(rows):
    results = {}
    for width in (64,128,256,630):
        for end in ("head","tail"):
            if width == 630 and end == "tail":
                continue
            ratings = defaultdict(list)
            for r in rows:
                words = r["words"][:width] if end == "head" else r["words"][-width:]
                freq = Counter(words)
                for p in r["pairs"]:
                    group = "wide" if p["hi"] in GROUPS["wide"] else "close"
                    ratings[group].append(score((p["na"]-p["nb"])*(freq[p["a"]]-freq[p["b"]])))
                # Expected hits for a uniformly broken tie at rank ten.
                cutoff = sorted(freq.values(), reverse=True)[9]
                above = {w for w,n in freq.items() if n > cutoff}
                ties = {w for w,n in freq.items() if n == cutoff}
                targets = set(r["top"])
                ratings["list"].append(len(above & targets) + (10-len(above))*len(ties & targets)/len(ties))
            results[end+str(width)] = {k:mean(v) for k,v in ratings.items()}
    return results


def csv_text(rows):
    f = io.StringIO(newline="")
    out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return f.getvalue()


def pct(n):
    return f"{100*n:.1f}%"


def report(stats, checks, layouts, windows):
    lines = ["# 相对词频、存在判断与十词生成", "",
             "[实验协议](../../docs/frequency.md) · [冻结配置](protocol.json) · [输入](inputs.json) · "
             "[逐题对照](pairs.csv) · [逐份输出](lists.csv) · [存在题](presence.csv) · "
             "[各布局](layouts.csv) · [复核](audit.csv) · [汇总数据](summary.json)", "",
             "同一批六个布局各生成两份镜像。每模型 12 份文档，每档 24 次判断，合并宽差 48 次。"
             "镜像、两个候选顺序和同一布局内的多道题相互依赖。以下数值只描述本次小样本。", "",
             "主比较固定在 30 对 3 和 24 对 9 的宽差题。先按同一词序计算两个提问顺序下的 logit 差，"
             "再取平均判正负，平局各半分。双对要求同一对词在两份镜像都判对。"
             "正移表示镜像间的偏好变化方向与次数变化一致，未必足以翻转判断。", ""]
    for name in MODELS:
        s = stats[name]
        m = s["128.peak"]["wide"]
        fs = s["full"]["wide"]
        parts = [p for p in layouts if p["model"] == name and p["arm"] == "128.peak"]
        audit = [a for a in checks if a["model"] == name]
        diffs = "、".join(f"{100*p['diff']:+.1f}" for p in parts)
        lines += [f"## {name}", "",
                  f"宽差主比较从 {fs['acc']*48:g}/48 到 {m['acc']*48:g}/48，"
                  f"变化 {100*m['diff']:+.1f} 个百分点。六个布局的变化依次为 {diffs} 个百分点。", "",
                  "|历史|30 对 3|24 对 9|20 对 13|17 对 16|宽差|宽差双对|正移|丢失 / 新对|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for tag, a in s.items():
            v = a["wide"]
            cells = "|".join(pct(a[g]["acc"]) for g in ("30","24","20","17","wide"))
            lines.append(f"|{tag}|{cells}|{pct(v['both'])}|{pct(v['positive'])}|{v['lost']} / {v['gained']}|")
        lines += ["", "### 宽差的提示和选位检查", "",
                  "|历史|交换顺序分歧|按单一顺序计分的平均正确率|首选在二词内|两词概率和|首选即正确词|"
                  "行数排序正确|丢失中行数仍排对|丢失中换回 BF16 恢复|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for tag, a in s.items():
            v = a["wide"]
            cells = "|".join(pct(v[k]) for k in ("disagree","order_acc","in_pair","mass","first_correct","row_rank"))
            counts = (f"{v['lost_despite_rank']}/{v['lost']}|{v['restored']}/{v['lost']}"
                      if v["lost"] and not tag.endswith(".exact") else "—|—")
            lines.append(f"|{tag}|{cells}|{counts}|")
        lines += ["", "行数为正文单词位置在各层、各 KV 头的保留次数之和。行数排序只检验压缩结果里的一种可计算信号。"
                  "首选和概率和均取回答前缀后的第一个 token，按两种提问顺序分别计算。", "",
                  "### 存在判断与自由生成", "",
                  "|历史|出现 30 次判对|出现 3 次判对|未出现判对|存在判断总分|选 Yes|首选为 Yes 或 No|篇内 AUC|留一布局调阈值|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for tag,a in s.items():
            lines.append("|"+tag+"|"+"|".join(pct(a["presence"][k]) for k in
                         ("30","3","0","acc","yes","in_pair","auc","loo"))+"|")
        lines += ["", "存在题每篇测两个另外的已出现词及两个缺席词。镜像前后四个探测词相同。"
                  "末两列为事后诊断。篇内 AUC 为已出现词的 Yes 减 No 分数比未出现词更高的比例，每篇四次比较。"
                  "每次留出整个布局，用其他五个布局的存在与缺席平均分的中点作为阈值。仅为离线重判，不影响模型答案。", "",
                  "|历史|惩罚|正确|重复|表内干扰|表外词|空缺|首词命中|达到上限未停|不计 and 的命中|全文命中|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for tag,a in s.items():
            for penalty,v in a["lists"].items():
                slots = "|".join(f"{v[k]:.2f}" for k in ("correct","duplicate","distractor","outside","missing"))
                lines.append(f"|{tag}|{penalty}|{slots}|{pct(v['first_target'])}|{pct(1-v['stopped'])}|"
                             f"{v['without_and']:.2f}|{v['all_hits']:.2f}|")
        lines += ["", "按前十个英文词计，每词首次出现时判目标、表内干扰或表外词，后续重复单列。"
                  "惩罚 1.1 作用于已生成的所有 token，含标点。达到 40 个 token 时可能已经输出十词。"
                  "末两列为看到首份输出后增加的敏感性分析，分别跳过 and 和在全部已生成文本中查找目标。", "",
                  "|历史|宽差较多词上榜|宽差较少词误入|二选一判对但未列出的较多词 / 判对数|",
                  "|---|---:|---:|---:|"]
        for tag,a in s.items():
            v = a["wide"]
            lines.append(f"|{tag}|{pct(v['hit'])}|{pct(v['intrusion'])}|{v['miss_when_right']}/{v['right']}|")
        lines += ["", "### 实际存储与核对", "",
                  f"逐篇重建压缩字节、掩码与保留次数并核对输出 token。"
                  f"每篇第一道完整缓存问题与原解码路径核对，最大 logit 绝对差 {max(a['gap'] for a in audit):.6g}，首选一致。", "",
                  "|历史|最小 / 最大字节数|相对 Full 的平均压缩倍数|","|---|---:|---:|"]
        for tag in ARMS:
            sizes = [a[tag] for a in audit]
            factor = mean(a["full"]/a[tag] for a in audit)
            lines.append(f"|{tag}|{min(sizes):,} / {max(sizes):,}|{factor:.2f}|")
        lines += ["", "Full 与 exact 按 BF16 行内容计算，未另计索引。exact 超出目标预算，仅作诊断。"
                  "peak 和 norm 按序列化历史字节计费，不含推理工作区。", ""]
    lines += ["## 仅看局部词频能做到什么", "",
              "在词表开头（head）或结尾（tail）限定的词数内直接统计次数。二选一平局按半分，列表第十位并列时均匀抽取并求期望。", "",
              "|窗口|宽差|小差|十词期望命中|","|---|---:|---:|---:|"]
    for key,d in windows.items():
        lines.append(f"|{key}|{pct(d['wide'])}|{pct(d['close'])}|{d['list']:.2f}|")
    lines += ["", "局部规则不使用模型。它展示这些题能否借助局部线索解决，无法据此推断模型实际采用了该规则。"
              "同选位 exact 与 Full 还相差恢复行及后续位置偏移。仅凭 exact 仍答错不能定位到具体删位。", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="inspect complete mirror pairs without writing reports")
    args = ap.parse_args()
    protocol = (OUT/"protocol.json").read_text()
    require(trial.dump(trial.policy()) == protocol, "source or study changed")
    version = sha(protocol.encode())
    rows = cases()
    stats, audit = {}, []
    tables = dict(pairs=[], lists=[], presence=[], layouts=[])
    if not args.partial:
        expected = {f"{m}_{r['id']}.json" for m in MODELS for r in rows}
        require({f.name for f in trial.RAW.glob("*.json")} == expected, "incomplete run")
    for model in MODELS:
        pairs, lists, presence = [], [], []
        if not args.partial:
            tok = AutoTokenizer.from_pretrained(local_model(model), local_files_only=True)
            eos = GenerationConfig.from_pretrained(local_model(model), local_files_only=True).eos_token_id
            stop = {tok.eos_token_id, *(eos if isinstance(eos,list) else [eos])} - {None}
        for row in rows:
            doc = row["id"]
            if args.partial and not all((trial.RAW/f"{model}_{doc[:-1]}{letter}.json").exists() for letter in "ab"):
                continue
            data = json.loads((trial.RAW/f"{model}_{doc}.json").read_text())
            validate_record(data, row, model, version)
            if not args.partial:
                check = rebuild(data, row, tok, stop)
                audit.append(dict(model=model,id=doc,**check))
                print("checked",model,doc,flush=True)
            x, y, z = tabulate(data, row)
            pairs.extend(x)
            lists.extend(y)
            presence.extend(z)
        if not pairs:
            continue
        stats[model], layouts = summarize(pairs, lists, presence)
        tables["pairs"].extend(pairs)
        tables["lists"].extend(lists)
        tables["presence"].extend(presence)
        tables["layouts"].extend(layouts)
        print(model,"layouts",len(layouts)//len(ARMS),"wide, close, existence, list, penalized list")
        for arm, d in stats[model].items():
            print(arm, *(round(n,3) for n in (d["wide"]["acc"],d["close"]["acc"],d["presence"]["acc"],
                                            d["lists"]["1.0"]["correct"],d["lists"]["1.1"]["correct"])))
    if args.partial:
        return
    windows = local_baselines(rows)
    tables["audit"] = audit
    for k, table in tables.items():
        atomic(OUT/(k+".csv"),csv_text(table))
    atomic(OUT/"summary.json",dump(dict(stats=stats,windows=windows,version=version)))
    atomic(OUT/"report.md",report(stats,audit,tables["layouts"],windows))


if __name__ == "__main__":
    main()
