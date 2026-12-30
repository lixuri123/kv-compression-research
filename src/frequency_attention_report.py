"""Summarize attention interventions on paired word lists. No model inference."""
import argparse
import json
import random
from math import isfinite
from statistics import mean

from transformers import AutoTokenizer, GenerationConfig

import frequency_attention as experiment
from frequency_bank import MODELS, OUT, atomic, cases, dump, sha
from frequency_report import csv_text, list_result, require
import frequency_trial as trial
from frequency_trial import MAX_NEW, RAW
from packed import local_model

ROOT = experiment.OUT
ARMS = experiment.ARMS
COMPARISONS = (("pred4", "shuffle4"), ("pred4", "base"), ("pred_fixed4", "shuffle_fixed4"),
               ("gold4", "gold_shuffle4"), ("gold_fixed4", "gold_shuffle_fixed4"),
               ("pred4", "global4"), ("pred4", "word4"), ("pred4", "repeat11"))


def verify_generation(item, tok, eos, size=None):
    ids = item["tokens"]
    if size is None:
        size = len(tok)
    require(1 <= len(ids) <= MAX_NEW and all(type(v) is int and 0 <= v < size for v in ids),
            "invalid token sequence")
    require(item["stopped"] == (ids[-1] in eos) and eos.isdisjoint(ids[:-1]) and
            (item["stopped"] or len(ids) == MAX_NEW), "termination mismatch")
    require(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            == item["text"], "text does not match generated tokens")


def paired_hits(text, row, twin, baseline):
    """Use the original list parser and compare target sets, independent of order or ranks."""
    gold, other = set(row["top"]), set(twin["top"])
    require(len(gold) == len(other) == 10 and len(gold & other) == 2, "wrong mirrors")
    rated, seen = list_result(text, row)
    _, original = list_result(baseline, row)
    gained = (seen - original) & gold
    lost = (original - seen) & gold
    diff = len(gained) - len(lost)
    require(rated["correct"] - len(original & gold) == diff, "inconsistent gains and losses")
    return dict(**rated, base_hits=len(original & gold), delta=diff, gained=len(gained),
                lost=len(lost), win=int(diff > 0), loss=int(diff < 0),
                opposite=len(seen & other), mirror_gap=rated["correct"]-len(seen & other),
                new_words=" ".join(sorted(gained)), lost_words=" ".join(sorted(lost)))


def verify_record(d, row, model, version, old, reference, tok, eos, size=None):
    doc = row["id"]
    for item in (d, old, reference):
        require((item["model"], item["id"]) == (model, doc), "wrong model or document")
    require(d["version"] == version, "protocol mismatch")
    require(d["cache"] == old["sizes"]["128.peak"] == reference["sizes"]["128.peak"],
            "history fingerprint mismatch")
    require(0 < d["cache"]["payload"] <= d["cache"]["limit"], "invalid payload")
    require(d["mask_check"] is True and 0 <= d["mass_gap"] <= 2e-6 and
            0 <= d["replay_gap"] <= .002, "attention check failed")
    require(isfinite(d["seconds"]) and d["seconds"] >= 0, "invalid run time")
    for key in ("lists", "teacher", "n_selected"):
        require(set(d[key]) == set(ARMS), "missing or unexpected arm in "+key)
    slots = d["cache"]["slots"] - 12 * (36 if model == MODELS[0] else 32) * 8
    votes = reference["votes"]["128"]["peak"]
    require(len(votes) == 323 and len(old["copies"]["128"]) == len(row["words"]), "word dictionary")
    top = sorted(votes, key=lambda w: (-votes[w], w))[:10]
    require(len(d["pred_top"]) == 10 and top == d["pred_top"], "predicted words changed")
    order = sorted(row["top"])
    random.Random("prefix-v1/"+str(row["layout"])).shuffle(order)
    require(order == d["teacher_order"], "prefix target order mismatch")
    count = sum(votes[w] for w in top)
    gold = sum(n for n, w in zip(old["copies"]["128"], row["words"], strict=True) if w in row["top"])
    expected = dict.fromkeys(ARMS, count)
    expected.update(base=0, repeat11=0, word4=sum(votes.values()),
                    global2=slots, global4=slots, global8=slots)
    expected.update({k:gold for k in ARMS if k.startswith("gold")})
    require(d["n_selected"] == expected and all(type(x) is int and 0 <= x <= slots
            for x in d["n_selected"].values()), "number of intervened rows mismatch")
    overlaps = d["overlaps"]
    require(0 <= overlaps["pred_shuffle"] <= count and 0 <= overlaps["gold_shuffle"] <= gold
            and 0 <= overlaps["pred_gold"] <= min(count,gold), "invalid overlap")
    require(len(d["selection_sha"]) == 64 and all(c in "0123456789abcdef" for c in d["selection_sha"]),
            "missing mask fingerprint")
    for arm in ARMS:
        verify_generation(d["lists"][arm], tok, eos, size)
        for key in ("remaining", "all_words"):
            ps = d["teacher"][arm][key]
            require(len(ps) == 10 and all(isfinite(x) and 0 <= x <= 1.00001 for x in ps),
                    "invalid forced-prefix probability")


def rebuild(d, row, tok, lib, vocab, ref):
    """Reconstruct the intervention masks from the frozen bank without a model forward pass."""
    name = d["model"]
    x, _, seq, _ = experiment.read(name, row["id"], row["context"], tok)
    states, sizes, masks = trial.prepare(x)
    require(sizes["128.peak"] == d["cache"], "rebuilt history changed")
    state = states[trial.ARMS.index("128.peak")]
    _, info, votes = experiment.interventions(state,masks["128"],seq,lib,vocab,row,name)
    require(all(d[k] == v for k,v in info.items()), "rebuilt intervention mask changed")
    require(votes == ref["votes"]["128"]["peak"], "V row votes mismatch")


def tabulate(d, row, twin, old):
    lists, teacher = [], []
    key = dict(model=d["model"], id=row["id"], layout=row["layout"], mirror=row["mirror"])
    prior = old["lists"]["128.peak"]
    baseline = d["lists"]["base"]["text"]
    meta = dict(**key, seconds=d["seconds"], bytes=d["cache"]["payload"],
                mass_gap=d["mass_gap"], replay_gap=d["replay_gap"],
                pred_hits=len(set(d["pred_top"]) & set(row["top"])),
                pred_rows=d["n_selected"]["pred4"], gold_rows=d["n_selected"]["gold4"],
                selection_sha=d["selection_sha"], **d["overlaps"])
    for arm, penalty in (("base", "1.0"), ("repeat11", "1.1")):
        entry = prior[penalty]
        meta[arm+"_same"] = int(entry["tokens"] == d["lists"][arm]["tokens"])
        require(bool(meta[arm+"_same"]) == d["replay"][arm], "replay flag mismatch")
        meta[arm+"_old_hits"] = list_result(entry["text"], row)[0]["correct"]
        meta[arm+"_old_text"] = entry["text"]
        meta[arm+"_new_hits"] = list_result(d["lists"][arm]["text"], row)[0]["correct"]
    meta["full_hits"] = list_result(old["lists"]["full"]["1.0"]["text"], row)[0]["correct"]
    for arm in ARMS:
        item = d["lists"][arm]
        fields = paired_hits(item["text"], row, twin, baseline)
        lists.append(dict(**key, arm=arm, **fields, n_selected=d["n_selected"][arm],
                          stopped=int(item["stopped"]), tokens=len(item["tokens"]), text=item["text"]))
        z = d["teacher"][arm]
        for j, (p, a) in enumerate(zip(z["remaining"], z["all_words"], strict=True)):
            teacher.append(dict(**key, arm=arm, j=j, remaining=p, all_words=a, joint=p*a))
    return lists, teacher, meta


def compare(lists, teacher, audits):
    groups = sorted({r["layout"] for r in audits})
    require(groups and len(audits) == 2*len(groups), "missing mirror")
    for g in groups:
        require({r["mirror"] for r in audits if r["layout"] == g} == {0,1}, "incomplete layout")
    arms, layouts = {}, []
    for arm in ARMS:
        obs = [r for r in lists if r["arm"] == arm]
        probes = [r for r in teacher if r["arm"] == arm]
        require(len(obs) == len(audits) and len(probes) == len(obs)*10, "unbalanced arms")
        scores = {k:mean(r[k] for r in obs) for k in
                  ("correct","delta","opposite","mirror_gap","duplicate","distractor","outside",
                   "missing","without_and","all_hits","first_target","first_in_doc","n_selected",
                   "stopped","tokens")}
        scores.update({k:sum(r[k] for r in obs) for k in ("gained","lost","win","loss")})
        scores["teacher"] = {k:mean(r[k] for r in probes) for k in ("remaining","all_words","joint")}
        scores["teacher"]["initial_joint"] = mean(r["joint"] for r in probes if not r["j"])
        scores["teacher"]["late_joint"] = mean(r["joint"] for r in probes if r["j"] >= 5)
        arms[arm] = scores
    contrasts = []
    for a,b in COMPARISONS:
        for g in groups:
            z = [r for r in lists if r["layout"] == g and r["arm"] in (a,b)]
            require(len({(r["arm"],r["mirror"]) for r in z}) == len(z) == 4, "unpaired comparison")
            left, right = [[r for r in z if r["arm"]==t] for t in (a,b)]
            layouts.append(dict(model=z[0]["model"], layout=g, arm=a, reference=b,
                                hits=mean(r["correct"] for r in left),
                                reference_hits=mean(r["correct"] for r in right),
                                **{key+"_diff":mean(r[key] for r in left)-mean(r[key] for r in right)
                                   for key in ("correct","mirror_gap","first_target")}))
        values = [r["correct_diff"] for r in layouts if (r["arm"], r["reference"]) == (a,b)]
        contrasts.append(dict(arm=a, reference=b, layout_deltas=values, diff=mean(values),
                          wins=sum(x>0 for x in values), ties=values.count(0), losses=sum(x<0 for x in values)))
    summary = dict(pred_overlap=sum(r["pred_shuffle"] for r in audits)/sum(r["pred_rows"] for r in audits),
                   gold_overlap=sum(r["gold_shuffle"] for r in audits)/sum(r["gold_rows"] for r in audits),
                   pred_gold_fraction=sum(r["pred_gold"] for r in audits)/sum(r["pred_rows"] for r in audits),
                   documents=len(audits), layouts=len(groups), arms=arms, contrasts=contrasts,
                   pred4_above_both=all(r["diff"]>0 for r in contrasts[:2]),
                   full=mean(r["full_hits"] for r in audits), readout=mean(r["pred_hits"] for r in audits),
                   base_replayed=sum(r["base_same"] for r in audits),
                   repeat_replayed=sum(r["repeat11_same"] for r in audits),
                   max_replay_gap=max(r["replay_gap"] for r in audits),
                   max_mass_gap=max(r["mass_gap"] for r in audits))
    return summary, layouts


def report(models, audits, rebuilt=False):
    lines = ["# 相同压缩缓存上的注意力干预", "",
             "[方案](../../../docs/frequency_attention.md) · [冻结配置](protocol.json) · [逐篇输出](lists.csv) · "
             "[按布局对照](layouts.csv) · [给定前缀](teacher.csv) · [核对记录](audit.csv) · [汇总](summary.json)", "",
             "两款模型分别汇总。每篇都复用上一轮 128× peak 历史，每两个镜像共享一个布局。"
             "主要比较同批生成中 pred4 与 shuffle4 的十词命中差，同时检查 pred4 是否高于未干预的 base。"
             "各布局内先平均两篇镜像。每个对照只用一次固定随机置换，六个布局的差值只描述这组开发样本。", "",
             "pred 从带额外词典的 V 分类结果选词，gold 使用测试答案和原位置，均为诊断条件。"
             "shuffle 在层头内匹配干预行数。fixed 在本分支当前查询上保持普通历史总注意力，后续查询仍可与基准不同。"
             "global 改变全部普通行，word4 改变预测为词的全部普通行，repeat11 单独使用 1.1 重复惩罚。"
             "额外词典、读出和干预开销没有计入原历史字节，不能据此比较部署成本。", ""]
    for model, s in models.items():
        doc = s["documents"]
        n = s["layouts"]
        arms = s["arms"]
        test, ctrl = s["contrasts"][:2]
        verdict = "两项均为正" if s["pred4_above_both"] else "未同时高于两种对照"
        lines += [f"## {model}", "",
                  f"共 {doc} 篇，pred4 平均命中 {arms['pred4']['correct']:.2f} 个，"
                  f"相对 shuffle4 为 {test['diff']:+.2f} 个，相对 base 为 {ctrl['diff']:+.2f} 个。{verdict}。"
                  f"上一轮完整缓存平均命中 {s['full']:.2f} 个。本次读出器按固定次序打破并列，"
                  f"选中的十词平均含 {s['readout']:.2f} 个目标。", "",
                  "### 自由生成", "",
                  "|条件|十词命中|比 base|新增 / 丢失|首词命中|重复|表内干扰|表外|空位|镜像净命中|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a,z in arms.items():
            lines.append(f"|{a}|{z['correct']:.2f}|{z['delta']:+.2f}|{z['gained']} / {z['lost']}|"
                         f"{z['first_target']:.1%}|{z['duplicate']:.2f}|{z['distractor']:.2f}|"
                         f"{z['outside']:.2f}|{z['missing']:.2f}|{z['mirror_gap']:.2f}|")
        lines += ["", "计前十个英文词中不重复的目标。新增与丢失是相对同批 base 的目标总次数，"
                  "其余词数列为每篇均值。镜像净命中为按本篇答案计分减去按另一份镜像计分，共同目标抵消。", "",
                  "|条件|参照|每篇差|各布局配对差|胜 / 平 / 负|", "|---|---|---:|---|---:|"]
        for z in s["contrasts"]:
            vals = "、".join(f"{x:+g}" for x in z["layout_deltas"])
            lines.append(f"|{z['arm']}|{z['reference']}|{z['diff']:+.2f}|{vals}|"
                         f"{z['wins']} / {z['ties']} / {z['losses']}|")
        lines += ["", "### 给定相同的正确前缀", "",
                  "用前 0 至 9 个正确词分别作前缀，每个步长等权。候选概率为 323 个候选词在全词表的概率总和，"
                  "条件目标占比为候选内部尚未给出的正确词概率之和。联合概率先逐步相乘再取平均。"
                  "此检查使用正确前缀，不能换算成自由生成准确率。", "",
                  "|条件|候选概率|条件目标占比|联合概率|起始联合概率|给出 5 至 9 词后联合概率|",
                  "|---|---:|---:|---:|---:|---:|"]
        for a,z in arms.items():
            v = z["teacher"]
            lines.append(f"|{a}|{v['all_words']:.2%}|{v['remaining']:.2%}|{v['joint']:.2%}|"
                         f"{v['initial_joint']:.2%}|{v['late_joint']:.2%}|")
        lines += ["", "### 重放与配对核对", "",
                  f"已核对 {n} 个布局的缓存指纹、各条件选位数量、输出 token 和解码文本。"
                  + ("另从缓存逐篇重建并核对了干预掩码与 V 票数。" if rebuilt else "本次汇总未另行重建干预掩码。") +
                  f"pred 与其随机对照重合 {s['pred_overlap']:.1%}，gold 与其随机对照重合 {s['gold_overlap']:.1%}。"
                  f"pred 选中的普通行中，{s['pred_gold_fraction']:.1%} 为真实高频目标所在行。"
                  "重合率按各文档加总的行数计算。"
                  f"最大重放差 {s['max_replay_gap']:.4g}，最大总量偏差 {s['max_mass_gap']:.4g}。"
                  f"与旧批次逐 token 一致的有 base {s['base_replayed']}/{doc} 篇、"
                  f"repeat11 {s['repeat_replayed']}/{doc} 篇。配对差均以本批次为准。", ""]
        for r in audits:
            if r["model"] != model:
                continue
            for arm in ("base","repeat11"):
                if not r[arm+"_same"]:
                    lines.append(f"- {r['id']} 的 {arm} 重放与旧批次不同，"
                                 f"命中从 {r[arm+'_old_hits']} 到 {r[arm+'_new_hits']}。")
        lines.append("")
    return "\n".join(lines)


def run(partial=False, rebuild_masks=False):
    protocol = (ROOT/"protocol.json").read_bytes()
    version, plan = sha(protocol), json.loads(protocol)
    require(protocol == dump(experiment.spec()).encode(), "source or trial specification changed")
    rows = cases()
    require(plan["models"] == list(MODELS) and plan["arms"] == list(ARMS) and
            sorted(plan["ids"]) == sorted(r["id"] for r in rows), "cohort changed")
    by_layout = {(r["layout"],r["mirror"]):r for r in rows}
    expected = {f"{model}_{r['id']}.json" for model in MODELS for r in rows}
    available = {p.name for p in (ROOT/"raw").glob("*.json")}
    require(available <= expected and (partial or available == expected), "unexpected or missing records")
    source = OUT/"value_readout"
    existing_ver = sha((OUT/"protocol.json").read_bytes())
    source_ver = sha((source/"protocol.json").read_bytes())
    models = {}
    tables = dict(lists=[], teacher=[], audit=[], layouts=[])
    for model in MODELS:
        lists, teacher, audit = [], [], []
        tok = None
        for row in rows:
            twin = by_layout[row["layout"],1-row["mirror"]]
            if not all(f"{model}_{r['id']}.json" in available for r in (row,twin)):
                continue
            if tok is None:
                tok = AutoTokenizer.from_pretrained(local_model(model), local_files_only=True)
                size = len(tok)
                if rebuild_masks:
                    lib, vocab = experiment.get(model)
                end = GenerationConfig.from_pretrained(local_model(model),local_files_only=True).eos_token_id
                eos = {tok.eos_token_id, *(end if isinstance(end,list) else [end])} - {None}
            stem = f"{model}_{row['id']}.json"
            d = json.loads((ROOT/"raw"/stem).read_text())
            old = json.loads((RAW/stem).read_text())
            ref = json.loads((source/"raw"/stem).read_text())
            require(old["version"] == existing_ver and ref["version"] == source_ver, "stale baseline")
            verify_record(d,row,model,version,old,ref,tok,eos,size)
            if rebuild_masks:
                rebuild(d,row,tok,lib,vocab,ref)
            x, y, z = tabulate(d,row,twin,old)
            lists.extend(x)
            teacher.extend(y)
            audit.append(z)
        if not audit:
            continue
        s, layouts = compare(lists,teacher,audit)
        models[model] = s
        for k, records in (("lists",lists),("teacher",teacher),("audit",audit),("layouts",layouts)):
            tables[k].extend(records)
        print(model,"layouts",s["layouts"],"mean correct",
              {k: round(v["correct"],2) for k,v in s["arms"].items()})
        print("pred4 - shuffle4",s["contrasts"][0]["layout_deltas"],
              "pred4 - base",s["contrasts"][1]["layout_deltas"])
    if partial:
        print("records",len(available),"used",len(tables["audit"]))
        return
    require(len(tables["audit"]) == len(expected), "incomplete audit")
    rendered = report(models, tables["audit"], rebuild_masks)
    for k, table in tables.items():
        atomic(ROOT/(k+".csv"),csv_text(table))
    atomic(ROOT/"summary.json",dump(dict(version=version,rebuilt_masks=rebuild_masks,models=models)))
    atomic(ROOT/"report.md",rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="print complete layout pairs without writing")
    parser.add_argument("--rebuild", action="store_true", help="rebuild all masks and verify their SHA-256 hashes")
    args = parser.parse_args()
    run(args.partial, args.rebuild)
