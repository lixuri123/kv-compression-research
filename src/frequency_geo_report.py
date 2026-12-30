"""Audit the geometry-only attention run without loading any model weights."""
import argparse
import json
import math
import re
from collections import defaultdict
from statistics import mean

import torch
from transformers import AutoTokenizer, GenerationConfig

import frequency_geo_decode as experiment
import frequency_transfer as transfer
import frequency_trial as trial
from frequency_bank import OUT, MODELS, cases, atomic, dump, sha
from frequency_report import list_result, csv_text, require
from packed import local_model

ROOT = experiment.ROOT
CONTROLS = ("base", "random4", "global4")


def verify_generation(item, tok, eos, cap, size=None):
    ids = item["tokens"]
    if size is None:
        size = len(tok)
    require(1 <= len(ids) <= cap and all(type(i) is int and 0 <= i < size for i in ids),
            "invalid token count or ID")
    require(item["stopped"] is (ids[-1] in eos) and eos.isdisjoint(ids[:-1]) and
            (item["stopped"] or len(ids) == cap), "termination mismatch")
    require(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            == item["text"], "text does not match generated tokens")


def verify_record(record, model, doc, plan, version, cap, tok, eos, size=None):
    require((record["model"], record["id"], record["version"], record["cap"]) ==
            (model, doc, version, cap), "record identity or protocol mismatch")
    seed = int(sha(("geo1/"+model+"/"+doc).encode())[:14], 16)
    require(record["seed"] == seed, "random control seed mismatch")
    require(set(record["lists"]) == set(plan["arms"]), "incomplete arms")
    require(0 <= record["replay_gap"] <= .002 and
            0 <= record["select_s"] <= record["seconds"] and math.isfinite(record["seconds"]),
            "replay or timing mismatch")
    cache = record["cache"]
    require(0 < cache["payload"] <= cache["limit"] and re.fullmatch("[a-f0-9]{64}",cache["sha"]),
            "invalid cache size or SHA")
    info = record["mask"]
    counts = info["counts"]
    require(set(counts) == set(info["digests"]) == {*plan["methods"], "base", "global", "random"},
            "missing selectors")
    n = cache["slots"] - 12*8*(36 if model == MODELS[0] else 32)
    require(counts["global"] == n and counts["base"] == 0 and 0 < counts["random"] <= n and
            all(counts[k] == counts["random"] for k in plan["methods"]), "quota mismatch")
    require(all(re.fullmatch("[a-f0-9]{64}",v) for v in info["digests"].values()) and
            info["digests"]["base"] == sha(bytes(n)) and
            info["digests"]["global"] == sha(bytes([1])*n), "invalid mask hashes")
    for item in record["lists"].values():
        verify_generation(item, tok, eos, cap, size)


@torch.inference_mode()
def rebuild(record, plan, tok):
    state, meta, query, limit = experiment.inputs(record["model"],tok,record["id"])
    require(record["cache"] == meta and record["cap"] == limit and len(query) > 0,
            "rebuilt history mismatch")
    selected = experiment.select(state,plan["methods"],record["seed"])
    for mask in selected:
        n = len(mask["global"])
        expected = round(.15*n) if n >= 16 else 0
        require(all(mask[k].sum().item() == expected for k in (*plan["methods"], "random")),
                "per-head quota mismatch")
    require(experiment.mask_info(selected) == record["mask"], "selection fingerprint mismatch")


def reference(record, plan):
    """An absent legacy prediction is distinct from a failed replay."""
    model, doc = record["model"], record["id"]
    stem = f"{model}_{doc}"
    if doc in plan["cases"]:
        old = json.loads((trial.RAW/(stem+".json")).read_text())
        require((old["model"],old["id"],old["version"]) == (model,doc,plan["study"])
                and record["cache"] == old["sizes"]["128.peak"], "different synthetic history")
        return "frequency", old["lists"]["128.peak"]["1.0"]
    require(doc in transfer.DOCS, "not an allowed transfer case")
    for run in ("replay_fit", "expand_cpu"):
        f = OUT.parent/run/"raw"/(stem+".jsonl")
        if not f.exists():
            continue
        same = [x for x in map(json.loads,f.read_text().splitlines()) if x["arm"] == transfer.ARM]
        if not same:
            continue
        require(len(same) == 1, "ambiguous legacy prediction")
        old = same[0]
        require((old["model"],old["id"],old["split"],old["task"]) == (model,doc,"dev","cwe")
                and all(old[k] == record["cache"][k] for k in ("slots","payload","limit","sha")),
                "different development cache")
        return run, dict(tokens=old["tokens"],text=old["pred"],stopped=old["stopped"])
    return None, None


def metrics(text, row, twin=None):
    if twin is None:
        require(row["id"] in transfer.DOCS and row["split"] == "dev", "not a selected dev row")
        graded = transfer.grade_transfer(text,row)
        first = transfer.ENGLISH.findall(text.lower())[:10]
        return dict(**graded, opposite=None, mirror_gap=None, duplicate=len(first)-len(set(first)),
                    missing=10-len(first), distractor=None, outside=None)
    r, seen = list_result(text,row)
    require(row["layout"] == twin["layout"] and row["mirror"] != twin["mirror"] and
            len(set(row["top"]) & set(twin["top"])) == 2, "not a mirror pair")
    opposite = len(seen & set(twin["top"]))
    return dict(score=None,strict=r["all_hits"],strict10=r["correct"],opposite=opposite,
                mirror_gap=r["correct"]-opposite,
                **{k:r[k] for k in ("duplicate","missing","distractor","outside")})


def tabulate(record, row, twin, plan):
    source, ref = reference(record, plan)
    base = record["lists"]["base"]
    old_ok = (all(base[k] == ref[k] for k in ("tokens","text","stopped")) if ref is not None else None)
    counts = record["mask"]["counts"]
    common = dict(model=record["model"],dataset="synthetic" if twin is not None else "dev",
                  id=record["id"],unit=row["layout"] if twin is not None else row["id"],
                  payload=record["cache"]["payload"],sha=record["cache"]["sha"],
                  ordinary=counts["global"],quota=counts["random"],history_source=source,
                  replay_equal=old_ok, gap=record["replay_gap"],select_s=record["select_s"],
                  seconds=record["seconds"])
    result = []
    for tag in plan["arms"]:
        item = record["lists"][tag]
        rule = "base" if tag == "base" else tag[:-1]
        result.append(dict(**common,arm=tag,selected=counts[rule],
                           **metrics(item["text"],row,twin),tokens=len(item["tokens"]),
                           stopped=item["stopped"],text=item["text"]))
    return result


def paired(rows, primary, control, metric, size):
    units = defaultdict(list)
    actual = {a["id"]:a for a in rows if a["arm"] == primary}
    other = {a["id"]:a for a in rows if a["arm"] == control}
    require(actual and actual.keys() == other.keys(), "unpaired contrasts")
    for doc, x in actual.items():
        y = other[doc]
        require(x["unit"] == y["unit"],"unpaired unit")
        units[x["unit"]].append(x[metric]-y[metric])
    require(all(len(vals) == size for vals in units.values()), "partial unit")
    diffs = {str(k):mean(units[k]) for k in sorted(units)}
    return dict(delta=mean(diffs.values()),units=diffs,wins=sum(t>0 for t in diffs.values()),
                ties=sum(t==0 for t in diffs.values()),losses=sum(t<0 for t in diffs.values()))


def summarize(rows, plan, synthetic):
    # Measure timing once per multi-arm run, never once per generation.
    base = [r for r in rows if r["arm"] == "base"]
    require(base and len(rows) == len(base)*len(plan["arms"]), "wrong record count")
    arms = {}
    for tag in plan["arms"]:
        group = [r for r in rows if r["arm"] == tag]
        fields = ("strict10","strict","duplicate","missing","tokens","stopped","selected")
        fields += ("opposite","mirror_gap","distractor","outside") if synthetic else ("score",)
        arms[tag] = {k:mean(r[k] for r in group) for k in fields}
    primary = plan["methods"][0]+"4"
    compare = ("strict10","mirror_gap") if synthetic else ("score","strict10","strict")
    diffs = {arm:{k:paired(rows,primary,arm,k,2 if synthetic else 1) for k in compare}
             for arm in CONTROLS}
    replays = [r for r in base if r["replay_equal"] is not None]
    return dict(documents=len(base),arms=arms,primary=primary,contrasts=diffs,
                replays=len(replays),matched=sum(r["replay_equal"] for r in replays),
                mismatches=[r["id"] for r in replays if not r["replay_equal"]],
                max_gap=max(r["gap"] for r in base),
                bytes=[min(r["payload"] for r in base),max(r["payload"] for r in base)],
                ordinary=mean(r["ordinary"] for r in base),quota=mean(r["quota"] for r in base),
                select_s=mean(r["select_s"] for r in base),seconds=mean(r["seconds"] for r in base))


def report(summary):
    primary = summary["primary"]
    out = ["# 在相同 128× 历史上改变注意力读取", "",
           "[冻结方案](protocol.json) · [逐篇生成与评分](lists.csv) · [配对差及复核](summary.json) · "
           "[合成词表的离线筛选](../screen.csv)", "",
           f"预设主比较为 {primary} 分别减去 base、random4 和 global4。"
           "分支尾数是选中位置在注意力归一化前的乘数。例如 4 表示给分数加 ln(4)，最终注意力质量取决于其他位置。"
           "2 倍、8 倍及其他候选仅作补充。各分支都使用同一份 128.peak 历史，base 是未加偏置的贪心重放。", "",
           "对同一层头内的普通 V 行先去均值并归一化。nearest 按最大邻居余弦相似度排序，"
           "gap 按最大值与第 ⌈0.1n⌉ 近邻相似度的差排序，排除自身。"
           "各几何规则和 random 在至少有 16 行的头中各选约 15%，逐头配额相同。"
           "global 覆盖全部普通行。各强度复用同一掩码。起始四行、恢复八行和新生成位置均无偏置。"
           "选行无需词典或测试标签，离线筛选用了同批合成词表的标签，因此这批结果只用于开发。", "",
           "合成集有 6 个布局各两份镜像，命中为前十词位中不重复的正确词数，"
           "镜像净命中为同一输出按本篇目标计分减去按镜像目标计分。"
           "原始 CWE 只用五个缓存齐备的开发题。原分按全文子串匹配，范围 0 到 100。"
           "另列全文整词命中和前十词位整词命中，范围 0 到 10。重复占用词位，连字符连接的词作为一个整体。"
           "两类题分开分析，原分与整词分不混用。", ""]
    verified = "逐篇重建了缓存与选择掩码，核对了字节和掩码摘要、每头配额。" if summary["rebuilt_masks"] else \
        "未重新构建缓存或复算掩码。可用 --rebuild 追加复核。"
    for model, groups in summary["models"].items():
        out += [f"## {model}", ""]
        for key, s in groups.items():
            syn = key == "synthetic"
            if syn:
                title = "合成词表"
                names = {"strict10":"前十命中","mirror_gap":"镜像净命中"}
                unit = "各布局先对两份镜像求平均，按布局编号排序"
                columns = ("strict10","opposite","mirror_gap","duplicate","distractor","outside","missing")
                header = "前十命中|按镜像计分|镜像净命中|重复|表内干扰|表外词|空缺"
            else:
                title = "原始 CWE 开发题"
                names = {"score":"原分","strict10":"前十整词","strict":"全文整词"}
                unit = "各题按编号排序"
                columns = ("score","strict","strict10","duplicate","missing")
                header = "原分|全文整词|前十整词|重复|空缺"
            out += [f"### {title}（{s['documents']} 篇）", "",
                    f"|分支|{header}|达到上限未停|", "|---|"+"---:|"*(len(columns)+1)]
            for arm, stats in s["arms"].items():
                fields = "|".join(f"{stats[k]:.2f}" for k in columns)
                out.append(f"|{arm}|{fields}|{1-stats['stopped']:.1%}|")
            units = s["contrasts"]["base"][next(iter(names))]["units"]
            out += ["", f"以下均为 {primary} 减去对照，{unit}（{'、'.join(units)}）。", "",
                    "|对照|指标|平均差|胜 / 平 / 负|配对差|","|---|---|---:|---:|---|"]
            for tag, metrics_ in s["contrasts"].items():
                for metric, c in metrics_.items():
                    diffs = "、".join(f"{d:+g}" for d in c["units"].values())
                    out.append(f"|{tag}|{names[metric]}|{c['delta']:+.2f}|"
                               f"{c['wins']} / {c['ties']} / {c['losses']}|{diffs}|")
            main = next(iter(names))
            d = [s["contrasts"][arm][main]["delta"] for arm in CONTROLS]
            if min(d) > 0:
                note = "本组均值高于三项对照。应结合各单位的配对差判断增益是否集中于个别样本。"
            elif d[0] > 0:
                note = "比基线有提升，但至少一项干预对照达到相同或更高均值，仍不能将增益归因于几何选位。"
            else:
                note = "相对基线未见均值提升，不能由离线富集推断生成质量提高。"
            out += ["", f"按{names[main]}衡量，{note}", "",
                    f"历史载荷 {s['bytes'][0]:,} 至 {s['bytes'][1]:,} 字节。每篇普通行平均 {s['ordinary']:,.0f}，"
                    f"各几何规则和 random 平均选 {s['quota']:,.0f} 行。"
                    f"联合选位每篇平均 {s['select_s']:.3f} 秒，整组运行每篇平均 {s['seconds']:.2f} 秒。"
                    f"首步未干预分支与单独运行的最大 logit 绝对差 {s['max_gap']:.6g}。", "",
                    f"可取得 {s['replays']} 份旧回答，{s['matched']} 份逐 token、文本和结束状态一致。"
                    f"缺少旧回答 {s['documents']-s['replays']} 份。"
                    + ("不一致的文档为 " + "、".join(s["mismatches"]) + "。差值使用本轮同期 base。"
                       if s["mismatches"] else ""), ""]
    out += ["## 核对范围与开销", "", verified+"所有续写都按本地分词器反解核对，并检查了停止符和长度。"
            "重建不含模型推理。合成参考来自原词频实验的 128.peak 贪心分支，"
            "开发题参考只取有相同字节指纹的 replay_fit 或 expand_cpu 旧生成。", "",
            "历史载荷仅计序列化缓存。读出还需临时布尔掩码、分块相似度矩阵和各分支浮点偏置。"
            "每个布尔掩码至少占普通行数对应的字节，浮点偏置按分桶长度分配，另含填充和续写空间。"
            "联合选位耗时覆盖本轮所有规则，整组耗时还含缓存重建和多分支解码，不能作为单方法的在线延迟。"
            "本轮只使用开发数据和单个随机掩码种子，不支持 SOTA、部署加速或跨任务泛化结论。", ""]
    return "\n".join(out)


def run(partial=False, rebuild_masks=False):
    raw = (ROOT/"protocol.json").read_text()
    plan = experiment.protocol()
    require(raw == dump(plan), "geometry protocol or code changed")
    require(dump(trial.policy()) == (OUT/"protocol.json").read_text(), "old frequency trial changed")
    version = sha(raw.encode())
    syn = {r["id"]:r for r in cases()}
    twins = {(r["layout"],r["mirror"]):r for r in syn.values()}
    require(set(syn) == set(plan["cases"]) and tuple(plan["transfer"]) == transfer.DOCS, "changed cohort")
    expected = {f"{m}_{doc}.json" for m in MODELS for doc in (*syn,*transfer.DOCS)}
    available = {f.name for f in experiment.RAW.glob("*.json")}
    require(available <= expected and (partial or available == expected), "missing or unexpected record")
    result = dict(version=version,rebuilt_masks=rebuild_masks,primary=plan["methods"][0]+"4",models={})
    lists = []
    for model in MODELS:
        rows = defaultdict(list)
        tok = None
        for doc in (*syn,*transfer.DOCS):
            filename = f"{model}_{doc}.json"
            if filename not in available:
                continue
            if doc in syn:
                row = syn[doc]
                twin = twins[row["layout"],1-row["mirror"]]
                if f"{model}_{twin['id']}.json" not in available:
                    continue
                cap = trial.MAX_NEW
            else:
                row = transfer._development_row(doc)
                require(row["id"] == doc and row["split"] == "dev","unexpected development row")
                twin, cap = None, int(row["max_new"])
            if tok is None:
                tok = AutoTokenizer.from_pretrained(local_model(model),local_files_only=True)
                size = len(tok)
                stop = GenerationConfig.from_pretrained(local_model(model),local_files_only=True).eos_token_id
                eos = {tok.eos_token_id, *(stop if isinstance(stop,list) else [stop])} - {None}
            record = json.loads((experiment.RAW/filename).read_text())
            verify_record(record,model,doc,plan,version,cap,tok,eos,size)
            if rebuild_masks:
                rebuild(record,plan,tok)
                print("verified",model,doc,flush=True)
            output = tabulate(record,row,twin,plan)
            rows[output[0]["dataset"]].extend(output)
            lists.extend(output)
        if not rows:
            continue
        groups = result["models"][model] = {}
        for kind, data in rows.items():
            s = groups[kind] = summarize(data,plan,kind=="synthetic")
            key = "strict10" if kind=="synthetic" else "score"
            print(model,kind,s["documents"],key,{k:round(v[key],2) for k,v in s["arms"].items()})
            print(s["primary"],"minus controls",{k:round(c[key]["delta"],2) for k,c in s["contrasts"].items()},
                  "matched",s["matched"],"of",s["replays"])
    print("available",len(available),"used",len(lists)//len(plan["arms"]))
    if partial:
        return result
    require(len(lists) == len(expected)*len(plan["arms"]), "missing scores")
    markdown = report(result)
    atomic(ROOT/"lists.csv",csv_text(lists))
    atomic(ROOT/"summary.json",dump(result))
    atomic(ROOT/"report.md",markdown)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true",help="print complete pairs and available dev rows only")
    parser.add_argument("--rebuild",action="store_true",help="reconstruct and check compressed state and mask hashes")
    args = parser.parse_args()
    run(args.partial,args.rebuild)

