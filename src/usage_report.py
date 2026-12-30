"""Compute cache reuse costs only from verified matched builds and free generations."""
import json
from pathlib import Path
from math import ceil, isfinite
from statistics import mean, median

OUT = Path(__file__).resolve().parents[1] / "results/usage"
MODELS = {"Qwen3-8B": "Qwen", "Meta-Llama-3.1-8B-Instruct": "Llama"}
ARMS = ("full", "32", "64")
MIB = 2**20


def crossover(extra, saved):
    if not (isfinite(extra) and isfinite(saved) and extra >= 0):
        raise ValueError("invalid build time")
    return max(1, ceil(extra / saved)) if saved > 0 else None


def data(model):
    build = json.loads((OUT / f"{model}_build.json").read_text())
    run = json.loads((OUT / f"{model}_serving.json").read_text())
    if any(build[k] != run[k] for k in ("model", "source", "id")) or model != run["model"]:
        raise ValueError("different history")
    n, reps = len(run["questions"]), run["reps"]
    rows = {(r["arm"], r["question"], r["rep"]): r for r in run["runs"]}
    if (n, reps) != (6, 3) or len(rows) != len(run["runs"]) or len(rows) != n*reps*len(ARMS):
        raise ValueError("incomplete or duplicate observations")
    layers = 36 if model == "Qwen3-8B" else 32
    stride = layers * 8 * 512
    if build["n"] * stride != build["full_bytes"]:
        raise ValueError("bad original byte count")
    for arm in ARMS:
        cache = run["resident"][arm]
        expected = build["full_bytes"] if arm == "full" else build["arms"][arm]["payload"]
        if cache["history"] != expected or cache["added"] != run["room"] * stride * 2:
            raise ValueError("cache byte discrepancy")
        if max(run["gaps"][arm]) >= .003:
            raise ValueError("initial logits diverged")
        for j in range(n):
            s = [rows[arm, j, k] for k in range(reps)]
            if sorted(z["order"] for z in s) != list(range(reps)):
                raise ValueError("unbalanced order")
            if len({tuple(z['tokens']) for z in s}) != 1:
                raise ValueError("not repeatable")
            for z in s:
                if not (0 < z["ttft"] <= z["wall"] < float("inf")
                        and 0 < len(z["tokens"]) <= run["limit"]
                        and z["prompt_tokens"] == rows["full", j, 0]["prompt_tokens"]
                        and z["doc"] == run["questions"][j][0]):
                    raise ValueError("invalid output")
    return build, run, rows


def text(x):
    return x.replace("|", "｜").replace("\n", " ").strip() or "（空）"


def disk_costs(model, build):
    records = json.loads((OUT / "reload.json").read_text())
    cost = {}
    for arm in ARMS:
        group = [r for r in records if r["model"] == model and r["arm"] == arm]
        sha = build["full_sha"] if arm == "full" else build["arms"][arm]["sha"]
        if sorted(r["rep"] for r in group) != [0, 1, 2] or any(r["sha"] != sha for r in group):
            raise ValueError("file read measurements must match the tested cache")
        cost[arm] = median(r["read_s"] for r in group)
    return cost


def estimate(values, extra):
    price = crossover(extra, mean(values))
    wins = sum(x > 0 for x in values)
    return f"{price}（{wins}/3 轮省时）" if price else f"无（{wins}/3 轮省时）"


def summary(model, title):
    b, run, rows = data(model)
    t = b["seconds"]
    count = len(run["questions"])
    group = range(count)
    repeats = range(run["reps"])
    lines = [f"## {title} · 正文 {b['n']:,} 个位置", "",
             f"[构建记录]({model}_build.json) · [逐次计时、问题和回答]({model}_serving.json)", "",
             f"预填 {t['prefill']:.2f} 秒，重放评分 {t['replay']:.2f} 秒，恢复位置 {t['restore']:.2f} 秒。"
             f"32× 编码 {t['encode_32']:.2f} 秒，64× 编码 {t['encode_64']:.2f} 秒。"
             f"每次请求为问题和输出共预留 {run['room']} 个 FP32 位置。", "",
             "|条件|历史 MiB|含预留 MiB|首次首词 s|复用首词 s|后续 ms/token|6 问总计 s|匹配|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    costs = []
    load = []
    storage = disk_costs(model, b)
    spilled = []
    ceiling = []
    no_cache = t["prefill"] + mean(rows["full",j,r]["wall"] for j in group for r in repeats)
    load.append("|每问重新预填|" + "|".join(f"{no_cache*i:.1f}" for i in (1, 6, 32)) + "|—|")
    for arm in ARMS:
        cache = run["resident"][arm]
        extra = 0 if arm == "full" else t["replay"] + t["restore"] + t["encode_" + arm]
        build = t["prefill"] + extra
        records = [rows[arm, j, r] for j in group for r in repeats]
        first = mean(z["ttft"] for z in records)
        later = sum(z["wall"] - z["ttft"] for z in records)
        later_n = sum(len(z["tokens"])-1 for z in records)
        wall = mean(z["wall"] for z in records)
        reload_wall = wall + storage[arm]
        if arm == "full":
            ref_reload = reload_wall
        against_reload = crossover(extra, ref_reload - reload_wall)
        spilled.append(f"|{arm}|{storage[arm]:.3f}|{build + count*reload_wall:.2f}|"
                       f"{'—' if arm == 'full' else (against_reload or '无')}|")
        versus_fresh = 1 if arm == "full" else crossover(build, no_cache - wall)
        totals = "|".join(f"{build + repeats_n*wall:.1f}" for repeats_n in (1, 6, 32))
        load.append(f"|{arm}|{totals}|{versus_fresh or '无'}|")
        hits = sum(rows[arm, j, 0]["match"] for j in group)
        lines.append(f"|{arm}|{cache['history']/MIB:.2f}|{sum(cache.values())/MIB:.2f}|"
                     f"{build+first:.2f}|{first:.3f}|{later*1000/later_n:.1f}|{build+count*wall:.2f}|{hits}/6|")
        if arm == "full":
            full_answers = wall * count
            continue
        ceiling.append(f"|{arm}|{extra:.2f}|{full_answers:.2f}|{extra - full_answers:+.2f}|"
                       f"{crossover(extra, full_answers/count)}|")
        equal = [j for j in group if rows[arm,j,0]["tokens"] == rows["full",j,0]["tokens"]]
        def diff(metric, subset):
            return [mean(rows["full",j,r][metric]-rows[arm,j,r][metric] for j in subset) for r in repeats]
        all_d = diff("wall", group)
        first_d = diff("ttft", group)
        common = estimate(diff("wall", equal), extra) if equal else "未知"
        costs.append(f"|{arm}|{extra:.2f}|{mean(all_d):+.3f}|{estimate(all_d,extra)}|"
                     f"{len(equal)}|{common}|{estimate(first_d,extra)}|")
    lines += ["", "|倍率|额外构建 s|每问省 s|全部回答持平问数|同输出题数|仅同输出持平问数|仅首词持平问数|",
              "|---|---:|---:|---|---:|---|---|", *costs, "",
              "给压缩方案一个理想上限，假如压缩后回答完全不耗时，六问能省下的最多是 Full 的六问回答耗时。"
              "若构建仍更贵，单独优化读取速度无法让这份文档的六问总耗时领先常驻 Full。", "",
              "|倍率|额外构建 s|最多省 s|理想情况下仍多耗 s|理论最少问数|",
              "|---|---:|---:|---:|---:|", *ceiling, "",
              "如果没有空间常驻 Full，每问都重做正文预填，比较基准会改变。下表按同一组六问的平均单问耗时折算。"
              "第一行使用分段预填加问题解码，未测将历史与问题拼成一次前向的实现。1 问和 32 问均为估算。", "",
              "|方案|1 问 s|6 问 s|32 问 s|相对每问重算的持平问数|",
              "|---|---:|---:|---:|---:|", *load, "",
              "如果每问都从本地文件读取历史，将[直接读取时间中位数](reload.md)加到每次请求。"
              "下面为分段估算，未计一次性写盘、解析、设备间传输和额外排队。持平问数受样本输出长度及机器负载影响。", "",
              "|条件|单次读回 s|含构建的 6 问 s|与逐次读回 Full 持平问数|",
              "|---|---:|---:|---:|", *spilled, "",
              "|证据段|问题|Full|32×|64×|", "|---|---|---|---|"]
    for j, (doc, q, refs) in enumerate(run["questions"]):
        preds = []
        for arm in ARMS:
            o = rows[arm, j, 0]
            preds.append(text(o["pred"])+(" ✓" if o["match"] else " ✗")+("" if o["stopped"] else "（截断）"))
        lines.append(f"|{doc}|{q.split('Question: ')[-1].strip()}|{'|'.join(preds)}|")
    lines += ["", "每轮分别先算六问总时间，再与 Full 比较。下表未计共同的预填时间和额外构建时间。", "",
              "|轮次|Full s|32× s|64× s|", "|---|---:|---:|---:|"]
    for r in repeats:
        lines.append("|"+str(r+1)+"|"+"|".join(f"{sum(rows[a,j,r]['wall'] for j in group):.2f}" for a in ARMS)+"|")
    peak = b["process_peak_mib"]
    lines += ["", f"构建进程累计 RSS 峰值在预填后为 {peak['prefill']/1024:.2f} GiB，"
              f"截至重放后为 {peak['replay']/1024:.2f} GiB，全部构建阶段最大值为 {max(peak.values())/1024:.2f} GiB。"
              "同一进程顺序执行，包含权重加载和中间张量。未对各分支单独重置，不能用峰值相减来归因。", ""]
    return lines


def main():
    lines = ["# 同一文档复用实测", "",
             "本轮 CPU 结果。两款 8B 模型分别读取同一份 20 段文档。每模型 6 个问题、3 种缓存、"
             "3 轮轮换出场顺序，共 54 次独立解码。各问复用相同正文，每次清空后缀的有效长度。"
             "第一问来自 RULER 开发题 qa_1-327，另外 5 问根据不同段落另写。"
             "匹配按规范化短答案与列出的别名精确比较。原题中 skateboard culture 与 skateboard 意义相符，"
             "在本表严格匹配下前者失分。这个指标会惩罚多余词，不能当作事实错误率。重复运行只用于计时。", "",
             "[测试协议](../../docs/usage.md) · [低倍率同题复核](quality.md) · [旧 GPU 样本](legacy_gpu.md) · [本地读回](reload.md)", "",
             "首次首词为一次实测构建加平均热首词，6 问总计为一次构建加三轮实际生成总耗时的均值。"
             "含预留列包含历史、后缀 KV 和读表等固定数组，不含模型、运行库和临时工作区。"
             "持平问数按额外构建时间除以平均每问节省时间向上取整，假设延迟与题目组成稳定。"
             "无表示该样本均值没有节省。各轮方向不一致时，无论估计多大，都不把数值当作可用的部署阈值。"
             "同输出要求逐 token 完全一致，防止较短的错误回答看起来更快。", ""]
    for model, title in MODELS.items():
        lines += summary(model, title)
    (OUT / "timing.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
