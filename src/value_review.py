"""Separate storage opportunity, task quality, and independent calibration gain."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from paired import paired

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "value_review"
MODELS = {"Qwen3-8B": 36 * 8, "Meta-Llama-3.1-8B-Instruct": 32 * 8}
PRIMARY = ("20.ref.rot44", "32.ref.rot44", "64.code.peak", "128.code.peak")
FRESH = {"125", "114", "071", "377"}
OLD = {"327": "stress", "012": "replication"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_run(folder, total):
    status = json.loads((ROOT / folder / "audit.json").read_text())
    if not (status["complete"] and status["rebuilt"] and not status["issues"]
            and status["records"] == status["expected"] == total):
        raise RuntimeError(f"{folder} lacks a complete, rebuilt audit")


def accounting(n, layers_heads, factor, new=512):
    """Count whole rows in the global budget, before assigning them to heads."""
    full = n * layers_heads * 512
    budget = min(full // factor, round(n / factor) * layers_heads * 512)
    common = 64 + layers_heads * (4 + 512)  # header, count, center
    old = (budget - common - 12 * 512 * layers_heads) // 68
    compact = (budget - common - 12 * 132 * layers_heads) // 68
    if min(old, compact) <= 0:
        raise ValueError("budget cannot fit precision controls")
    spent = common + 12 * 132 * layers_heads + compact * 68
    tail = new * layers_heads * 512
    return dict(n=n, ratio=factor, budget=budget, fixed_saving_pct=100 * 4560 * layers_heads / budget,
                ordinary_before=old / layers_heads, ordinary_after=compact / layers_heads,
                extra_per_head=(compact - old) / layers_heads, coverage_gain_pp=100 * (compact-old) / (n * layers_heads),
                new_tokens=new, ideal_history_plus_new=(full + tail) / (spent + tail))


def old_scores(name):
    scores = {}
    for block, folder in OLD.items():
        files = sorted((ROOT / "copy_cpu/raw").glob(f"{name}_*-{block}.jsonl"))
        if len(files) != 13:
            raise ValueError("old panel incomplete")
        for path in files:
            def rows(f):
                raw = [json.loads(s) for s in f.read_text().splitlines()]
                if len({r["arm"] for r in raw}) != len(raw):
                    raise ValueError("nonunique record")
                return {r["arm"]: r for r in raw}
            a = rows(path)
            b = rows(ROOT / folder / "raw" / path.name)
            if any(a["full"][k] != b["full"][k] for k in ("id", "source", "score", "tokens", "model")):
                raise ValueError("old runs have different inputs or Full outputs")
            i = a["full"]["id"]
            for tag in ("full", "64.peak.base", "128.peak.base", "128.ls.base", "128.norm.base", "128.dual.base"):
                scores.setdefault(tag, {})[i] = a[tag]["score"]
            for tag in ("64.bf16", "64.rot44", "64.v22"):
                if b[tag]["cap"] != a["64.peak.base"]["limit"] or b[tag]["payload"] > b[tag]["cap"]:
                    raise ValueError("different budget")
                scores.setdefault(tag, {})[i] = b[tag]["score"]
    return scores


def comparison(scores, label, controls):
    return paired(scores["full"], scores[label], {c: scores[c] for c in controls})


def historic():
    check_run("copy_cpu", 1196)
    out = {}
    for name in MODELS:
        scores = old_scores(name)
        out[name] = {
            "64": comparison(scores, "64.peak.base", ["64.bf16", "64.rot44", "64.v22"]),
            "128": comparison(scores, "128.peak.base", ["128.ls.base", "128.norm.base", "128.dual.base"])
        }
    return out


def working_point(gold, candidate):
    margin = paired(gold, candidate, {"floor": {i: 0.95 * s for i, s in gold.items()}})
    if not margin["scores"]["full"]:
        raise ValueError("zero full mean")
    floor = margin["pairwise"]["floor"]
    return dict(full=margin["scores"]["full"], score=margin["scores"]["candidate"],
                retained_pct=100 * margin["scores"]["candidate"] / margin["scores"]["full"],
                margin_pp=floor["gain_pp"], low=floor["strata_ci"][0], high=floor["strata_ci"][1],
                block_low=floor["block_ci"][0], block_high=floor["block_ci"][1],
                full_perfect=margin["full_correct"], lost=margin["errors_when_full_correct"],
                rescued=margin["recovered_vs_full"])


def fresh_rows(name, protocol):
    rows = {}
    with (ROOT / "expand_cpu/details.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] != name:
                continue
            i, tag = row["id"], row["arm"]
            doc = rows.setdefault(i, {})
            if tag in doc or i.rsplit("-", 1)[-1] not in FRESH:
                raise ValueError("repeated or ineligible item")
            doc[tag] = {k: int(row[k]) for k in ("n", "slots", "payload", "limit")}
            doc[tag]["score"] = float(row["score"])
    if set(rows) != set(protocol["ids"]) or len(rows) != 52:
        raise ValueError("missing fresh item")
    for doc in rows.values():
        if set(doc) != set(protocol["arms"]) or len(doc) != 44:
            raise ValueError("incomplete fresh arms")
        for tag, r in doc.items():
            if tag == "full":
                continue
            factor = int(tag.split(".")[0])
            if not (0 < r["payload"] <= r["limit"] <= doc["full"]["payload"] // factor):
                raise ValueError("budget mismatch")
            if factor in (64, 128) and tag.split(".")[1] == "code":
                peak = doc[f"{factor}.code.peak"]
                if any(peak[k] != r[k] for k in ("slots", "payload", "limit")):
                    raise ValueError("inconsistent matched storage")
    return rows


def same_budget(scores, factor):
    prefix = str(factor) + "."
    primary = next(i for i in PRIMARY if i.startswith(prefix))
    controls = sorted(k for k in scores if k.startswith(prefix) and k != primary)
    results = {"all": comparison(scores, primary, controls)}
    if factor >= 64:
        simple = [f"{factor}.code.{k}" for k in ("ls", "norm", "dual")]
        results["calibration"] = comparison(scores, primary, simple)
        results["reallocation"] = comparison(scores, simple[0], [prefix + "ref.exact22"])
    return results


def fresh():
    check_run("expand_cpu", 4576)
    protocol = json.loads((ROOT / "expand_cpu/protocol.json").read_text())
    if tuple(protocol["primaries"]) != PRIMARY or set(protocol["models"]) != set(MODELS):
        raise ValueError("unexpected primary arms")
    summary, results = [], {}
    for name in MODELS:
        doc = fresh_rows(name, protocol)
        scores = {k: {i: d[k]["score"] for i, d in doc.items()} for k in protocol["arms"]}
        for k, s in scores.items():
            if k == "full":
                continue
            def group(needle):
                return mean(v for i, v in s.items() if i.startswith("niah_") == needle) * 100
            summary.append(dict(model=name, arm=k, primary=k in PRIMARY,
                                **working_point(scores["full"], s), niah=group(True), other=group(False),
                                history_ratio=sum(d["full"]["payload"] for d in doc.values()) /
                                              sum(d[k]["payload"] for d in doc.values()),
                                slot_pct=mean(d[k]["slots"] / d["full"]["slots"] for d in doc.values()) * 100))
        results[name] = {str(r): same_budget(scores, r) for r in (20, 32, 64, 128)}
    return summary, results

def interval_text(d):
    lo, hi = d["strata_ci"]
    return f'{d["gain_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def render_old(old):
    lines = ["# 原先 26 道开发题的同题复核", "",
             "编号 327、012。按输入摘要、Full 生成 token 及评分对齐。每个模型 13 个任务，每任务两题。"
             "表内为百分制得分，差值为百分点，括号内为按任务分层、逐题配对的 95% 重抽样区间。", "",
             "|模型|Full|64× BF16|64× rot44|64× v22|64× peak|peak − v22|分数相同|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, tests in old.items():
        s = tests["64"]["scores"]
        d = tests["64"]["pairwise"]["64.v22"]
        lines.append(f'|{name}|{s["full"]:.2f}|{s["64.bf16"]:.2f}|{s["64.rot44"]:.2f}|'
                     f'{s["64.v22"]:.2f}|{s["candidate"]:.2f}|{interval_text(d)}|{d["unchanged"]}/26|')
    lines += ["", "v22 采用固定位置 BF16 和普通位置 K2V2。升级到 peak 同时改变了固定位置精度、保留数量和 Key 比例。"
              "下表才把比例的影响单独分离出来。每次重抽样重新选择最高分的简单比例对照。", "",
              "|模型|128× ls|norm|dual|peak|peak − 最强简单对照|", "|---|---:|---:|---:|---:|---:|"]
    for name, tests in old.items():
        s = tests["128"]["scores"]
        d = tests["128"]["against_best"]
        lines.append(f'|{name}|{s["128.ls.base"]:.2f}|{s["128.norm.base"]:.2f}|'
                     f'{s["128.dual.base"]:.2f}|{s["candidate"]:.2f}|{interval_text(d)}|')
    return "\n".join(lines) + "\n"


def render(summary, results):
    lines = ["# 52 道新开发题的压缩价值复核", "",
             "[原始报告](../expand_cpu/report.md) · [所有分支](working_points.csv) · [配对比较](comparisons.json)"
             " · [旧样本](old.md) · [预算推算](budgets.csv)", "",
             "仅汇总已完成全部核验的 4,576 条输出。两个模型使用相同的 52 道题。Full 和压缩得分为 13 项任务的百分制宏平均。"
             "保留率为两者之比。95% 门槛列显示压缩分数减去 0.95 × Full，单位为百分点。"
             "丢失 / 恢复分别为从满分变为非满分及反方向的题数。", "",
             "|模型|预设主方法|实际历史倍率|Full|压缩|保留率|95% 门槛差|任务内 95%|四区组 95%|丢失 / 恢复|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    primary = [s for s in summary if s["primary"]]
    for r in primary:
        lines.append(("|{model}|{arm}|{history_ratio:.2f}|{full:.2f}|{score:.2f}|{retained_pct:.2f}%|"
                      "{margin_pp:+.2f}|[{low:+.2f}, {high:+.2f}]|[{block_low:+.2f}, {block_high:+.2f}]|"
                      "{lost} / {rescued}|").format(**r))
    lines.append("")
    for label, keys in (("按点估计", ["margin_pp"]), ("按两种重抽样区间下界", ["low", "block_low"])):
        ok = [int(k.split(".")[0]) for k in PRIMARY
              if all(r[q] >= -1e-10 for r in primary if r["arm"] == k for q in keys)]
        lines.append(f"{label}，两模型同时达到 Full 95% 的最大实测主档位为 {max(ok)} 倍。" if ok
                     else f"{label}，没有两模型同时达到 Full 95% 的实测主档位。")
        lines.append("")
    lines.extend(["## 增量来自哪一步", "",
                  "回收空间比较 ls 与 exact22，普通行均为两位，固定位置从 BF16 改成四位并增加普通行。"
                  "比例校正比较 peak 与同位置同码字的 ls、norm、dual。全部对照包含置换等诊断分支。"
                  "各组每次重抽样都重新取最高分对照。均为百分点和分层 95% 区间。", "",
                  "|模型|倍率|比较|候选得分|最高对照|对照得分|差值及区间|", "|---|---:|---|---:|---|---:|---:|"])
    for name, by_budget in results.items():
        for b, tests in by_budget.items():
            for key, comp in tests.items():
                k = {"all": "主方案与全部对照", "calibration": "比例校正", "reallocation": "回收空间"}[key]
                s, best = comp["scores"], comp["best"]
                lines.append(f'|{name}|{b}|{k}|{s["candidate"]:.2f}|{best}|{s[best]:.2f}|'
                             f'{interval_text(comp["against_best"])}|')
    lines.extend(["", "按任务内和按同编号区组分别重抽 5,000 次。只有四个区组，且分支众多，"
                  "这些区间用于开发阶段的稳定性判断。独立确认集仍未使用。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    budget = [dict(model=name, **accounting(n, lh, factor))
              for name, lh in MODELS.items() for n in (4096, 8192, 16384, 32768, 65536)
              for factor in (16, 20, 32, 64, 96, 128, 192, 256)]
    write_csv(OUT / "budgets.csv", budget)
    old = historic()
    (OUT / "old.json").write_text(json.dumps(old, indent=2) + "\n")
    (OUT / "old.md").write_text(render_old(old))
    if not args.old_only:
        summary, results = fresh()
        write_csv(OUT / "working_points.csv", summary)
        (OUT / "comparisons.json").write_text(json.dumps(results, indent=2) + "\n")
        (OUT / "report.md").write_text(render(summary, results))


if __name__ == "__main__":
    main()

