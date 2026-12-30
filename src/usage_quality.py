"""Offline paired quality audit for previously generated KV caches. No model I/O."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from grade import score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = {"Qwen3-8B": ("Qwen", 36 * 8), "Meta-Llama-3.1-8B-Instruct": ("Llama", 32 * 8)}
MIB = 2**20
ARMS = {
    "full": "Full",
    "20x.replay.rot44": "20× rot44",
    "32x.replay.rot44": "32× rot44",
    "64.rot44": "64× rot44",
    "64.v22": "64× v22",
    "64.peak.base": "64× peak",
}


def keyed(rows):
    result = {}
    for r in rows:
        if r["arm"] in result:
            raise ValueError(f"Duplicate arm {r['arm']}")
        result[r["arm"]] = r
    return result


def raw(folder, filename):
    file = RESULTS / folder / "raw" / filename
    return keyed(json.loads(line) for line in file.read_text().splitlines())


def paired(model, case):
    older = case["id"].endswith("-327")
    filename = f"{model}_{case['id']}.jsonl"
    replay = raw("cpu_replay" if older else "replication", filename)
    stress = raw("stress", filename) if older else replay
    copy = raw("copy_cpu", filename)
    full = copy["full"]
    for control in (replay["full"], stress["full"]):
        for key in ("id", "model", "task", "source", "tokens", "pred", "score", "payload"):
            if control[key] != full[key]:
                raise ValueError((filename, "unmatched full", key))
    rows = {arm: (copy if arm in ("full", "64.peak.base")
                  else stress if arm.startswith("64.") else replay)[arm] for arm in ARMS}
    heads = MODELS[model][1]
    n = full["n"]
    for arm, r in rows.items():
        if (r["split"] != "dev" or r["model"] != model or r["id"] != case["id"]
                or r["task"] != case["task"] or r["source"] != full["source"]
                or r.get("n", r.get("n_ctx")) != n or score(case, r["pred"]) != r["score"]):
            raise ValueError((filename, arm, "unmatched input or score"))
        if arm == "full":
            if r["slots"] != heads * n or r["payload"] != heads * n * 512:
                raise ValueError((filename, "invalid full length"))
            continue
        scale = int(arm[:2])
        budget = min(n * heads * 512 // scale, round(n / scale) * heads * 512)
        fixed = 132 if arm == "64.peak.base" else 512
        per = 160 if arm.endswith("rot44") else 68
        ordinary = r["slots"] - 12 * heads
        size = 64 + heads * (4 + 512 + 12 * fixed) + ordinary * per
        if (ordinary <= 0 or size != r["payload"] or budget != r.get("cap", r.get("limit"))
                or not 0 <= budget - size < per):
            raise ValueError((filename, arm, "unexpected bytes", size, r["payload"], budget))
    return rows


def ruler():
    with (ROOT / "data/ruler.jsonl").open() as f:
        cases = [r for r in map(json.loads, f) if r["split"] == "dev"
                 and r["id"].endswith(("-327", "-012"))]
    tasks = Counter(r["task"] for r in cases)
    if len(tasks) != 13 or set(tasks.values()) != {2} or len({r["id"] for r in cases}) != 26:
        raise ValueError("expected two complete 13-task blocks")
    lines = [
        "# 低倍率方案和 64× 对同一批问题的影响", "",
        "仅复算已有输出。RULER 4K 开发区组 327、012 共 26 题，13 个任务各两题。"
        "Qwen3-8B 与 Llama-3.1-8B-Instruct 各自按题配对。"
        "得分为 13 项等权均分，允许部分命中。降、平、升按单题相对 Full 的原始分数统计。"
        "位置占比含恢复位置。每篇平均 MiB 按序列化历史字节计，未计运行时开销。", "",
        "|模型|方案|均分|降 / 平 / 升|每篇 MiB|位置占比|",
        "|---|---|---:|---:|---:|---:|",
    ]
    changes = []
    for model, (short, _) in MODELS.items():
        docs = [paired(model, case) for case in cases]
        for arm, label in ARMS.items():
            values = [d[arm] for d in docs]
            delta = [r["score"] - d["full"]["score"] for r, d in zip(values, docs)]
            counts = [sum(x < 0 for x in delta), delta.count(0), sum(x > 0 for x in delta)]
            fraction = mean(d[arm]["slots"] / d["full"]["slots"] for d in docs)
            lines.append(f"|{short}|{label}|{100*mean(r['score'] for r in values):.2f}|"
                         f"{' / '.join(map(str, counts))}|{mean(r['payload'] for r in values)/MIB:.3f}|"
                         f"{100*fraction:.2f}%|")
            items = [f"{r['id']} {x*100:+.2f}" for r, x in zip(values, delta) if x]
            if items:
                changes.append(f"|{short}|{label}|{'、'.join(sorted(items))}|")
    return lines + [
        "", "### 逐题变化（百分点，未列出表示持平）", "",
        "|模型|方案|题号与相对 Full 的分差|", "|---|---|---|", *changes, "",
        "Qwen 在各压缩条件都找回了同一道 qa_2-327。单道题从零变满分能抬高整体 3.85 分，"
        "所以平均超过 Full 仍会有其他题退步。Llama 的 20× rot44、64× peak 都与 Full 逐题同分。"
        "两组样本用于开发，不能据此确定部署时的质量下限。", "",
        "rot44 对普通 K、V 各用 4 位，v22 和 peak 各用 2 位。peak 还把 12 个固定位置从 BF16 降到 4 位并调整 K 的比例。"
        "同为 64×，不同方案实际保留的行数和回答分数差异很大。比较 20×、32× rot44 与 64× peak 时，编码和选位数量同时变化。"
        "未找到这批题上同实现的本地 16× 记录，外部公开 16× 预测不混入此表。", "",
        "区组 327 取 [cpu_replay](../cpu_replay/report.md)、[stress](../stress/report.md)，"
        "012 取 [replication](../replication/report.md) 内完整区组，另用 [copy_cpu](../copy_cpu/details.csv) 的 Full 与 peak。"
        "按输入摘要、Full 输出 token、答案及字节对齐，使用原题重新评分，按记录槽数复算存储。"
        "未加载模型或重建掩码。replication 全队列未完成，不纳入其他区组和扩展队列。",
    ]


def longer():
    folder = RESULTS / "length_smoke"
    manifest = (folder / "inputs.json").read_bytes()
    spec = json.loads(manifest)
    arms = ("full", "16.code.peak", "32.code.peak", "64.code.peak")
    lines = [
        "", "## 2WikiMQA 长上下文样本", "",
        "只列[原清单](../length_smoke/inputs.json)中已保存的结果。单元格为精确匹配得分与历史 MiB。"
        "16×、32×、64× 均为 peak。这里沿用保存的 EM，未重新加载外部数据集。", "",
        "|模型|样本|目标长度|实际历史位置|Full|16×|32×|64×|", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    count = 0
    timing = []
    for model, (short, heads) in MODELS.items():
        for case in spec["cases"]:
            idx = case["index"]
            path = folder / f"{model}_{idx}.json"
            if not path.is_file():
                continue
            doc = json.loads(path.read_text())
            answers = keyed(doc["answers"])
            n = doc["n"]
            if (doc["manifest"] != sha256(manifest).hexdigest() or doc["model"] != model
                    or doc["index"] != idx or case["sizes"][model] != n
                    or set(answers) != set(spec["arms"]) or answers["full"]["payload"] != n * heads * 512):
                raise ValueError(path)
            for arm in arms[1:]:
                row = answers[arm]
                if not 0 < row["payload"] <= row["limit"] <= n * heads * 512 // int(arm[:2]):
                    raise ValueError((path, arm))
            cells = "|".join(f"{answers[a]['em']:.0f} / {answers[a]['payload']/MIB:.2f}" for a in arms)
            lines.append(f"|{short}|[{idx}](../length_smoke/{path.name})|{case['target']}|{n}|{cells}|")
            pre, replay = (doc["seconds"][k] for k in ("prefill", "replay"))
            timing.append(f"|{short}|{idx}|{pre:.1f}|{replay:.1f}|{100*replay/pre:.1f}%|")
            count += 1
    return lines + ["", f"已有 {count}/{len(MODELS)*len(spec['cases'])} 份模型与题目组合。"
                    "Full 答错的样本不能用于证明压缩保住了正确答案。少量样本不足以判断跨长度泛化。",
                    "", "旧 CPU 的分段计时，仅列可分开的两项。预填含数据整理，重放产生共享的多种诊断指标。"
                    "不将所有候选方案的编码、生成时间计入单一方法，也不同新负载直接比速度。", "",
                    "|模型|题号|历史预填 s|重放 s|重放 / 预填|", "|---|---:|---:|---:|---:|", *timing,
                    "", "在项目目录运行 `python3 -B src/usage_quality.py` 复算。"]


if __name__ == "__main__":
    body = ruler() + longer()
    out = RESULTS / "usage/quality.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(body) + "\n", encoding="utf-8")
    print(out)
