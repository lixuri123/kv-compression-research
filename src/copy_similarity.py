"""Post-hoc read-only diagnostic for the frozen pre-query scoring experiment."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "copy_cpu"


def probability_summary(nll):
    # Exclude the template prefix. The two signals differ by at most 1-q.
    p, q = np.exp(-nll.astype(np.float64))
    diff = (1-p) - np.maximum(0., q-p)
    if not np.allclose(diff, np.minimum(1-q, 1-p)):
        raise ValueError("probability alignment")
    return dict(q=q.mean(), near_one=(q >= .99).mean(), difference=diff.mean())


def rows_overlap(base, gain, surprise):
    if not (base.shape == gain.shape == surprise.shape and
            base.sum() == gain.sum() == surprise.sum() > 0):
        raise ValueError("different budgets")
    changes = gain & ~base
    return dict(overlap=(gain & surprise).sum()/gain.sum(),
                new_overlap=(changes & surprise).sum()/changes.sum() if changes.any() else None)


def collect(root=OUT):
    protocol = json.loads((root / "protocol.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    if audit["issues"]:
        raise ValueError("unresolved audit issues")
    with (root / "details.csv").open(newline="") as f:
        details = list(csv.DictReader(f))
    if len(details) != audit["records"]:
        raise ValueError("incomplete audit update")
    index = {(r["model"], r["id"], r["arm"]): r for r in details}
    if len(index) != len(details):
        raise ValueError("duplicate score")
    for model in protocol["models"]:
        for block in protocol["blocks"].values():
            ids = [i for i in protocol["ids"] if i.endswith("-" + block)]
            if not all((model, i, "full") in index for i in ids):
                continue
            if len(ids) != 13:
                raise ValueError("not a complete block")
            for i in ids:
                path = ROOT / ".cache" / "copy_scores" / model / (i+".safetensors")
                with safe_open(str(path), framework="numpy") as f:
                    meta = f.metadata()
                    if (meta["model"], meta["id"], meta["version"], meta["split"]) != (model, i, protocol["source"], "dev"):
                        raise ValueError("incorrect input")
                    stats = probability_summary(f.get_tensor("nll")[:, int(meta["prefix"]):])
                with np.load(root / "masks" / (model+"_"+i+".npz"), allow_pickle=False) as m:
                    arms, masks, n = m["arms"].tolist(), m["masks"], int(m["n"])
                    if n != int(meta["n"]) or json.loads(str(m["meta"])) != meta:
                        raise ValueError("incorrect masks")
                for budget in (128, 64):
                    names = [f"{budget}.peak.{a}" for a in ("base", "gain", "surprise")]
                    selected = [np.unpackbits(masks[arms.index(k)], axis=-1, bitorder="little")[...,4:n].astype(bool)
                                for k in names]
                    a, b, c = [index[model, i, k] for k in names]
                    yield dict(model=model, block=block, id=i, budget=budget,
                               task_group="NIAH" if i.startswith("niah_") else "other",
                               **stats, **rows_overlap(*selected), base=float(a["score"]),
                               gain=float(b["score"]), surprise=float(c["score"]))


def report():
    data = list(collect())
    if not data:
        raise RuntimeError("no complete development block")
    text = ["# 重读概率是否提供额外信息", "",
            "这项事后分析在看到 Llama 首组结果后提出。只读取已核验的完整开发区组。"
            "不参与选位、调参或主评分。", "",
            "对每个正文 token，初读和重读的概率分别为 p 和 q。只看初读的分数为 1−p，"
            "增益为 max(0,q−p)。两者之差等于 min(1−p,1−q)，至多为 1−q。"
            "若重读的 q 接近 1，两种分数将十分接近。", "",
            "普通行指排除 4 个起始位置和 8 个恢复位置后的层、KV 头、位置组合。"
            "重合率为增益与初读两法共同选中的普通行数除以选中行数。新增重合率只看增益法相对原始选位新加的行，有新增才计入。"
            "先在各文档内平均，再对文档等权平均。", "",
            "|模型|倍率|题数|平均 q|q ≥ 0.99|平均分数差|普通行重合率|新增重合率|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    tasks = ["|模型|倍率|题型|题数|原始选位|重读增益|仅看初读|",
             "|---|---:|---|---:|---:|---:|---:|"]
    for model in dict.fromkeys(r["model"] for r in data):
        for budget in (128, 64):
            selected = [r for r in data if (r["model"], r["budget"]) == (model, budget)]
            def avg(field, rows=selected):
                return float(mean(r[field] for r in rows if r[field] is not None))
            text.append(f"|{model}|{budget}×|{len(selected)}|{avg('q'):.4f}|{avg('near_one'):.2%}|"
                        f"{avg('difference'):.4f}|{avg('overlap'):.2%}|{avg('new_overlap'):.2%}|")
            for group in ("NIAH", "other"):
                sub = [r for r in selected if r["task_group"]==group]
                tasks.append(f"|{model}|{budget}×|{group}|{len(sub)}|{100*avg('base',sub):.2f}|"
                             f"{100*avg('gain',sub):.2f}|{100*avg('surprise',sub):.2f}|")
    text += ["", "NIAH 代表 8 个检索任务，other 包含 2 个问答任务、2 个词频任务和变量追踪。"
             "覆盖率只在 NIAH 上测量，不能用于解释其他题型的分数。", "", *tasks, "",
             "[逐题诊断](similarity.csv) · [完整对照](report.md)"]
    with (OUT / "similarity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    (OUT / "similarity.md").write_text("\n".join(text)+"\n")
    print("\n".join(s for s in text if s.startswith("|") and not s.startswith("|---")))


if __name__ == "__main__":
    report()
