"""Read only completed, reconstructed Replay Gain pilot results. No model input."""
import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "results" / "copy_cpu"


def contrast(panel, ids, multiplier):
    """Compare each pair on identical questions and exact compressed sizes."""
    key = f"{multiplier}.peak."
    base = [panel[i, key + "base"] for i in ids]
    gain = [panel[i, key + "gain"] for i in ids]
    for old, new in zip(base, gain, strict=True):
        for field in ("payload", "slots", "limit", "id", "model"):
            if old[field] != new[field]:
                raise ValueError(f"Unmatched {field}: {old['id']}")
    def avg(rows, field="score"):
        return 100 * mean(float(r[field]) for r in rows)
    full = [float(panel[i, "full"]["score"]) == 1 for i in ids]
    def kept(rows):
        return sum(ok and float(r["score"]) == 1 for ok, r in zip(full, rows, strict=True))
    changes = [(i, float(a["score"]), float(b["score"])) for i, a, b in zip(ids, base, gain, strict=True)]
    return dict(n=len(ids), base=avg(base), gain=avg(gain), delta=avg(gain)-avg(base),
                careful=avg(gain, "strict")-avg(base, "strict"), replaced=avg(gain, "swap_fraction"),
                full=sum(full), kept_before=kept(base), kept_after=kept(gain),
                up=sum(x < y for _, x, y in changes), down=sum(x > y for _, x, y in changes),
                changed=[(i, x, y) for i, x, y in changes if x != y])


def render(root=OUT):
    protocol = json.loads((root / "protocol.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    confidence = json.loads((root / "intervals.json").read_text())
    if not (audit["complete"] and audit["rebuilt"] and not audit["issues"]
            and audit["records"] == protocol["expected"] == 1196):
        raise ValueError("The 1,196-row reconstruction audit must finish first")
    with (root / "details.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = protocol["ids"]
    expected = {(m, i, a) for m in protocol["models"] for i in ids for a in protocol["arms"]}
    if len(rows) != len(expected) or {(r["model"], r["id"], r["arm"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate rows")
    text = ["# 重读增益与原始选位的同题比较", "",
            "RULER 4K 开发集共 26 题，每个模型使用同一批题。各倍率内新旧方法的压缩字节、"
            "保留位置数、量化与 Key 校正方式一致。128 倍是主比较，64 倍检查退步。"
            "倍率按历史 KV 计算。所有 1,196 条生成都已通过重建核验。", "",
            "严格分差补充检查了数值前 k 个候选和完整词边界。换位率只统计可替换的普通位置。"
            "Full 保持以全缓存得满分的题为分母，箭头前后是两种选位下仍得满分的题数。"
            "分差单位为百分点，升降按题计数。", ""]
    for name in protocol["models"]:
        panel = {(r["id"], r["arm"]): r for r in rows if r["model"] == name}
        text += [f"## {name}", "", "|历史倍率|原始|重读增益|分差|严格分差|升 / 平 / 降|换位率|Full 保持|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        notes, changes = [], []
        for f in (128, 64):
            s = contrast(panel, ids, f)
            ci = confidence[name][f"{f}.peak.gain"]
            ref = ci["pairwise"][f"{f}.peak.base"]
            if abs(ref["gain_pp"]-s["delta"]) > 1.e-7 or (ref["positive"], ref["negative"]) != (s["up"], s["down"]):
                raise ValueError("Paired report disagrees with row-level data")
            flat = s["n"]-s["up"]-s["down"]
            text.append((f"|{f}×|{s['base']:.2f}|{s['gain']:.2f}|{s['delta']:+.2f}|{s['careful']:+.2f}|"
                         f"{s['up']} / {flat} / {s['down']}|{s['replaced']:.2f}%|"
                         f"{s['kept_before']} → {s['kept_after']} / {s['full']}|"))
            def interval(pair):
                return "[%+.2f, %+.2f]" % tuple(pair["strata_ci"])
            by_group = [contrast(panel, [i for i in ids if i.endswith("-" + block)], f)["delta"]
                        for block in ("327", "012")]
            rival = ci["against_best"]
            notes.append(f"- {f}× 相对原始选位的任务内 95% 区间为 {interval(ref)}。"
                         f"327、012 两组各为 {by_group[0]:+.2f}、{by_group[1]:+.2f}。"
                         f"相对同预算最高分对照 `{ci['best']}` 为 {rival['gain_pp']:+.2f}，"
                         f"区间 {interval(rival)}。")
            changes.extend(f"|{f}×|{idx}|{100*x:.2f}|{100*y:.2f}|" for idx, x, y in s["changed"])
        text += ["", *notes, ""]
        if changes:
            text += ["|倍率|发生分数变化的题|原始|重读增益|", "|---|---|---:|---:|", *changes, ""]
    text += ["只使用两个开发区组。5,000 次配对重抽样每次重选最强对照，区间只用于初筛。"
             "这里不能推断独立测试、GPU 显存或端到端加速。", "",
             "[完整对照](report.md) · [逐题评分](details.csv) · [重抽样区间](intervals.json) · [核验](audit.json)"]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    summary = render()
    (OUT / "summary.md").write_text(summary)
    print(summary)
