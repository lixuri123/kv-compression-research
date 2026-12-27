"""Independent CPU verification of all inputs to the small BF16 reranking study."""
import csv
import io
import json
from collections import defaultdict
from statistics import mean

import numpy as np

import grade
from devpanel import HOSTS, METHODS, PANEL, ROOT, MODEL, dest, original, sample
from audit_masks import ARCH, require


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def put(path, value):
    import os
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(value)
    tmp.replace(path)


def csv_text(rows):
    s = io.StringIO()
    if rows:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return s.getvalue()


def validate(row, host, batch, ref, masks, old):
    l, h = ARCH[ref["model"]]
    n, extra = ref["n_ctx"], ref["restore_n"]
    slots = round(n*.05)*l*h
    require([r["method"] for r in batch] == list(METHODS), "incomplete variant set")
    require(ref["id"] == row["id"] and ref["split"] == "dev" and ref["method"] == host
            and ref["keep"] == .05 and ref["kv_bytes"] == slots*512, "wrong original")
    require(extra == 8 and masks.shape == (len(METHODS), l, h, (n+extra+7)//8), "shape")
    require(np.array_equal(old, masks[0]), "reference masks changed")
    same = batch[0]["pred"] == ref["pred"]
    for i, r in enumerate(batch):
        require(r["model"] == ref["model"] and r["host"] == host and r["id"] == row["id"]
                and r["task"] == row["task"] and r["split"] == "dev" and r["mask_index"] == i
                and r["n_ctx"] == n and r["restore_n"] == extra and r["keep"] == .05, "metadata")
        require(grade.score(row, r["pred"]) == r["score"] and r["reference_same_text"] == same
                and r["reference_original_score"] == ref["score"], "score drift")
        bits = np.unpackbits(masks[i], axis=-1, bitorder="little")
        require(bits[..., :4].all() and bits[..., n:n+extra].all() and not bits[..., n+extra:].any(),
                "invalid sink / restoration / tail")
        require(slots == r["slots"] == np.count_nonzero(bits) and r["kv_bytes"] == slots*512, "budget")
        changed = np.unpackbits(masks[i] & ~old, bitorder="little").sum()
        require(r["changed_slots"] == changed, "swap count")
    return same, batch[0]["score"] == ref["score"]


def inspect(row, kind):
    p = dest(MODEL, kind, row)
    batch = read(p)
    ref, = [r for r in read(original(kind, row)) if r["method"] == HOSTS[kind] and r["keep"] == .05]
    path = PANEL / "masks" / (p.stem+".npz")
    require(all(ROOT / r["mask_file"] == path for r in batch), "wrong mask path")
    with np.load(path, allow_pickle=False) as data, np.load(ROOT/ref["mask_file"], allow_pickle=False) as origin:
        require(list(data["fields"]) == list(METHODS) and int(data["n"]) == ref["n_ctx"]
                and int(data["restored"]) == 8, "archive")
        text, score = validate(row, HOSTS[kind], batch, ref, data["masks"], origin["masks"][ref["mask_index"]])
    return batch, text, score


def report():
    issues, summary, changes, pending = [], [], [], []
    lines = ["# 第二轮 · BF16 等额重排", "",
             "Qwen3-8B 开发集每任务首 5 题。每个宿主单独计算，相对同一生成批的原方案比较。"
             "正负数表示得分增加或减少的题数。覆盖不全时仅列已测题的均值，不能作整体排名。", ""]
    count = 0
    for kind, host in HOSTS.items():
        records = defaultdict(list)
        texts = scores = ndoc = replayed = 0
        for row in sample().values():
            path = dest(MODEL,kind,row)
            if not original(kind,row).exists():
                continue
            if not path.exists():
                pending.append([kind, row["id"]])
                continue
            try:
                batch, t, s = inspect(row,kind)
            except Exception as e:
                issues.append([path.name,repr(e)])
                continue
            ndoc += 1
            texts += int(t)
            scores += int(s)
            replayed += int(batch[0]["replayed"])
            for r in batch:
                records[r["method"]].append(r)
        count += ndoc
        lines += [f"## {host} · {ndoc}/65", "",
                  f"原始掩码逐位一致 {ndoc}，原文本一致 {texts}，原分数一致 {scores}，事后补跑 {replayed}。", ""]
        if not ndoc:
            continue
        lines += ["|选择|题数|均分 %|配对差 pp|增 / 减|换入比例 %|",
                  "|---|---:|---:|---:|---:|---:|"]
        for method, runs in records.items():
            deltas = [r["score"] - ref["score"] for r, ref in zip(runs,records["reference"],strict=True)]
            avg = mean(r["score"] for r in runs)*100
            d = mean(deltas)*100
            pos, neg = sum(x>0 for x in deltas), sum(x<0 for x in deltas)
            swapped = mean(r["changed_slots"]/r["slots"] for r in runs)*100
            summary.append(dict(host=host,method=method,n=ndoc,mean_pct=avg,gain_pp=d,positive=pos,
                                negative=neg,swapped_pct=swapped))
            lines.append(f"|{method}|{ndoc}|{avg:.2f}|{d:+.2f}|{pos} / {neg}|{swapped:.2f}|")
            for r, diff in zip(runs,deltas,strict=True):
                if diff:
                    changes.append(dict(host=host,method=method,id=r["id"],task=r["task"],diff=diff,
                                        score=r["score"],changed_slots=r["changed_slots"]))
        lines += [""]
    lines += [f"共 {len(issues)} 个核验问题，已完成基线中有 {len(pending)} 个分支等待补跑。",
              "若不同批次出现分数差异，报告使用同批 reference，原对照差异单列。", ""]
    status = dict(doc_host_pairs=count, records=count*len(METHODS), pending=pending, issues=issues,
                  expected=130*len(METHODS), complete=count==130 and not issues)
    put(PANEL/"status.json", json.dumps(status, indent=2)+"\n")
    put(PANEL/"summary.csv",csv_text(summary))
    put(PANEL/"changes.csv",csv_text(changes))
    put(PANEL/"report.md","\n".join(lines))
    print("round 2",count,"of 130, pending",len(pending),"issues",issues[:2],flush=True)
    if issues:
        raise ValueError("Invalid development panel")


if __name__ == "__main__":
    report()

