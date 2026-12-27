"""Offline audit of saved RULER masks. Only tokenizers are loaded, never weights."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from transformers import AutoTokenizer

import grade
from packed import ROOT, local_model, template


RECORD = re.compile(r"One of the special magic (?:numbers|uuids) for (.+?) is: ([0-9a-f-]+)\.")
FIELDS = ("model", "split", "task", "method", "keep")
MEASURES = ("key_cov", "value_cov", "record_cov", "key_complete",
            "value_complete", "record_complete", "joint_complete")


@lru_cache(maxsize=2)
def tokenizer(model):
    tok = AutoTokenizer.from_pretrained(local_model(model), local_files_only=True, use_fast=True)
    return tok, len(template(tok)[0])


def locate(row, model):
    """Use the exact prefill tokenizer and verify every answer against its queried key."""
    tok, prefix = tokenizer(model)
    text = row["context"]
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = np.asarray(encoded["offset_mapping"])
    matches = list(RECORD.finditer(text))
    targets = [m for m in matches if m[2] in row["answers"] and m[1] in row["question"]]
    if Counter(m[2] for m in targets) != Counter(row["answers"]):
        raise ValueError(f"Unresolved or ambiguous target for {row['id']}")
    found = []
    for m in targets:
        spans = {}
        for index, name in enumerate(("record", "key", "value")):
            a, b = m.span(index)
            ix = np.flatnonzero((offsets[:, 1] > a) & (offsets[:, 0] < b))
            lo, hi = int(ix[0]), int(ix[-1]) + 1
            decoded = tok.decode(encoded["input_ids"][lo:hi], clean_up_tokenization_spaces=False)
            if m[index] not in decoded or len(ix) != hi - lo:
                raise ValueError(f"Cannot round-trip {row['id']} {name}")
            spans[name] = (prefix + lo, prefix + hi)
        found.append((m[1], m[2], spans))
    return len(offsets) + prefix, prefix, len(matches), found


def metrics(packed, n, spans):
    """Only unpack bytes covering a single record. Stop at n before any restore rows."""
    start, stop = spans["record"]
    if not 0 <= start < stop <= n <= 8 * packed.shape[-1]:
        raise ValueError("Invalid prefill or target length")
    offset = 8 * (start // 8)
    block = np.unpackbits(packed[..., start // 8:(stop + 7) // 8], axis=-1, bitorder="little")
    block = block[..., :n - offset]
    stats, extra = {}, {}
    for field in ("key", "value", "record"):
        lo, hi = spans[field]
        if not start <= lo < hi <= stop:
            raise ValueError(f"Invalid {field} span")
        mask = block[..., lo - offset:hi - offset]
        stats[field + "_cov"] = mask.mean(axis=-1)
        stats[field + "_complete"] = mask.all(axis=-1)
        extra[field + "_union_complete"] = int(mask.any(axis=(0, 1)).all())
    stats["joint_complete"] = stats["key_complete"] & stats["value_complete"]
    extra["joint_heads"] = int(stats["joint_complete"].sum())
    return np.stack([stats[k] for k in MEASURES]), extra


def selected(args):
    """Index completed JSONL entries and keep one matching Full result per document."""
    groups = defaultdict(dict)
    for file in sorted((args.results / "raw").glob("*.jsonl")):
        with file.open() as fp:
            for line in fp:
                r = json.loads(line)
                if r.get("suite") != "ruler" or not r["task"].startswith("niah_") or r["arm"] != "base":
                    continue
                if any(wanted and r[field] not in wanted for field, wanted in
                       (("task", args.tasks), ("model", args.models), ("split", args.splits))):
                    continue
                if r["method"] != "full" and (
                        args.methods and r["method"] not in args.methods or
                        args.budgets and r["keep"] not in args.budgets):
                    continue
                doc = groups[r["model"], r["id"]]
                cell = (r["method"], r["keep"])
                if cell in doc and doc[cell] != r:
                    raise ValueError(f"Conflicting results {file} {cell}")
                doc[cell] = r
    return groups


def read_masks(path, rows, n):
    """Limit peak memory to one packed file at a time."""
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["n"]) != n:
            raise ValueError(f"Prefix length mismatch in {path}")
        masks = archive["masks"]
        tags, continued = archive["fields"], archive["continued"]
        for r in rows:
            i = r["mask_index"]
            expected = f"{r['id']}:{r['method']}:{r['keep']}:{r['arm']}"
            if tags[i] != expected or int(continued[i]) != n + r["restore_n"]:
                raise ValueError(f"Branch mismatch for {expected} in {path}")
            yield r, masks[i]


def ratio(total, count):
    return round(total / count, 7) if count else ""


class Summary:
    def __init__(self, shape):
        self.heads = np.zeros((3,) + shape)
        self.counts = np.zeros(3, dtype=int)
        self.items = set()
        self.hits = self.no_pair = self.partial = 0
        self.failure_with_joint = self.failure_with_value = 0

    def add(self, row, stats):
        self.items.add(row["id"])
        self.hits += row["hit"]
        self.counts[0] += 1
        self.heads[0] += stats
        if row["full_hit"] == 1:
            i = 1 if row["hit"] else 2
            self.counts[i] += 1
            self.heads[i] += stats
            self.no_pair += int(not row["joint_heads"])
            self.partial += int(not row["value_union_complete"])
            if not row["hit"]:
                self.failure_with_joint += int(row["joint_heads"] > 0)
                self.failure_with_value += row["value_union_complete"]

    def head_rows(self, group):
        for layer, head in np.ndindex(self.heads.shape[-2:]):
            row = dict(zip(FIELDS, group), layer=layer, kv_head=head)
            for k, suffix in enumerate(("", "_hit", "_miss")):
                n = int(self.counts[k])
                row["n" + suffix] = n
                for i, measure in enumerate(MEASURES):
                    row[measure + suffix] = ratio(self.heads[k, i, layer, head], n)
            yield row


def audit(args, writer):
    data = {}
    with (ROOT / "data/ruler.jsonl").open() as fp:
        for line in fp:
            r = json.loads(line)
            if r["task"].startswith("niah_"):
                data[r["id"]] = r
    groups, summaries, output = selected(args), {}, None
    for (model, rid), branches in sorted(groups.items()):
        row = data[rid]
        n, prefix, records, targets = locate(row, model)
        full = branches.get(("full", 1.0))
        files = defaultdict(list)
        for r in branches.values():
            if r["n_ctx"] != n or any(r[k] != row[k] for k in ("task", "split", "answers")):
                raise ValueError(f"Source mismatch {model} {rid}")
            files[ROOT / r["mask_file"]].append(r)
        for path, subset in files.items():
            for r, mask in read_masks(path, subset, n):
                group = tuple(r[k] for k in FIELDS)
                if group not in summaries:
                    summaries[group] = Summary((len(MEASURES),) + mask.shape[:2])
                hits = []
                for key, value, spans in targets:
                    stats, extra = metrics(mask, n, spans)
                    if r["method"] == "full" and not np.all(stats == 1):
                        raise ValueError(f"Incomplete full mask for {rid}")
                    ref = dict(task=row["task"], answers=[value])
                    hit = int(grade.score(ref, r["pred"]))
                    hits.append(hit)
                    item = dict(zip(FIELDS, group), id=rid, key=key, value=value, records=records,
                                n_ctx=n, prefix=prefix, actual_keep=r["actual_keep"], restore_n=r["restore_n"],
                                score=r["score"], hit=hit,
                                full_hit=int(grade.score(ref, full["pred"])) if full else "",
                                mask_file=r["mask_file"], mask_index=r["mask_index"])
                    for name, (lo, hi) in spans.items():
                        item[name + "_start"], item[name + "_end"] = lo, hi
                    item.update(dict(zip(MEASURES, stats.mean(axis=(1, 2)).round(7))), **extra)
                    summaries[group].add(item, stats)
                    if output is None:
                        output = csv.DictWriter(writer, fieldnames=list(item))
                        output.writeheader()
                    output.writerow(item)
                if not np.isclose(np.mean(hits), r["score"]):
                    raise ValueError(f"Score mismatch for {rid}")
    if not summaries:
        raise ValueError("No completed matching NIAH results")
    return summaries


def markdown(summaries):
    lines = [
        "# RULER 目标记录保留情况", "",
        "这是已完成推理的离线快照。每行只统计该方法已有的结果，各方法的样本量可能不同。",
        "各任务每个划分计划 50 篇。多问题和多值任务每篇有四个目标，其余任务每篇一个。"
        "同文档多个目标共享推理结果，不能当成独立样本。", "",
        "[逐目标明细](needle_coverage.csv) · [逐层逐 KV 头汇总](needle_heads.csv)", "",
        "## 表格读法", "",
        "命中率按目标字符串是否出现在生成续文中计算。后三组覆盖率只统计完整缓存原本命中的目标，"
        "分成压缩后仍命中与转为未命中两组。覆盖率为该跨度内保留的 token 在所有层与 KV 头上的平均比例，单位为百分比。"
        "无同头完整键值表示没有任何一个层内的单个 KV 头保留完整实体与完整数值。"
        "值有缺位表示合并全部层与头后仍有至少一个数值 token 未保留。这两个计数也仅限完整缓存命中的目标。"
        "最后两列以丢失目标为分母，分别统计仍有完整同头键值的目标数、合并所有层和头后数值无缺位的目标数。", "",
        "保留与否由原始位置掩码判定。头之间可分担读取，其他位置也可能携带信息。"
        "覆盖率与答题结果的关联只能用于提出后续干预假设。", "",
    ]
    def pct(total, count):
        return f"{100 * total / count:.1f}" if count else "—"
    previous = None
    for group, s in sorted(summaries.items()):
        model, split, task, method, keep = group
        if previous != group[:3]:
            lines.extend(["", f"## {model} · {split} · {task}", "",
                          "| 方法 | 保留预算 | 篇数 | 目标数 | 命中率 | 保持 / 丢失 | 实体覆盖 保持 / 丢失 | 数值覆盖 保持 / 丢失 | 整条覆盖 保持 / 丢失 | 无同头完整键值 | 值有缺位 | 丢失但同头键值完整 | 丢失但跨头值完整 |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            previous = group[:3]
        total, hit, miss = s.counts
        cov = [" / ".join(pct(s.heads[j, i].mean(), s.counts[j]) for j in (1, 2)) for i in range(3)]
        cells = [method, f"{keep:.0%}", len(s.items), total, pct(s.hits, total), f"{hit} / {miss}", *cov,
                 s.no_pair if hit + miss else "—", s.partial if hit + miss else "—",
                 f"{s.failure_with_joint}/{miss}" if miss else "—",
                 f"{s.failure_with_value}/{miss}" if miss else "—"]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "## 文件约定", "",
                  "明细中的 token 坐标包括实际对话前缀，区间左闭右开。记录从英文记录句首到句号，"
                  "若一个 token 与目标有部分字符重叠就计入。只解包原正文范围，不纳入恢复 token 与填充位。",
                  "各列 *_cov 表示位置覆盖率，*_complete 表示完整保留对应跨度的层与头组合占比。"
                  "joint_complete 只要求同头完整保留键值，连接词可以缺失。"
                  "逐头汇总以 0 开始编号，不加后缀表示全部目标，_hit 和 _miss 均以完整缓存命中为前提。"
                  "缺失完整缓存对照的目标仅参与全部目标的统计。空白和横线代表无可用样本。",
                  "", "在项目根目录执行 `python src/needle_audit.py` 更新快照。"
                  "可选 `--tasks niah_multikey_2 --methods kvzip kvgrad restore --budgets 0.05`，"
                  "完整缓存对照自动保留。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path)
    for flag in ("tasks", "methods", "models", "splits"):
        parser.add_argument("--" + flag, nargs="+")
    parser.add_argument("--budgets", nargs="+", type=float)
    args = parser.parse_args()
    out = args.out or args.results
    withheld=(out.resolve()==ROOT/"results" and not (out/"confirmation"/"VISIBLE").is_file())
    if withheld:
        args.splits=["dev"]
    out.mkdir(parents=True, exist_ok=True)
    dest = [out / name for name in ("needle_coverage.csv", "needle_heads.csv", "needle.md")]
    tmp = [path.with_suffix(path.suffix + f".{os.getpid()}.tmp") for path in dest]
    try:
        with tmp[0].open("w", encoding="utf-8", newline="") as fp:
            summaries = audit(args, fp)
        with tmp[1].open("w", encoding="utf-8", newline="") as fp:
            writer = None
            for group, summary in sorted(summaries.items()):
                for row in summary.head_rows(group):
                    if writer is None:
                        writer = csv.DictWriter(fp, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
        page=markdown(summaries)
        if withheld:
            page=page.replace("\n\n","\n\n本页只展示开发集，确认集暂不展示。\n\n",1)
        tmp[2].write_text(page, encoding="utf-8")
        for path, target in zip(tmp, dest):
            path.replace(target)
        print(f"{len(summaries)} cells, {sum(s.counts[0] for s in summaries.values())} target rows in {out}")
    finally:
        for path in tmp:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
