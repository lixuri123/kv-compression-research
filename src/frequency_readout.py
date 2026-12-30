"""Separate, exploratory V-only word readout. Never pass test labels to classify()."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean
import time

import torch
import torch.nn.functional as fn
from transformers import AutoTokenizer

from cpu_prefix import enough
from frequency_bank import MODELS, OUT, STOP, atomic, cases, dump, read, sha
from frequency_calibration import VOUT, get
from frequency_report import csv_text, score, require, pct
import frequency_trial as trial
from packed import local_model


def ordinary(state):
    """Unpack variable-length layer/head rows excluding four sinks and eight restore rows."""
    offset = 0
    for count in state.counts.flatten().tolist():
        require(count >= 12, "missing protected rows")
        yield state.rows[offset+4:offset+count-8,1]
        offset += count
    require(offset == len(state.rows), "not all rows used")


def classify(state, library):
    """Receives only decoded cache, global reference dictionary. No mask or test token IDs."""
    classes, means = library["classes"], library["mean"]
    centers = library["prototypes"]
    require(centers.shape[0] == state.counts.numel(), "calibration layout")
    predictions = []
    for i, v in enumerate(ordinary(state)):
        if not len(v):
            continue
        ref = fn.normalize(centers[i].float()-means[i],dim=-1)
        features = fn.normalize(v.float()-means[i],dim=-1)
        predictions.append(classes[(features@ref.T).argmax(1)])
    return torch.cat(predictions)


def count_words(ids, word_ids):
    return torch.bincount(ids,minlength=int(word_ids.max())+1)[word_ids]


def list_hits(votes, targets):
    """Uniform tie-breaking at the tenth vote total, without using order in the document."""
    cutoff = sorted(votes.values(), reverse=True)[9]
    above = {w for w,n in votes.items() if n > cutoff}
    ties = {w for w,n in votes.items() if n == cutoff}
    return len(above & targets) + (10-len(above))*len(ties & targets)/len(ties)


def evaluate(votes, row):
    wide, close = [], []
    for p in row["pairs"]:
        a, b = p["a"], p["b"]
        r = score((p["na"]-p["nb"])*(votes[a]-votes[b]))
        (wide if p["hi"] >= 24 else close).append(r)
    return dict(wide=mean(wide),close=mean(close),hits=list_hits(votes,set(row["top"])))


def labels(seq, mask):
    keep = mask.clone()
    keep[..., :4] = False
    return torch.tensor(seq)[keep.nonzero()[:,2]]


def evaluate_tokens(pred, truth, word_ids):
    require(pred.shape == truth.shape, "token alignment")
    lookup = torch.zeros(max(int(truth.max()),int(pred.max()),int(word_ids.max()))+1,dtype=torch.bool)
    lookup[word_ids] = True
    real = lookup[truth]
    found = lookup[pred]
    good = int((real & (pred == truth)).sum())
    return dict(word_precision=good/max(1,int(found.sum())),word_recall=good/int(real.sum()),
                matches=good, predicted=int(found.sum()),true_rows=int(real.sum()))


def dictionary(counts, vocab):
    return dict(zip(vocab, counts.tolist(), strict=True))


def shuffled(votes):
    words = sorted(votes)
    rng = random.Random(8176)
    rng.shuffle(words)
    return {new:votes[old] for old,new in zip(sorted(votes),words,strict=True)}


@torch.inference_mode()
def process(model, row, tok, library, vocab, version):
    enough()
    doc = row["id"]
    file = VOUT/"raw"/f"{model}_{doc}.json"
    if not file.exists():
        x, meta, seq, _ = read(model,doc,row["context"],tok)
        states,sizes,masks = trial.prepare(x)
        states = dict(zip(trial.ARMS, states, strict=True))
        del x
        metric_rows, records = [], {}
        word_ids = library["word_ids"]
        require([tok.decode([t]) for t in word_ids.tolist()] == [" "+w for w in vocab], "dictionary order")
        for b, mask in masks.items():
            # Classification and word totals are computed before seeing any held-out row labels.
            predictions, timings, totals = {}, {}, {}
            for condition in ("peak","exact"):
                start = time.monotonic()
                pred = classify(states[b+"."+condition], library)
                predictions[condition] = pred
                totals[condition] = dictionary(count_words(pred,word_ids),vocab)
                timings[condition] = time.monotonic()-start
            totals["shuffled"] = shuffled(totals["peak"])
            gold = labels(seq,mask)
            totals["oracle"] = dictionary(count_words(gold,word_ids),vocab)
            require(set(row["top"]).issubset(vocab), "unknown target")
            records[b] = totals
            for kind, votes in totals.items():
                metrics = dict(word_precision=None,word_recall=None,matches=None,predicted=None,true_rows=None)
                if kind in predictions:
                    metrics = evaluate_tokens(predictions[kind],gold,word_ids)
                metric_rows.append(dict(model=model,id=doc,layout=row["layout"],budget=b,
                    condition=kind,**evaluate(votes,row),**metrics,seconds=timings.get(kind)))
        obj = dict(version=version,model=model,id=doc,sizes=sizes,metrics=metric_rows,votes=records)
        atomic(file,dump(obj))
        print("readout",model,doc,flush=True)
    obj = json.loads(file.read_text())
    require(obj["version"] == version and obj["model"] == model and obj["id"] == doc,
            "record from another readout")
    reference = trial.RAW/f"{model}_{doc}.json"
    if reference.exists():
        record = json.loads(reference.read_text())
        require(record["sizes"] == obj["sizes"] and record["version"] == sha((OUT/"protocol.json").read_bytes()),
                "different state bytes")
        for b in ("64","128"):
            truth = dict.fromkeys(vocab,0)
            for w,n in zip(row["words"],record["copies"][b], strict=True):
                truth[w] += n
            require(truth == obj["votes"][b]["oracle"], "oracle row votes changed")
    return obj["metrics"]


def render(rows):
    out = ["# 校准词典对压缩 V 向量的读取", "",
           "[规则](../../../docs/frequency.md) · [独立校准词表](calibration.json) · [逐文档结果](metrics.csv) · "
           "[生成对照](../report.md)", "",
           "事后诊断。分类只读取各层头的 V 向量，没有测试词表、原位置、问题和答案。"
           "按独立校准文档中的 token 均值做中心化余弦最近邻分类，再按识别出的词在各层头的总票数排序。"
           "词典已知备选词全集和编号格式。识别精度为识别正确的词行数除以预测为词的行数，"
           "召回为识别正确的词行数除以实际保留词行数。数字和标点也参与分类。", "",
           "exact 为同位置 BF16，oracle 使用测试原位置的真实词标签，shuffled 为固定打乱 peak 的词名映射。"
           "oracle 仅作为参照。排名相同则均匀打破平局，结果按文档取平均。", ""]
    for name in MODELS:
        entry = json.loads((VOUT/(name+".json")).read_text())
        out += [f"## {name}", "",
                f"独立词典有 {entry['eligible_words']} 个备选词，含数字和格式在内共 {entry['classes']} 类。"
                f"保存文件占 {entry['bytes']:,} 字节，校准前向与建表耗时 {entry['seconds']:.1f} 秒。"
                "仅此文件就增加了额外存储，尚未计入计算工作区。", "",
                "|预算|读出条件|词行精度|词行召回|宽差|小差|十词命中|去掉首布局后十词命中|单篇读出秒数|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for budget in ("64","128"):
            for method in ("peak","exact","oracle","shuffled"):
                a = [x for x in rows if x["model"] == name and x["budget"] == budget and x["condition"] == method]
                require(len(a) == 12, "partial readout")
                acc = lambda k: mean(x[k] for x in a)
                metrics = "—|—"
                seconds = "—"
                if a[0]["word_precision"] is not None:
                    metrics = pct(acc("word_precision"))+"|"+pct(acc("word_recall"))
                    seconds = f"{acc('seconds'):.3f}"
                rest = mean(x["hits"] for x in a if x["layout"] != 0)
                out.append(f"|{budget}×|{method}|{metrics}|{pct(acc('wide'))}|{pct(acc('close'))}|"
                           f"{acc('hits'):.2f}|{rest:.2f}|{seconds}|")
        out += [""]
    out += ["只有 peak、exact 使用分类器。时间仅含分类和汇总，不含生成缓存、模型加载和磁盘读取。"
            "这是一种利用固定词汇和格式的额外读出方式，不能解释模型自己如何作答，也未改善原模型的生成。", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait",action="store_true")
    args = ap.parse_args()
    protocol = (OUT/"protocol.json").read_text()
    require(protocol == dump(trial.policy()),"model protocol changed")
    rows = cases()
    spec = dump(dict(source=sha(Path(__file__).read_bytes()),trial=sha(protocol.encode()),
                     calibration=sha((VOUT/"calibration.json").read_bytes()),
                     analysis="independent dictionary on V only; exploratory, after first layout"))
    f = VOUT/"protocol.json"
    if f.exists():
        require(f.read_text()==spec, "readout changed")
    else:
        atomic(f,spec)
    start = time.monotonic()
    metrics = []
    for model in reversed(MODELS):
        from frequency_calibration import savepath
        from frequency_bank import path
        while args.wait and not savepath(model).exists():
            if STOP.exists():
                return
            require(time.monotonic()-start < 7200,"missing calibration")
            time.sleep(15)
        library,vocab = get(model)
        tok = AutoTokenizer.from_pretrained(local_model(model), local_files_only=True)
        for row in rows:
            if STOP.exists():
                return
            while args.wait and not path(model,row["id"]).exists():
                if STOP.exists():
                    return
                require(time.monotonic()-start < 7200,"missing input")
                time.sleep(15)
            metrics.extend(process(model,row,tok,library,vocab,sha(spec.encode())))
        del library
    atomic(VOUT/"metrics.csv",csv_text(metrics))
    atomic(VOUT/"report.md",render(metrics))


if __name__ == "__main__":
    main()
