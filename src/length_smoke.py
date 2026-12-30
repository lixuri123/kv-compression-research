"""Small out-of-domain read test. Document choice uses input lengths only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import time

from packed import ROOT, QWEN, LLAMA, local_model, template, pack_context, pack_ids

HERE = ROOT / "results" / "length_smoke"
DATASET = "2wikimqa"
MODELS = (QWEN, LLAMA)
INSTRUCTION = ("Answer the question based on the following passages. Only give me the answer "
               "and do not output any other words.\n\nThe following are given passages.\n")
LIMIT = 32
RATIOS = (16, 32, 64, 96, 128, 192, 256)
ARMS = ("full",) + tuple(f"{b}.code.peak" for b in RATIOS) + tuple(
    f"{b}.{kind}" for b in (64, 128) for kind in ("ref.exact22", "code.ls", "code.norm", "code.dual"))


def load_data():
    import pyarrow as pa
    path = Path.home() / ".cache/huggingface/datasets/THUDM___long_bench" / DATASET
    files = list(path.glob("1.0.0/4a916a4bde5c3481ac49b84d5dde69a9d2eefcd67f884ef65b3d97ee7cc91f3e/long_bench-test.arrow"))
    if len(files) != 1:
        raise ValueError("expected a single local dataset revision")
    table = pa.ipc.open_stream(pa.memory_map(str(files[0]))).read_all()
    return table, sha256(files[0].read_bytes()).hexdigest()


def encode(tok, doc):
    prefix, suffix = template(tok)
    body = pack_context(INSTRUCTION + doc, tok, prefix)
    return prefix, body, suffix


def select_inputs():
    from transformers import AutoTokenizer
    HERE.mkdir(exist_ok=True)
    table, source = load_data()
    lengths = {}
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(local_model(name), local_files_only=True)
        sizes = []
        for text in table["context"].to_pylist():
            prefix, body, _ = encode(tok, text)
            sizes.append(len(prefix) + len(body))
        lengths[name] = sizes
    cases = []
    for target in (8192, 16384):
        def distance(i):
            return max(abs(lengths[m][i] - target) for m in MODELS)
        ranked = sorted(range(len(table)), key=distance)
        for idx in ranked[:2]:
            if distance(idx) > target / 8:
                raise ValueError("no match within 12.5%")
            cases.append(dict(index=idx, id=table["_id"][idx].as_py(), target=target,
                              sizes={m: lengths[m][idx] for m in MODELS}))
    spec = dict(dataset=DATASET, source=source, models=MODELS, instruction=INSTRUCTION,
                cases=cases, arms=ARMS, max_new=LIMIT)
    raw = json.dumps(spec, indent=2) + "\n"
    p = HERE / "inputs.json"
    if p.exists() and p.read_text() != raw:
        raise ValueError("different input manifest")
    p.write_text(raw)
    print(cases)


def normalized(text):
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", cleaned).split()


def metrics(pred, refs):
    pred = normalized(pred)
    if not refs or not pred:
        return dict(f1=0., em=0.)
    values = [normalized(ref) for ref in refs]
    f1 = max(2 * sum((Counter(pred) & Counter(y)).values()) / (len(pred) + len(y)) for y in values)
    return dict(f1=f1, em=float(pred in values))


def filename(name, case):
    return HERE / f"{name}_{case['index']}.json"


def run_case(name, model, tok, grams, adapter, table, case, manifest_id):
    import torch
    import cpu_replay_bank as bank
    import replay_moments
    import restore
    from cpu_prefix import now, enough
    from packed import as_cache, as_tuple
    from cpu_decode import CPUDecode, generate, Store
    from expand_methods import make
    from precision_cpu import check_full
    from rank_store import digest

    enough()
    idx = case["index"]
    if table["_id"][idx].as_py() != case["id"]:
        raise ValueError("case ID changed")
    prefix, body, suffix = encode(tok, table["context"][idx].as_py())
    ids = torch.tensor([prefix + body])
    n = ids.size(1)
    if n != case["sizes"][name] or n + 2250 > model.config.max_position_embeddings:
        raise ValueError("input length")
    start = time.monotonic()
    print(now(), name, idx, n, "prefill", flush=True)
    v = bank.collect(as_tuple(model.model(input_ids=ids, use_cache=True).past_key_values), n)
    base = bank.native_kv(v)
    t1 = time.monotonic()
    print(now(), name, idx, "replay", flush=True)
    x = replay_moments.compute(model, tok, ids, prefix, suffix, base, grams)
    t2 = time.monotonic()
    cache = restore.append(model, as_cache(base), adapter)
    x["rows"] = bank.collect(as_tuple(cache), n+8)
    if not torch.equal(x["rows"][:, :, :n], v):
        raise ArithmeticError("unexpected prefix change")
    del base, cache
    l, h = v.shape[:2]
    states = [Store(v.view(-1, 2, 128), torch.full((l, h), n), n)]
    full = 512 * l * h * n
    meta = [dict(arm="full", limit=full, payload=full, slots=l*h*n, mask="")]
    codes, same = {}, {}
    for tag in ARMS[1:]:
        b, form, method = tag.split(".")
        store, record, mask = make(x, tag, codes)
        key = sha256(mask.numpy().tobytes()).hexdigest()
        if not 0 < record["payload"] <= record["limit"] <= full // int(b):
            raise ValueError("invalid payload")
        if form == "code":
            ident = (key, record["slots"], record["payload"])
            if same.setdefault(b, ident) != ident:
                raise ValueError("calibration changed the selected rows or budget")
        states.append(store)
        meta.append({k: record[k] for k in ("arm", "limit", "payload", "sha", "slots")} | dict(mask=key))
    del x, codes, v, mask
    t3 = time.monotonic()
    # Fetch the actual question and answer only after all histories are encoded.
    print(now(), name, idx, "decode", flush=True)
    question = table["input"][idx].as_py()
    q = pack_ids("\n\nQuestion: " + question + "\nAnswer:", tok) + suffix
    ref = check_full(model, states[0], q)
    engine = CPUDecode(states, len(q) + LIMIT)
    answers, gap = generate(model, tok, engine, q, LIMIT, verify=ref)
    end = time.monotonic()
    refs = table["answers"][idx].as_py()
    for record, (pred, tokens, stopped) in zip(meta, answers, strict=True):
        record.update(pred=pred, tokens=tokens, stopped=stopped, **metrics(pred, refs))
    observation = dict(manifest=manifest_id, model=name, index=idx, n=n, q=len(q),
                       digest=digest(name, prefix, body), gap=gap, answers=meta,
                       seconds=dict(prefill=t1-start, replay=t2-t1, encode_and_restore=t3-t2, decode=end-t3))
    target = filename(name, case)
    part = target.with_suffix(".part")
    part.write_text(json.dumps(observation, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    part.replace(target)
    print(now(), name, idx, "saved", round(end-start, 1), flush=True)


def setup():
    table, source = load_data()
    raw = (HERE / "inputs.json").read_bytes()
    spec = json.loads(raw)
    if (spec["source"] != source or spec["dataset"] != DATASET or spec["instruction"] != INSTRUCTION
            or spec["max_new"] != LIMIT or spec["arms"] != list(ARMS) or spec["models"] != list(MODELS)
            or len(set(c["index"] for c in spec["cases"])) != 4):
        raise ValueError("protocol changed")
    return table, spec["cases"], sha256(raw).hexdigest()


def trial(name):
    import torch
    import restore
    from cpu_replay_bank import load
    from query_scores import base_grams
    table, cases, manifest = setup()
    todo = [case for case in cases if not filename(name, case).exists()]
    if not todo:
        return
    if name == QWEN and (HERE / "sequence_models").exists():
        while not all(filename(LLAMA, c).exists() for c in cases):
            if (ROOT / "PAUSE_CPU").exists():
                return
            time.sleep(30)
    model, tok = load(name)
    grams = base_grams(model)
    adapter = restore.prepare(model, name)
    with torch.inference_mode():
        for case in todo:
            if (ROOT / "PAUSE_CPU").exists():
                break
            if case["target"] >= 16384:
                while True:
                    kb = next(int(a.split()[1]) for a in Path("/proc/meminfo").read_text().splitlines()
                              if a.startswith("MemAvailable:"))
                    if kb >= 190 * 2**20:
                        break
                    if (ROOT / "PAUSE_CPU").exists():
                        return
                    time.sleep(45)
            run_case(name, model, tok, grams, adapter, table, case, manifest)


def report():
    from value_review import write_csv, MODELS as sizes
    table, cases, manifest = setup()
    data, lines = [], ["# 2WikiMQA 长文本检查", "",
        "仅四道题，两个模型各做一遍。正文长度按两款分词器与目标长度的最大距离排序，每档取前两道。"
        "压缩仅看指令和正文，完成后才追加真实问题。解码上限 32。"
        "单元格为规范化英文词元 F1，满分 100。附表含精确匹配、生成截断和实际存储。", "",
        "[题号和参数](inputs.json) · [逐题指标](details.csv) · [程序](../../src/length_smoke.py)", "",
        "|模型|索引|长度|Full|" + "|".join(f"{n}×" for n in RATIOS) + "|",
        "|---|" + "---:|" * (3 + len(RATIOS))]
    for name in MODELS:
        for case in cases:
            y = json.loads(filename(name, case).read_text())
            if (y["manifest"] != manifest or y["model"] != name or y["index"] != case["index"]
                    or y["n"] != case["sizes"][name] or y["gap"] > .002
                    or [d["arm"] for d in y["answers"]] != list(ARMS)):
                raise ValueError("run metadata")
            refs = table["answers"][y["index"]].as_py()
            scores = []
            masks = {}
            for d in y["answers"]:
                tag = d["arm"]
                ratio = 1 if tag == "full" else int(tag.split(".")[0])
                if not 0 < d["payload"] <= d["limit"] <= y["n"] * sizes[name] * 512 // ratio:
                    raise ValueError("budget")
                if ".code." in tag and masks.setdefault(ratio, d["mask"]) != d["mask"]:
                    raise ValueError("mask")
                if not 0 < len(d["tokens"]) <= LIMIT or any(d[k] != v for k,v in metrics(d["pred"], refs).items()):
                    raise ValueError("answer mismatch")
                if tag == "full" or tag.endswith(".peak"):
                    scores.append(f'{d["f1"] * 100:.1f}')
                data.append(dict(model=name, index=y["index"], target=case["target"], n=y["n"],
                                 **{k:d[k] for k in ("arm","payload","limit","slots","f1","em","stopped")}))
            lines.append(f'|{name}|{y["index"]}|{y["n"]}|' + "|".join(scores) + "|")
    write_csv(HERE / "details.csv", data)
    lines.extend(["", "每档只有两道不同的题。模型、压缩率和问题不构成独立样本。"
                  "本地提示与判分仅用于检查，不报告 LongBench 榜单成绩，不将其与 RULER 均分混合。"])
    (HERE / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["select", "report", *MODELS])
    action = ap.parse_args().action
    if action == "select":
        select_inputs()
    elif action == "report":
        report()
    else:
        trial(action)

