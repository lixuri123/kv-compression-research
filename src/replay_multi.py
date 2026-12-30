"""Matched 64x CPU readouts. Only pre-question history may enter build()."""
import hashlib
import json
import re
import sys
from time import perf_counter

import torch

import cpu_decode
import cpu_replay_bank as bank
import fit_bank
import grade
from anchor_codec import Layout, Image, encode
from devpanel import sample
from fit_methods import alter
from packed import ROOT, pack_context, pack_ids, template
from precision_cpu import check_full
from precision_stress import cap
from query_scores import keyonly
from usage_build import dump

OUT = ROOT / "results/replay_choice/multi"
EXTRA = ROOT / "data/replay_questions.json"
LIMIT = 16


def build(rows, replay, scale):
    layers, heads, n = replay.shape
    assert rows.shape == (layers, heads, n+8, 2, 128)
    limit = cap(n, layers*heads, 64)
    full = cpu_decode.Store(rows[:, :, :n].reshape(-1, 2, 128), torch.full((layers, heads), n), n)
    stores = {"full": full}
    payloads = {}
    t = perf_counter()
    unique = keyonly(rows, extra=8)
    unique = unique / unique[..., 4:].mean(-1, keepdim=True).clamp_min(1e-6)
    seconds = perf_counter()-t
    for rank, scores in (("unique", unique), ("replay", replay)):
        img, mask = encode(rows, scores, Layout(), limit, rule="ls")
        for fit, result in (("ls", img), ("peak", alter(img, scale, mask, "peak"))):
            key = rank+"_"+fit
            packet = result.serialize()
            rebuilt = Image.parse(packet)
            dense, counts = rebuilt.rows(dtype=torch.float32)
            assert rebuilt.n == n and len(packet) <= limit and (counts == mask.sum(-1)+8).all()
            stores[key] = cpu_decode.Store(dense, counts, n+8)
            payloads[key] = dict(size=len(packet), sha=hashlib.sha256(packet).hexdigest())
    assert len({x["size"] for x in payloads.values()}) == 1
    return stores, payloads, seconds


def panel():
    extra = json.loads(EXTRA.read_text())
    ids = sorted(k for k in sample() if k.startswith("qa_"))
    # All ten documents with both caches available, fixed before comparing answers.
    common = {p.stem for p in (fit_bank.BASE/bank.QWEN).glob("qa_*.safetensors")}
    common &= {p.stem for p in (fit_bank.BASE/bank.LLAMA).glob("qa_*.safetensors")}
    if set(extra) != common or len(common) != 10:
        raise ValueError((sorted(extra), sorted(common), ids))
    dev = sample(50)
    for sid in sorted(common):
        row = dev[sid]
        parts = row["context"].split("Document ")
        q = extra[sid]
        assert len(q) == len({r["question"] for r in q}) == len({r["passage"] for r in q}) == 3
        for r in q:
            assert all(a and a.lower() in parts[r["passage"]].lower() for a in r["answers"])
        yield row, q


def norm(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower().replace(",", "")))


@torch.inference_mode()
def run(model_name):
    docs = list(panel())
    version = hashlib.sha256(EXTRA.read_bytes() + fit_bank.signature().encode()
                             + (ROOT/"src/replay_multi.py").read_bytes()).hexdigest()
    paths = {r["id"]: OUT / (model_name+"_"+r["id"]+".json") for r, _ in docs}
    todo = []
    for row, extra in docs:
        path = paths[row["id"]]
        if not path.exists():
            todo.append((row, extra))
        elif json.loads(path.read_text())["version"] != version:
            raise ValueError("frozen pilot version mismatch")
    if not todo:
        return
    model, tok = bank.load(model_name)
    prefix, suffix = template(tok)
    for row, extra in todo:
        start = perf_counter()
        sid = row["id"]
        body = pack_context(row["context"], tok, prefix)
        x, meta = fit_bank.read(model_name, row, prefix, body)
        stores, payload, cheap_s = build(x["rows"], x["plus"], x["scale"])
        del x
        prefix_q, _ = row["question"].split("Question: ", 1)
        qs = [(row["question"], row["answers"])] + [
            (prefix_q+"Question: "+r["question"]+" ", r["answers"]) for r in extra]
        prompts = [pack_ids(q, tok) + suffix + pack_ids(row["answer_prefix"], tok) for q, _ in qs]
        state = cpu_decode.CPUDecode(list(stores.values()), max(map(len, prompts))+LIMIT)
        results = []
        for i, ((question, answers), prompt) in enumerate(zip(qs, prompts, strict=True)):
            ref = check_full(model, stores["full"], prompt) if i == 0 else None
            state.at = 0
            generations, gap = cpu_decode.generate(model, tok, state, prompt, LIMIT, verify=ref)
            arms = {}
            for key, (pred, tokens, stopped) in zip(stores, generations, strict=True):
                score = grade.score(dict(task=row["task"], answers=answers), pred)
                exact = int(norm(pred) in [norm(a) for a in answers])
                arms[key] = dict(text=pred, tokens=tokens, stopped=stopped, score=score, exact=exact)
            results.append(dict(question=question, answers=answers, outputs=arms, gap=gap))
            print(sid, i, round(perf_counter()-start, 2), [a["score"] for a in arms.values()], flush=True)
        dump(paths[sid], dict(id=sid, version=version, model=model_name, source=meta["digest"],
                              n=int(meta["n"]), full_bytes=stores["full"].rows.nbytes, payload=payload,
                              unique_s=cheap_s, historical_replay_stage_s=json.loads(meta["elapsed"])[1],
                              results=results))
        del stores, state


if __name__ == "__main__":
    run(sys.argv[1])
