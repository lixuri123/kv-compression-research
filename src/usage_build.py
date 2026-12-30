"""Single-document build cost. No question until the history is sealed."""
import json
import os
import resource
import sys
from hashlib import sha256
from time import perf_counter as clock

import torch

from packed import ROOT, as_cache, as_tuple, pack_context, template
import cpu_replay_bank as bank
from cpu_prefix import cases, enough, now
from anchor_codec import Image, Layout, encode
from fit_methods import alter
from precision_stress import cap
from query_scores import base_grams
from rank_store import digest
import replay_moments
import restore

OUT = ROOT / "results/usage"
CACHE = ROOT / ".cache/usage"
DOC = "qa_1-327"
FACTORS = (32, 64)


def dump(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def setup(name):
    if name not in bank.MODELS:
        raise ValueError(name)
    enough()
    row = next(r for r in cases() if r["id"] == DOC and r["split"] == "dev")
    model, tok = bank.load(name)
    prefix, suffix = template(tok)
    body = pack_context(row["context"], tok, prefix)
    return model, tok, row, prefix, suffix, body


@torch.inference_mode()
def build(name):
    model, tok, row, prefix, suffix, body = setup(name)
    ids = torch.tensor([prefix + body])
    n = ids.size(1)
    folder = CACHE / name
    folder.mkdir(exist_ok=True, parents=True)
    grams = base_grams(model)
    adapter = restore.prepare(model, name)
    model.model(input_ids=ids[:, :32], use_cache=True)
    report = dict(model=name, id=row["id"], n=n, source=digest(name, prefix, body),
                  cores=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(),
                  process_peak_mib={}, seconds={}, arms={})
    times = report["seconds"]
    def mark(stage, start):
        times[stage] = clock() - start
        report["process_peak_mib"][stage] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(now(), stage, round(times[stage], 3), flush=True)

    print(now(), "prefill", n, flush=True)
    start = clock()
    past = model.model(input_ids=ids, use_cache=True).past_key_values
    raw = bank.collect(as_tuple(past), n)
    del past
    mark("prefill", start)
    start = clock()
    base = bank.native_kv(raw)
    x = replay_moments.compute(model, tok, ids, prefix, suffix, base, grams)
    mark("replay", start)
    start = clock()
    aug = restore.append(model, as_cache(base), adapter)
    rows = bank.collect(as_tuple(aug), n + 8)
    mark("restore", start)
    if not torch.equal(rows[:, :, :n], raw):
        raise ArithmeticError("source changed during restoration")
    del aug, base
    report["full_bytes"] = raw.nbytes
    torch.save(raw, folder / "full.pt")
    for factor in FACTORS:
        limit = cap(n, raw.size(0)*raw.size(1), factor)
        start = clock()
        base_image, mask = encode(rows, x["plus"], Layout(), limit)
        packet = alter(base_image, x["scale"], mask, "peak").serialize()
        mark("encode_" + str(factor), start)
        img = Image.parse(packet)
        assert img.size == len(packet) <= limit and img.n == n
        (folder / f"{factor}.dat").write_bytes(packet)
        report["arms"][factor] = dict(payload=len(packet), limit=limit, sha=sha256(packet).hexdigest())
    report["full_sha"] = sha256(raw.view(torch.uint8).numpy()).hexdigest()
    dump(OUT / f"{name}_build.json", report)
    print(now(), "verified", name, flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
