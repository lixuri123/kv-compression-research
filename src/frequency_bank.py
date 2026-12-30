"""Question-blind, restartable CPU prefill and replay for the frequency crossover."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import cpu_replay_bank as bank
from cpu_prefix import enough, now
from fit_bank import signature
from packed import ROOT, template, pack_context, as_cache, as_tuple
from query_scores import base_grams
from rank_store import digest
import replay_moments
import restore

OUT = ROOT / "results" / "frequency"
CACHE = ROOT / ".cache" / "frequency"
MODELS = bank.MODELS
STOP = OUT / "PAUSE"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def atomic(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(".part")
    part.write_text(content)
    part.replace(path)


def revision():
    return sha(Path(__file__).read_bytes() + signature().encode())


def freeze():
    import frequency_data as data
    OUT.mkdir(exist_ok=True, parents=True)
    rows = data.generate()
    data.validate(rows)
    plan = dict(models=list(MODELS), bank=revision(), generator=sha(Path(data.__file__).read_bytes()),
                cases=rows)
    target = OUT / "inputs.json"
    if target.exists() and target.read_text() != dump(plan):
        raise ValueError("input plan changed")
    atomic(target, dump(plan))
    print(now(), len(rows), "documents", sha(target.read_bytes()))


def cases():
    import frequency_data as data
    plan = json.loads((OUT/"inputs.json").read_text())
    if (plan["bank"] != revision() or list(MODELS) != plan["models"]
            or plan["generator"] != sha(Path(data.__file__).read_bytes())):
        raise ValueError("study input code changed")
    rows = plan["cases"]
    data.validate(rows)
    if len(rows) != 12 or len({r["id"] for r in rows}) != 12:
        raise ValueError("expected twelve unique documents")
    return rows


def path(name, doc_id):
    return CACHE / name / (doc_id + ".safetensors")


@torch.inference_mode()
def build(name, doc_id, context, model, tok, grams, adapter):
    enough()
    p = path(name, doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    prefix, suffix = template(tok)
    body = pack_context(context, tok, prefix)
    ids = torch.tensor([prefix + body])
    n = ids.size(1)
    key = digest(name, prefix, body)
    start = time.monotonic()
    print(now(), name, doc_id, "prefill", n, flush=True)
    raw = bank.collect(as_tuple(model.model(input_ids=ids, use_cache=True).past_key_values), n)
    base = bank.native_kv(raw)
    t1 = time.monotonic()
    print(now(), name, doc_id, "replay", round(t1-start, 1), flush=True)
    x = replay_moments.compute(model, tok, ids, prefix, suffix, base, grams)
    t2 = time.monotonic()
    restored = bank.collect(as_tuple(restore.append(model, as_cache(base), adapter)), n+8)
    if not torch.equal(restored[:, :, :n], raw):
        raise ValueError("restore changed prefix")
    x = {"rows": restored, "plus": x["plus"], "scale": x["scale"]}
    if not all(t.isfinite().all() for t in x.values()):
        raise ValueError("nonfinite prefill")
    meta = dict(version=revision(), model=name, id=doc_id, digest=key, n=str(n),
                prefill_s=str(t1-start), replay_s=str(t2-t1))
    tmp = p.with_suffix(".part")
    save_file({k: v.contiguous() for k,v in x.items()}, str(tmp), metadata=meta)
    tmp.replace(p)
    print(now(), name, doc_id, "saved", round(time.monotonic()-start, 1), flush=True)


def read(name, doc_id, context, tok):
    prefix, suffix = template(tok)
    body = pack_context(context, tok, prefix)
    with safe_open(str(path(name, doc_id)), framework="pt", device="cpu") as f:
        meta = f.metadata()
        expected = (name, doc_id, revision(), digest(name, prefix, body), str(len(prefix)+len(body)))
        if tuple(meta[k] for k in ("model","id","version","digest","n")) != expected:
            raise ValueError("wrong saved document")
        x = {k: f.get_tensor(k) for k in f.keys()}
    l = 36 if name == bank.QWEN else 32
    n = int(meta["n"])
    if (x["rows"].shape != (l, 8, n + 8, 2, 128) or x["rows"].dtype != torch.bfloat16 or
            x["plus"].shape != (l, 8, n) or x["scale"].shape != (l, 8, n)
            or not all(v.isfinite().all() for v in x.values())):
        raise ValueError("cache integrity")
    return x, meta, prefix+body, suffix


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("job", choices=["freeze", *MODELS])
    name = arg.parse_args().job
    if name == "freeze":
        freeze()
        return
    with (OUT / (name + ".bank.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        todo = [r for r in cases() if not path(name, r["id"]).exists()]
        if not todo or STOP.exists():
            return
        model, tok = bank.load(name)
        grams = base_grams(model)
        adapter = restore.prepare(model, name)
        for r in todo:
            if STOP.exists():
                return
            build(name, r["id"], r["context"], model, tok, grams, adapter)


if __name__ == "__main__":
    main()
