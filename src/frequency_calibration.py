"""Build a fixed vocabulary of V prototypes on a separate numbered calibration list."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
from safetensors.torch import save_file, load_file

from cpu_prefix import now
from cpu_replay_bank import load
from frequency_bank import MODELS, CACHE, OUT, STOP, dump, atomic, sha
from frequency_data import NOUNS, _tokenizers, _token_id, _context
from packed import template, pack_context

SEED = 310291
VOUT = OUT/"value_readout"
VCACHE = CACHE/"value_readout"


def setup():
    toks = _tokenizers()
    vocab = sorted({w for w in NOUNS if all(_token_id(t, w) is not None for t in toks)})
    rng = random.Random(SEED)
    words = []
    while len(words) < 630:
        words.extend(rng.sample(vocab, len(vocab)))
    words = words[:630]
    if set(vocab) != set(words):
        raise ValueError("incomplete dictionary")
    return dict(seed=SEED,vocabulary=vocab,words=words,source=sha(Path(__file__).read_bytes()),
                method="layer/head-wise centered cosine to means over calibration token IDs",
                scope="exploratory V-only row votes, ordinary rows only, no document token labels at readout",
                planned="128.peak vs same-position BF16 and oracle labels, plus 64x, shuffled identity control")


def freeze():
    plan = dump(setup())
    f = VOUT/"calibration.json"
    if f.exists() and f.read_text() != plan:
        raise ValueError("calibration changed")
    atomic(f, plan)
    return json.loads(plan)


def savepath(name):
    return VCACHE/(name+".safetensors")


def centers(v, ids):
    # [heads, n, dim]. The dictionary includes the body punctuation and number tokens.
    classes, labels, lengths = torch.unique(ids, sorted=True, return_inverse=True, return_counts=True)
    mean = v.float().mean(1, keepdim=True)
    totals = torch.zeros((v.size(0),len(classes),v.size(-1)),dtype=torch.float32)
    totals.index_add_(1,labels,v.float())
    centers = (totals/lengths[None,:,None]).bfloat16()
    return centers, mean, classes


@torch.inference_mode()
def build(name, plan):
    if STOP.exists() or savepath(name).exists():
        return
    print(now(), "calibration", name, len(plan["vocabulary"]),flush=True)
    model,tok = load(name)
    prefix, _ = template(tok)
    doc = pack_context(_context(plan["words"]), tok, prefix)
    word_ids = torch.tensor([_token_id(tok,w) for w in plan["vocabulary"]])
    if [i for i in doc if i in set(word_ids.tolist())] != [_token_id(tok,w) for w in plan["words"]]:
        raise ValueError("calibration token mismatch")
    start = time.monotonic()
    past = model.model(input_ids=torch.tensor([prefix+doc]),use_cache=True).past_key_values
    proto, avg = [], []
    from packed import as_tuple
    for k,v in as_tuple(past):
        center,mu,classes = centers(v[0,:,len(prefix):].bfloat16(),torch.tensor(doc))
        proto.append(center)
        avg.append(mu)
    d = dict(prototypes=torch.cat(proto), mean=torch.cat(avg), classes=classes, word_ids=word_ids)
    if not all(t.isfinite().all() for t in d.values()):
        raise ValueError("nonfinite calibration")
    file = savepath(name)
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp = file.with_suffix(".part")
    save_file(d,str(tmp))
    elapsed = time.monotonic()-start
    entry = dict(model=name,sha=sha(tmp.read_bytes()),plan=sha(dump(plan).encode()),
                 bytes=tmp.stat().st_size,n=len(prefix)+len(doc),classes=len(classes),
                 seconds=elapsed,eligible_words=len(word_ids))
    atomic(VOUT/(name+".json"),dump(entry))
    tmp.replace(file)
    print(now(),entry,flush=True)


def get(name):
    file = savepath(name)
    entry = json.loads((VOUT/(name+".json")).read_text())
    plan = json.loads((VOUT/"calibration.json").read_text())
    if (entry["sha"] != sha(file.read_bytes()) or entry["plan"] != sha(dump(plan).encode())
            or plan["source"] != sha(Path(__file__).read_bytes()) or entry["model"] != name):
        raise ValueError("calibration mismatch")
    return load_file(str(file)), plan["vocabulary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=MODELS)
    args = parser.parse_args()
    build(args.name,freeze())
