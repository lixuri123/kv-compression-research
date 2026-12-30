"""Evaluate frozen, query-blind document caches using the existing CPU decoder."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import time

import torch

from cpu_decode import CPUDecode, Store
from cpu_prefix import enough, now
from cpu_replay_bank import load
from fit_methods import one
from frequency_bank import MODELS, OUT, STOP, atomic, cases, dump, path, read, sha
from mass_ops import repeat_penalty
from packed import pack_ids, template, stop_tokens
from precision_cpu import check_full

ARMS = ("full", "64.peak", "128.peak", "128.norm", "64.exact", "128.exact")
PENALTIES = (1.0, 1.1)
MAX_NEW = 40
PAIR = "Which word occurs more often in the list, {x} or {y}? Answer with the word only."
EXISTS = "Does the word {x} appear in the list? Answer Yes or No."
LIST = "List the ten most frequent words in the list. Return only these ten words separated by commas, without numbering."
RAW = OUT / "raw"


def policy():
    src = Path(__file__).resolve().parent
    files = ("frequency_trial", "fit_methods", "anchor_codec", "cpu_decode", "mass_ops",
             "precision_cpu", "precision_stress", "packed", "frequency_bank", "frequency_data")
    return dict(input_digest=sha((OUT/"inputs.json").read_bytes()),
                source={k: sha((src/f"{k}.py").read_bytes()) for k in files},
                models=list(MODELS), arms=list(ARMS), penalties=list(PENALTIES),
                list_limit=MAX_NEW, pair=PAIR, exists=EXISTS, listing=LIST,
                primary="128.peak minus Full, order-averaged constrained accuracy on 30:3 and 24:9",
                clusters=6, unit="layout", expected_documents=24)


def freeze():
    cases()
    RAW.mkdir(exist_ok=True, parents=True)
    file = OUT / "protocol.json"
    raw = dump(policy())
    if file.exists() and file.read_text() != raw:
        raise ValueError("frozen trial changed")
    atomic(file, raw)
    print(now(), "registered", sha(raw.encode()))


def single(tok, word):
    tokens = pack_ids(" " + word, tok)
    if len(tokens) != 1 or tok.decode(tokens) != " " + word:
        raise ValueError(("expected one alternative token", word))
    return tokens[0]


def same_mask_store(x, mask):
    use = torch.nn.functional.pad(mask, (0, 8), value=True)
    return Store(x["rows"][use], use.sum(-1), use.size(-1))


def prepare(x):
    """This part has no access to questions, labels, word positions or prompt order."""
    layers, heads, n = x["plus"].shape
    rows = x["rows"][:, :, :n]
    full_size = rows.numel() * rows.element_size()
    states = {"full": Store(rows.reshape(-1, 2, 128), torch.full((layers, heads), n), n)}
    sizes = {"full": dict(slots=layers*heads*n, payload=full_size, limit=full_size)}
    masks, cache = {}, {}
    for tag in ("64.peak", "128.peak", "128.norm"):
        b, method = tag.split(".")
        state, meta, mask = one(x, f"{b}.code.{method}", cache)
        if not 0 < meta["payload"] <= meta["limit"] <= full_size // int(b):
            raise ValueError("invalid serialized size")
        mask_sha = sha(mask.numpy().tobytes())
        states[tag] = state
        sizes[tag] = {k: meta[k] for k in ("slots","sha","limit","payload")} | {"mask":mask_sha}
        if b in masks:
            if (not torch.equal(masks[b], mask) or meta["payload"] != sizes[b+".peak"]["payload"]
                    or not torch.equal(states[b+".peak"].rows[:,1], state.rows[:,1])):
                raise ValueError("calibration changed the support, bytes or V")
        else:
            exact = same_mask_store(x, mask)
            if (not torch.equal(exact.counts, state.counts) or exact.start != state.start
                    or exact.start != n + 8):
                raise ValueError("unmatched exact control")
            masks[b] = mask
            states[b+".exact"] = exact
            sizes[b+".exact"] = dict(slots=len(exact.rows), payload=exact.rows.numel()*2,
                                     mask=mask_sha, over_budget=True)
    return [states[t] for t in ARMS], sizes, masks


def positions(tok, seq, row, masks):
    words = row["words"]
    token = {single(tok, w): w for w in set(words)}
    start = len(template(tok)[0])
    hits = [(k,token[t]) for k,t in enumerate(seq) if k >= start and t in token]
    if [w for k,w in hits] != words:
        raise ValueError("unmatched words")
    # Sum across layer/head copies of the original word token. Exclude numbers and punctuation.
    result = {}
    for b,mask in masks.items():
        counts = mask.sum((0,1)).tolist()
        result[b] = [counts[k] for k,w in hits]
    return result


def prompts(tok, row, suffix):
    def question(t, prefix):
        return pack_ids(t, tok) + suffix + pack_ids(prefix, tok)
    tests = []
    for i, p in enumerate(row["pairs"]):
        for rev in (0,1):
            x, y = (p["b"],p["a"]) if rev else (p["a"],p["b"])
            q = question(PAIR.format(x=x, y=y), "The more frequent word is")
            tests.append((f"p{i}.{rev}", q, single(tok,p["a"]), single(tok,p["b"])))
    for i, w in enumerate(row["present"] + row["absent"]):
        q = question(EXISTS.format(x=w), "Answer:")
        tests.append((f"w{i}", q, single(tok,"Yes"), single(tok,"No")))
    return tests, question(LIST, "The ten most frequent words are:")


def decisions(model, tok, states, tests):
    """Batch only queries of identical token length. No query is a prefix of another."""
    batches = defaultdict(list)
    for t in tests:
        batches[len(t[1])].append(t)
    gold = check_full(model, states[0], tests[0][1])
    gap = None
    out = {k:{} for k in ARMS}
    for width, batch in batches.items():
        for i in range(0, len(batch), 4):
            items = batch[i:i+4]
            pack = CPUDecode(states * len(items), width)
            inputs = torch.tensor([q for _,q,_,_ in items for _ in states])
            y = pack.forward(model, inputs).reshape(len(items), len(states), -1)
            del pack
            if not y.isfinite().all():
                raise ValueError("nonfinite logits")
            if gap is None:
                gap = float((gold - y[0,0]).abs().max())
                if gap > .002 or y[0,0].argmax() != gold.argmax():
                    raise ValueError(("full does not reproduce native logits", gap))
            for j,(key,_,a,b) in enumerate(items):
                for k,arm in enumerate(ARMS):
                    z = y[j,k]
                    best = int(z.argmax())
                    out[arm][key] = dict(delta=float(z[a]-z[b]), first=tok.decode([best]),
                                         chosen=int(best == a)-int(best == b),
                                         candidate_mass=float(z.softmax(-1)[[a,b]].sum()))
    return out, gap


def lists(model, tok, states, q):
    # Keep greedy and penalized copies in disjoint cache rows, sharing only the input bytes.
    stop = stop_tokens(model, tok)
    labels = [(a, p) for a in ARMS for p in PENALTIES]
    pack = CPUDecode([s for s in states for _ in PENALTIES], len(q)+MAX_NEW)
    mult = torch.tensor([p for a,p in labels])[:,None]
    seq = torch.tensor([q] * len(labels))
    prior = []
    done = torch.zeros(len(labels), dtype=torch.bool)
    for j in range(MAX_NEW):
        y = pack.forward(model, seq)
        if not y.isfinite().all():
            raise ValueError("nonfinite list logits")
        if j == 0:
            if (y[::2] - y[1::2]).abs().max() > .002 or not torch.equal(y[::2].argmax(1),y[1::2].argmax(1)):
                raise ValueError("list arms differ before penalty")
        else:
            y = repeat_penalty(y, torch.cat(prior, dim=1), mult)
        seq = y.argmax(1, keepdim=True)
        prior.append(seq)
        done |= (seq == torch.tensor(stop)).any(1)
        if done.all():
            break
    out = {a:{} for a in ARMS}
    for (arm,p), ids in zip(labels, torch.cat(prior,dim=1).tolist(), strict=True):
        end = next((k+1 for k,t in enumerate(ids) if t in stop),len(ids))
        ids = ids[:end]
        out[arm][str(p)] = dict(tokens=ids, stopped=ids[-1] in stop,
            text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
    return out


@torch.inference_mode()
def run(name, row, model, tok, version):
    enough()
    doc = row["id"]
    print(now(), name, doc, "building", flush=True)
    start = time.monotonic()
    x,meta,seq,suffix = read(name, doc, row["context"], tok)
    states,sizes,masks = prepare(x)
    del x
    # The only point at which the task and question data are accessed.
    hist = positions(tok, seq, row, masks)
    queries, list_query = prompts(tok, row, suffix)
    t = time.monotonic()
    print(now(), name, doc, "query", round(t-start,2), flush=True)
    scored, gap = decisions(model, tok, states, queries)
    t2 = time.monotonic()
    print(now(), name, doc, "generation", round(t2-t,2), "check",gap,flush=True)
    outputs = lists(model, tok, states, list_query)
    t3 = time.monotonic()
    obs = dict(id=doc, model=name, version=version, prefix=meta, gap=gap, sizes=sizes,
               copies=hist, tests=scored, lists=outputs, seconds=[t-start,t2-t,t3-t2])
    atomic(RAW/f"{name}_{doc}.json", dump(obs))
    print(now(), name, doc, "saved", round(t3-start,2),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["freeze", *MODELS])
    name = ap.parse_args().job
    if name == "freeze":
        freeze()
        return
    with (OUT/(name+".trial.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        protocol = (OUT/"protocol.json").read_text()
        if dump(policy()) != protocol:
            raise ValueError("configuration changed")
        model = None
        for row in cases():
            if STOP.exists():
                return
            doc = row["id"]
            if (RAW/f"{name}_{doc}.json").exists():
                continue
            start = time.monotonic()
            while not path(name,doc).exists():
                if STOP.exists():
                    return
                if time.monotonic()-start > 3600:
                    raise TimeoutError("prefill missing "+doc)
                time.sleep(10)
            if model is None:
                model,tok = load(name)
            run(name, row, model, tok, sha(protocol.encode()))


if __name__ == "__main__":
    main()
