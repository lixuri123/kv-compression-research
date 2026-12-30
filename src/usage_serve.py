"""Repeated questions about the same sealed document. Greedy batch size 1."""
from hashlib import sha256
import json
import os
import re
import sys
from time import perf_counter as clock

import torch

import lanes
from anchor_codec import Image
from cpu_decode import CPUDecode, Store
from cpu_prefix import now
from packed import pack_ids, stop_tokens
from rank_store import digest
from usage_build import CACHE, OUT, FACTORS, setup, dump

# Derived from the text only. These extra questions are not benchmark scores.
EXTRA = [
    (1, "What is the common abbreviation for Southern California?", ["SoCal"]),
    (6, "Which fault is specifically described as capable of a magnitude 8.0 event?",
     ["San Andreas Fault", "San Andreas", "the San Andreas Fault"]),
    (9, "Which county did the Los Angeles Times add to its list in 1999?",
     ["Imperial", "Imperial County"]),
    (13, "About how many earthquakes occur in southern California each year? Answer in digits.",
     ["10,000", "10000", "about 10000", "approximately 10000"]),
    (17, "Which city across the Mexican border is included in the Southern California Megaregion?",
     ["Tijuana", "Tijuana Mexico"]),
]
REPS = 3


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace(",", "")))


def questions(row):
    instruction = row["question"].split("Question: ")[0]
    result = [(19, row["question"], row["answers"])]
    passages = row["context"].split("Document ")
    for i, question, answers in EXTRA:
        if answers[0].lower() not in passages[i].lower():
            raise ValueError("expected evidence absent")
        result.append((i, instruction + "Question: " + question + " ", answers))
    return result


class DenseHead:
    """Full BF16 resident. Expand only one layer for the initial multi-token suffix."""
    def __init__(self, rows, room, lengths):
        self.rows = rows
        self.lengths = lengths
        self.k = torch.empty((rows.size(0), room, 128), dtype=torch.float32)
        self.v = torch.empty_like(self.k)

    def apply(self, q, k, v, step, out):
        off, t = int(step[0]), len(step)
        end = off + t
        self.k[:, off:end].copy_(k)
        self.v[:, off:end].copy_(v)
        if t == 1:
            out.copy_(lanes.dense(self.rows.view(-1, 2, 128), self.lengths,
                                  q.contiguous(), self.k, self.v, end))
            return
        n = self.rows.size(1)
        keys = torch.cat((self.rows[:, :, 0].float(), self.k[:, :end]), 1)
        vals = torch.cat((self.rows[:, :, 1].float(), self.v[:, :end]), 1)
        scores = torch.bmm(q.flatten(1, 2), keys.transpose(1, 2)) * (128 ** -0.5)
        denied = torch.arange(n+end)[None, :] > n + step[:, None]
        scores.view(q.size(0), q.size(1), t, -1).masked_fill_(denied, -torch.inf)
        out.copy_(torch.bmm(scores.softmax(-1), vals).view_as(q))


class DenseSteps(CPUDecode):
    def __init__(self, raw, room):
        self.l, self.h, n = raw.shape[:3]
        self.d, self.at, self.n, self.room = 128, 0, 1, room
        self.starts = torch.tensor([[n]])
        counts = torch.full((self.h,), n, dtype=torch.int32)
        self.layers = [[DenseHead(x, room, counts)] for x in raw]
        self.historical_bytes = raw.nbytes
        self.shared_bytes = counts.nbytes
        self.live_bytes = sum(x.k.nbytes + x.v.nbytes for x, in self.layers)


def infer(model, state, prompt, stop, limit):
    state.at = 0
    ids = prompt
    tokens = []
    start = clock()
    for i in range(limit):
        logits = state.forward(model, ids)
        ids = logits.argmax(1, keepdim=True)
        token = int(ids[0, 0])
        if i == 0:
            first = clock()
        tokens.append(token)
        if token in stop:
            break
    end = clock()
    if not torch.isfinite(logits).all():
        raise ArithmeticError("invalid logits")
    return dict(tokens=tokens, ttft=first-start, wall=end-start, stopped=tokens[-1] in stop)


def verify(model, raw, images, states, prompt, room):
    """Compare the first two tokens against the uncompressed arithmetic for each history."""
    gaps = {}
    for k, state in states.items():
        if k == "full":
            rows = raw.view(-1, 2, 128)
            counts = torch.full(raw.shape[:2], raw.size(2))
            start = raw.size(2)
        else:
            rows, counts = images[k].rows(torch.float32)
            start = images[k].n + images[k].fields.tail
        ref = CPUDecode([Store(rows, counts, start)], room)
        state.at = 0
        ids = prompt
        errors = []
        for _ in range(2):
            truth = ref.forward(model, ids)
            out = state.forward(model, ids)
            err = float((truth-out).abs().max())
            if not err < .003 or int(truth.argmax()) != int(out.argmax()):
                raise ArithmeticError((k, err, int(truth.argmax()), int(out.argmax())))
            errors.append(err)
            ids = truth.argmax(1, keepdim=True)
        gaps[k] = errors
        del ref, rows
    return gaps


@torch.inference_mode()
def serve(name):
    spec = json.loads((OUT / f"{name}_build.json").read_text())
    model, tok, row, prefix, suffix, body = setup(name)
    folder = CACHE / name
    assert spec["source"] == digest(name, prefix, body) and spec["id"] == row["id"]
    assert spec["model"] == name and spec["threads"] == torch.get_num_threads()
    assert spec["cores"] == sorted(os.sched_getaffinity(0))
    raw = torch.load(folder / "full.pt", weights_only=True, map_location="cpu")
    assert raw.is_contiguous() and sha256(raw.view(torch.uint8).numpy()).hexdigest() == spec["full_sha"]
    images = {}
    for r in FACTORS:
        packet = (folder / f"{r}.dat").read_bytes()
        assert sha256(packet).hexdigest() == spec["arms"][str(r)]["sha"]
        images[str(r)] = Image.parse(packet)
    del packet
    cases = questions(row)
    prompts = [torch.tensor([pack_ids(q, tok)+suffix+pack_ids(row["answer_prefix"], tok)])
               for _, q, _ in cases]
    limit = row["max_new"]
    room = max(p.numel() for p in prompts) + limit
    stop = stop_tokens(model, tok)
    states = {"full": DenseSteps(raw, room)}
    states.update({k: lanes.PackedSteps([img], room) for k, img in images.items()})
    gaps = verify(model, raw, images, states, prompts[0], room)
    resident = {k: dict(history=s.historical_bytes, added=s.live_bytes,
                        shared=s.shared_bytes + s.starts.nbytes) for k, s in states.items()}
    report = dict(model=name, source=spec["source"], id=row["id"], limit=limit, room=room,
                  questions=cases, reps=REPS, gaps=gaps, resident=resident, runs=[])
    seen = {}
    print(now(), name, "verified", gaps, flush=True)
    for rep in range(REPS):
        for j, (doc, question, refs) in enumerate(cases):
            order = list(states)
            first = (rep+j) % len(order)
            for run_index, k in enumerate(order[first:] + order[:first]):
                obs = infer(model, states[k], prompts[j], stop, limit)
                text = tok.decode(obs["tokens"], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False).strip()
                if seen.setdefault((j, k), obs["tokens"]) != obs["tokens"]:
                    raise ArithmeticError("greedy answer changed on reuse")
                obs.update(rep=rep, question=j, doc=doc, arm=k, order=run_index,
                           prompt_tokens=prompts[j].numel(), pred=text,
                           match=normalized(text) in set(map(normalized, refs)))
                report["runs"].append(obs)
                print(now(), rep, doc, k, repr(text), round(obs["wall"], 3), flush=True)
            dump(OUT / f"{name}_serving.partial.json", report)
    dump(OUT / f"{name}_serving.json", report)


if __name__ == "__main__":
    serve(sys.argv[1])
