"""Reuse the frozen, two-model development CWE caches for the attention transfer test."""
from itertools import islice
import json
import re

import torch

import fit_bank
from fit_methods import one
from grade import score
from packed import ROOT, template, pack_context, pack_ids
from ruler_data import N, TASKS
from strict_readout import word

DOCS = ("cwe-071", "cwe-114", "cwe-125", "cwe-327", "cwe-377")
ARM = "128.code.peak"
ENGLISH = re.compile(r"[a-z]+(?:[-'’][a-z]+)*")


def _development_row(docid):
    if docid not in DOCS:
        raise ValueError("Only the five cached CWE development cases are permitted")
    # ruler_data.build writes dev first, grouped by task. Only blocks 0 and 5–8
    # have fit_bank files here. Stop well before validation and confirmation.
    start = TASKS.index("cwe") * N
    with (ROOT / "data/ruler.jsonl").open() as source:
        for index, line in enumerate(islice(source, start, start + 9)):
            if index not in (0, 5, 6, 7, 8):
                continue
            row = json.loads(line)
            if (row["task"], row["split"]) != ("cwe", "dev") or row["id"] not in DOCS:
                raise ValueError("CWE development layout changed")
            if row["id"] == docid:
                return row
    raise ValueError("Missing development case "+docid)


@torch.inference_mode()
def load_transfer(name, docid, tok):
    """Return the bytes-derived 128× state, original accounting, exact query IDs, and row."""
    row = _development_row(docid)
    prefix, suffix = template(tok)
    context = pack_context(row["context"], tok, prefix)
    x, _ = fit_bank.read(name, row, prefix, context)
    state, meta, _ = one(x, ARM)
    q = pack_ids(row["question"], tok) + suffix + pack_ids(row["answer_prefix"], tok)
    return state, meta, q, row


def grade_transfer(text, row):
    """Score the generated continuation only. The two strict counts range from 0 to 10."""
    targets = {w.lower() for w in row["answers"]}
    if row["task"] != "cwe" or len(targets) != 10 or len(row["answers"]) != 10:
        raise ValueError("Expected ten distinct CWE targets")
    body = text.lower().strip()
    # Follow strict_readout on the whole response. For the fixed-size list,
    # repeated words consume slots and hyphenated words stay together.
    first = set(ENGLISH.findall(body)[:10])
    return dict(score=100 * score(row, text),
                strict=sum(word(body, w, keep_hyphens=True) for w in targets),
                strict10=len(targets & first))
