"""Counterfactual, density-controlled association tasks. No model weights needed."""
import random
import re


DENSITIES = (1, 4, 16, 32, 64, 128)
SLOT_LEN = 24
SLOTS = 169
HEADER_LEN = 40
DOC_LEN = HEADER_LEN + SLOTS * SLOT_LEN
HEADER = (
    "Read the records below. Each entity has one six-digit code. "
    "Remember the exact code assigned to each entity. Ignore unrelated sentences.\n"
)
PREFIX = "The code is"
ADJ = "small large green blue red white black brown old new dark light".split()
OBJ = "boat car truck chair bird dog cat bike train box book bag".split()
PLACE = "house shop bridge park school field lake road gate wall".split()


def _neutral(rng, n):
    pick = rng.choice
    base = f"The {pick(ADJ)} {pick(OBJ)} was near the {pick(ADJ)} {pick(PLACE)}"
    if n == 14:
        base += " and the old stone wall"
    elif n == 15:
        base += f" and the {pick(ADJ)} tree looked quiet"
    elif n != 9:
        raise ValueError(f"Unexpected neutral length {n}")
    return base + ".\n"


def _record(key, value):
    return f"Entity {key} has code {value}.\n"


def _question(key):
    return f"What is the code for {key}? Return only the six digits.\n"


def rows(tok):
    """Yield the two queries contiguously. Within a branch they share a document."""
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    n = len(encode(_record("K123", "456789")))
    if n not in (9, 15):
        raise ValueError(f"Expected Qwen3 or Llama 3.1 record length, got {n}")
    for g in range(32):
        rng = random.Random(721003 + g)
        keys = [f"K{k}" for k in rng.sample(range(100, 1000), 128)]
        values = [str(v) for v in rng.sample(range(100000, 1000000), 128)]
        # Mirror target slots and balance their ordering in each 16-block split.
        first = rng.randint(12, 72)
        targets = [first, SLOTS - 1 - first]
        if g % 2:
            targets.reverse()
        shams = [i - 1 for i in targets]
        pool = sorted(set(range(SLOTS)) - set(targets + shams))
        slots = targets + rng.sample(pool, 126)
        # Separate filler RNG keeps the assignment identical between tokenizers.
        filler = random.Random(818010 + g)
        header = HEADER + _neutral(filler, 14)
        a = [_neutral(filler, n) for _ in range(SLOTS)]
        b = [_neutral(filler, SLOT_LEN - n) for _ in range(SLOTS)]
        if len(encode(header)) != HEADER_LEN:
            raise ValueError("Unexpected header tokenization")
        if len(encode(_question(keys[0]))) != len(encode(_question(keys[1]))):
            raise ValueError("Target queries differ in length")
        for density in DENSITIES:
            variants = range(1 if density == 1 else 2)
            for swap in variants:
                live = values[:density]
                if swap:
                    live[0], live[1] = live[1], live[0]
                first_lines = a.copy()
                for j, value in enumerate(live):
                    first_lines[slots[j]] = _record(keys[j], value)
                context = header + "".join(x + y for x, y in zip(first_lines, b))
                ids = encode(context)
                if len(ids) != DOC_LEN:
                    raise ValueError(f"Unexpected token count {len(ids)} in group {g}")
                for query in variants:
                    key, gold = keys[query], live[query]
                    start = HEADER_LEN + SLOT_LEN * targets[query]
                    sham = HEADER_LEN + SLOT_LEN * shams[query]
                    key_start = start + len(encode("Entity"))
                    key_end = start + len(encode(f"Entity {key}"))
                    val_start = start + len(encode(f"Entity {key} has code "))
                    val_end = val_start + len(encode(gold))
                    spans = {
                        "key": [key_start, key_end],
                        "value": [val_start, val_end],
                        "record": [start, start + n],
                        "sham": [sham, sham + n],
                    }
                    for part, text in (("key", " " + key), ("value", gold),
                                       ("record", _record(key, gold)), ("sham", a[shams[query]])):
                        if ids[slice(*spans[part])] != encode(text):
                            raise ValueError(f"Misaligned {part} in group {g}")
                    yield {
                        "id": f"assoc-{g:02d}-{density:03d}-{swap}-{query}",
                        "group": g, "task": "assoc", "suite": "pair",
                        "split": "dev" if g < 16 else "test",
                        "density": density, "swap": swap, "query": query,
                        "context": context, "doc_ids": ids,
                        "question": _question(key), "answer_prefix": PREFIX,
                        "answers": [gold], "max_new": 12,
                        "opposite": live[1-query] if density > 1 else "",
                        "all_values": live.copy(), "spans": spans,
                    }


def judge(row, pred):
    """Classify the first independent six-digit value; no credit for later guesses."""
    match = re.search(r"(?<!\d)[0-9]{6}(?!\d)", pred)
    if match is None:
        return 0.0, "novel"
    value = match.group()
    if value == row["answers"][0]:
        return 1.0, "correct"
    if value == row["opposite"]:
        return 0.0, "other_target"
    if value in row["all_values"]:
        return 0.0, "distractor"
    return 0.0, "novel"
