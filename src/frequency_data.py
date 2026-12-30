"""Paired frequency lists. Generation checks local tokenizers, never model weights."""
from collections import Counter
from functools import lru_cache
import random


SEED = 20261229
LAYOUTS = 6
COUNTS = ((30, 3), (24, 9), (20, 13), (17, 16))
HEADER = "Study this numbered word list carefully.\n"
# Equal length and distinct spellings prevent proper-substring matches.
NOUNS = """
abbey actor adult agent alarm album alien alley angel angle ankle apple apron arena
armor arrow asset atlas bacon badge baker basin beach beard beast bench berry bingo
birth blade block blood board bonus booth brain brass bread breed brick bride broom
brush buddy burst buyer cabin cable camel canal candy canoe cargo cello chain chair
charm cheek chest child choir chord cider clamp class clerk clock cloth cloud coach
coast comet coral court cover crack crane crash cream creek crime cross crowd crown
crush curve cycle dairy daisy dance death delay depth devil diary doubt dough draft
drama dream dress drink eagle earth elbow enemy entry event fairy faith fault feast
fence fiber field fight flame flash fleet flesh flood floor flour fluid focus force
forge frame frost fruit ghost giant glass globe glory glove grain grant grape grass
grave group guard guest guide guilt habit haven heart honey horse hotel house human
image index judge juice knife label labor laser layer leash lemon level light limit
liver lodge logic lunch magic maker manor maple march match medal melon mercy merit
metal meter model money month motor mouse mouth music night noise novel nurse ocean
olive onion opera orbit organ owner paint panel panic party patch pause peace peach
pearl penny phase phone photo piano piece pilot plane plant plate point pound power
press price proof pupil queen queue radio rally ranch range ratio reach realm ridge
rifle rival river robot route ruler salad sauce scale scene scope score sense shade
shaft shape sheep sheet shelf shell shirt shock shore sight skill sleep slice smile
smoke snack snake sound space spear speed spice spine spoon sport stage stair state
steel stick stock stone store storm story strap straw strip style sugar sword table
taste teeth theme tiger title toast tooth topic tower track trail train trend trial
truck trust truth uncle union unity value venue verse video villa virus visit voice
watch water whale wheat wheel woman world youth zebra
""".split()


@lru_cache(maxsize=1)
def _tokenizers():
    from packed import QWEN, LLAMA, local_model
    from transformers import AutoTokenizer

    return tuple(AutoTokenizer.from_pretrained(local_model(name), local_files_only=True)
                 for name in (QWEN, LLAMA))


def _token_id(tok, word):
    ids = tok.encode(" " + word, add_special_tokens=False)
    if len(ids) == 1 and tok.decode(ids) == " " + word:
        return ids[0]
    return None


def _context(words):
    return HEADER + " ".join(f"{i}. {word}" for i, word in enumerate(words, 1)) + "\n"


def _layout(pool, layout):
    rng = random.Random(SEED + layout)
    vocab = rng.sample(pool, 122)
    focus, extra, background, absent = vocab[:16], vocab[16:18], vocab[18:120], vocab[120:]
    # Every pair gets a first and a final occurrence of each member. If a comes
    # first, b comes last. Both mirrors share these 32 positions.
    starts = rng.sample(range(64), 16)
    ends = rng.sample(range(566, 630), 16)
    interior = rng.sample(range(64, 566), 8 * 29)
    shared = [None] * 630
    blocks = []
    for j, (hi, lo) in enumerate(COUNTS):
        a_first = rng.randrange(2)
        for k in (0, 1):
            i = 2 * j + k
            a, b = focus[2*i:2*i+2]
            first, last = (a, b) if a_first else (b, a)
            for slots in (starts, ends):
                u, v = sorted(slots[2*i:2*i+2])
                shared[u], shared[v] = first, last
            cells = interior[29*i:29*(i+1)]
            for p in cells:
                shared[p] = ""  # reserved for a mirrored choice
            blocks.append((a, b, hi, lo, k, cells))
    # Each gap has an a-majority and a b-majority pair. Shuffle their question order.
    rng.shuffle(blocks)
    rest = extra * 30 + background * 3
    rng.shuffle(rest)
    for i, word in enumerate(shared):
        if word is None:
            shared[i] = rest.pop()
    for mirror in (0, 1):
        words, pairs = shared.copy(), []
        for a, b, hi, lo, k, cells in blocks:
            na, nb = (hi, lo) if mirror == k else (lo, hi)
            for u, p in enumerate(cells):
                words[p] = (a if u < hi - 2 else b) if mirror == k else (b if u < hi - 2 else a)
            pairs.append(dict(a=a, b=b, hi=hi, lo=lo, na=na, nb=nb))
        top = sorted(w for w, n in Counter(words).items() if n > 16)
        yield dict(id=f"f{layout:02d}{'ab'[mirror]}", layout=layout, mirror=mirror,
                   context=_context(words), words=words, pairs=pairs, top=top,
                   present=[extra[0], background[0]], absent=absent.copy())


def validate(rows):
    """Check all list counts, mirrors and controls. Safe on JSON round trips."""
    if len(rows) != 2 * LAYOUTS:
        raise ValueError("missing layout or mirror")
    by_key = {(r["layout"], r["mirror"]): r for r in rows}
    expected = {(i, j) for i in range(LAYOUTS) for j in (0, 1)}
    if set(by_key) != expected:
        raise ValueError("duplicate or unknown layout")
    for i in range(LAYOUTS):
        orig, twin = (by_key[i, m] for m in (0, 1))
        if (orig["present"], orig["absent"]) != (twin["present"], twin["absent"]):
            raise ValueError("presence controls changed")
        for m, row in enumerate((orig, twin)):
            words = row["words"]
            counts = Counter(words)
            if (len(words) != 630 or row["context"] != _context(words)
                    or row["id"] != f"f{i:02d}{'ab'[m]}"):
                raise ValueError("context mismatch")
            if (len(row["absent"]) != 2 or len(set(counts) | set(row["absent"])) != 122
                    or len(counts) != 120 or not (set(counts) | set(row["absent"])) <= set(NOUNS)
                    or [counts[w] for w in row["present"]] != [30, 3]):
                raise ValueError("vocabulary or presence mismatch")
            if (len(row["top"]) != 10
                    or row["top"] != sorted(w for w, n in counts.items() if n > 16)):
                raise ValueError("incorrect top ten")
            seen, balance = set(), Counter()
            for pair in row["pairs"]:
                a, b = pair["a"], pair["b"]
                hi, lo = pair["hi"], pair["lo"]
                if (a == b or seen.intersection((a, b))
                        or (counts[a], counts[b]) != (pair["na"], pair["nb"])
                        or sorted((counts[a], counts[b])) != [lo, hi]):
                    raise ValueError("pair count mismatch")
                seen.update((a, b))
                balance[hi, lo, counts[a] > counts[b]] += 1
            if balance != Counter((hi, lo, side) for hi, lo in COUNTS for side in (False, True)):
                raise ValueError("unbalanced sides")
            if (Counter(counts[w] for w in counts.keys()-seen) != {30: 2, 3: 102}
                    or seen.intersection(row["present"])):
                raise ValueError("background mismatch")
        wanted = orig["words"].copy()
        for x, y in zip(orig["pairs"], twin["pairs"], strict=True):
            a, b = x["a"], x["b"]
            if (a, b, x["na"], x["nb"]) != (y["a"], y["b"], y["nb"], y["na"]):
                raise ValueError("mirror label mismatch")
            pos = [j for j, word in enumerate(wanted) if word in (a, b)]
            for side in (pos[:2], pos[-2:]):
                if {wanted[j] for j in side} != {a, b}:
                    raise ValueError("unbalanced endpoints")
            if wanted[pos[0]] == wanted[pos[-1]]:
                raise ValueError("first and last word are the same")
            for j in pos[2:-2]:
                wanted[j] = b if wanted[j] == a else a
        if wanted != twin["words"]:
            raise ValueError("mirror changed non-targets or endpoints")


def generate():
    from packed import pack_context, template

    tokenizers = _tokenizers()
    encodings = [{w: _token_id(tok, w) for w in NOUNS} for tok in tokenizers]
    pool = [w for w in NOUNS if all(table[w] is not None for table in encodings)]
    rows = [row for i in range(LAYOUTS) for row in _layout(pool, i)]
    validate(rows)
    for tok, table in zip(tokenizers, encodings, strict=True):
        prefix, _ = template(tok)
        reference = None
        for row in rows:
            ids = pack_context(row["context"], tok, prefix)
            lookup = {table[w]: w for w in set(row["words"]) | set(row["absent"])}
            positions = [i for i, t in enumerate(ids) if t in lookup]
            if [lookup[ids[i]] for i in positions] != row["words"]:
                raise ValueError("list word does not match a unique token")
            if reference is None:
                reference = (len(ids), positions)
            if (len(ids), positions) != reference:
                raise ValueError("token alignment changed between documents")
    return rows

