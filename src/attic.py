"""Token selection for Attic-KV (arXiv:2610.12133v2, §4.3 and Appendix A)."""

from functools import lru_cache
from math import floor

import torch
import torch.nn.functional as F


CHUNK_SIZE = 4096
QA_LIMIT = 256
# Equivalent instruction for the paper's six extractive QA pairs.
QA_INSTRUCTION = (
    "\n\nWrite 6 likely reader questions about the preceding text. "
    "Answer each one with an exact quotation from the text containing the answer. "
    "Use this format for each pair:\nQ: ...\nA: ..."
)
QA_HEADER = "Questions a reader may ask about the previous context, with answers quoted from it:\n"


def qa_prompt(tok, suffix_ids: list[int]) -> list[int]:
    """Append this to the full document for greedy QA generation, once per document."""
    return tok.encode(QA_INSTRUCTION, add_special_tokens=False) + list(suffix_ids)


def qa_replay(tok, qa_ids: list[int]) -> list[int]:
    """Prepend the one-line header to generated QA tokens without re-tokenizing Q."""
    return tok.encode(QA_HEADER, add_special_tokens=False) + list(qa_ids)


@torch.inference_mode()
def _keydiff(kv, prefix_len, n):
    """Mean negative cosine to the mean normalized document key per layer/head."""
    score = torch.zeros(n, dtype=torch.float32, device=kv[0][0].device)
    heads = 0
    for keys, _ in kv:
        if keys.ndim != 4 or keys.size(0) != 1 or keys.size(2) < prefix_len + n:
            raise ValueError("Expected complete keys of shape [1, kv_heads, prefix + doc, head_dim]")
        # Accumulate one layer at a time. The prefix never contributes to the mean.
        x = F.normalize(keys[0, :, prefix_len : prefix_len + n].float(), dim=-1)
        center = F.normalize(x.mean(dim=1), dim=-1)
        score.sub_(torch.bmm(x, center.unsqueeze(-1)).sum(dim=0).squeeze(-1))
        heads += x.size(0)
    return (score / heads).cpu()


@lru_cache(maxsize=65536)
def _ends_sentence(tok, token_id: int) -> bool:
    piece = tok.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return any(ch in piece for ch in ".?!\r\n")


def _sizes(tok, chunk):
    """Return a sentence index per token plus the length of each sentence."""
    ids, sizes = [], []
    start = 0
    for i, token_id in enumerate(chunk, start=1):
        ids.append(len(sizes))
        if _ends_sentence(tok, token_id) or i == len(chunk):
            sizes.append(i - start)
            start = i
    return ids, sizes


def rehearsals(tok, doc: list[int], kv, prefix_len: int, ratios: list[float]) -> dict:
    """Build (cache_start, cache_end_exclusive, probe_ids) for each ratio and chunk.

    No scoring or generation. A short last chunk may have zero anchors: the caller
    must skip the empty anchor forward while still scoring the document-wide QA.
    """
    if prefix_len < 0 or any(not 0 <= r <= 1 for r in ratios):
        raise ValueError("Expected a non-negative prefix length and keep ratios in [0, 1]")
    out = {r: [] for r in ratios}
    if not doc or not out:
        return out
    score = _keydiff(kv, prefix_len, len(doc))
    for start in range(0, len(doc), CHUNK_SIZE):
        chunk = doc[start : start + CHUNK_SIZE]
        end = start + len(chunk)
        ranked = score[start:end].argsort(descending=True, stable=True).tolist()
        sentence_ids, lengths = _sizes(tok, chunk)
        for r, rows in out.items():
            anchors = ranked[: floor(r * len(chunk))]
            covered = {sentence_ids[i] for i in anchors}
            m = sum(lengths[s] for s in covered)
            # Sentence coverage sets the count, not which tokens to replay.
            probe = [chunk[i] for i in sorted(ranked[:m])]
            rows.append((prefix_len + start, prefix_len + end, probe))
    return out
