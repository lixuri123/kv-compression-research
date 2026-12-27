"""Development-time score archives. Contains no downstream queries or answers."""
from pathlib import Path
import hashlib

import numpy as np
import torch


def digest(model, prefix, doc):
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(np.asarray([len(prefix), *prefix, *doc], dtype="<i4").tobytes())
    return h.hexdigest()


def save_scores(mask_path, model, prefix, doc, ranked):
    rank_dir = Path(mask_path).parent.parent / "ranks"
    rank_dir.mkdir(parents=True, exist_ok=True)
    dest = rank_dir / Path(mask_path).name
    arrays = {}
    for method, budget, mask, score, *_ in ranked:
        if method in ("kvzip", "kvgrad", "attic") and budget==.05:
            assert score.dtype == torch.bfloat16
            assert score.shape[-1] == len(prefix) + len(doc)
            arrays[method] = score.contiguous().view(torch.int16).cpu().numpy()
    if arrays:
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as out:
            np.savez(out, **arrays, digest=digest(model,prefix,doc), revision=1)
        tmp.replace(dest)
    return dest


def load_scores(path, model, prefix, doc, device="cpu"):
    with np.load(path, allow_pickle=False) as obj:
        if obj["revision"] != 1 or str(obj["digest"]) != digest(model,prefix,doc):
            raise ValueError("Different model, document or template in " + str(path))
        return {k: torch.from_numpy(obj[k]).view(torch.bfloat16).to(device)
                for k in obj.files if k in ("kvzip", "kvgrad", "attic")}

