"""Prepare paired, held-out RULER-4096 samples from the KVPress parquet."""

import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlretrieve

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
REVISION = "24adceac8a0e6532936e8d721cd9e9084d2e4686"
URL = f"https://huggingface.co/datasets/simonjegou/ruler/resolve/{REVISION}/4096/test-00000-of-00001.parquet"
SHA256 = "47951890333763a6eede43bc5dbdc9f4f028f312a312f7299db05f7485ad1444"
SOURCE = ROOT / "third_party/ruler/4096.parquet"
DEST = ROOT / "data/ruler.jsonl"
TASKS = (
    "niah_multikey_2", "niah_multikey_1", "niah_multikey_3",
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2",
)
N = 50


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"RULER parquet digest mismatch at {path}")


def raw_rows():
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SOURCE.with_suffix(".download")
        urlretrieve(URL, tmp)
        verify(tmp)
        tmp.replace(SOURCE)
    verify(SOURCE)
    groups = {task: [] for task in TASKS}
    for row in pq.read_table(SOURCE).to_pylist():
        groups[row["task"]].append(row)
    if any(len(rows) != 500 for rows in groups.values()):
        raise ValueError("Expected 13 tasks of 500 items each")
    return groups


def build():
    groups = raw_rows()
    # Keep the same within-task indices together across related synthetic tasks.
    dev = random.Random(42).sample(range(500), N)
    test = random.Random(7).sample(sorted(set(range(500)) - set(dev)), N)
    seen = set()
    for split, indices in (("dev", dev), ("test", test)):
        for task in TASKS:
            for idx in indices:
                row = groups[task][idx]
                context = row["context"]
                question = row["question"]
                prefix = row["answer_prefix"]
                if context in seen or not context.strip():
                    raise ValueError(f"Repeated or empty context for {task} {idx}")
                # CWE has an official solved demonstration before the current list.
                current = context.rsplit("Below is a numbered list of words.", 1)[-1] if task == "cwe" else context
                if not question.strip() or not prefix.strip() or question.strip() in current or prefix.strip() in current:
                    raise ValueError(f"Invalid query boundary for {task} {idx}")
                seen.add(context)
                if not row["answer"] or not all(row["answer"]):
                    raise ValueError(f"Missing reference for {task} {idx}")
                yield {
                    "id": f"{task}-{idx:03d}", "task": task, "split": split,
                    "context": context, "question": question, "answer_prefix": prefix,
                    "answers": row["answer"], "max_new": row["max_new_tokens"],
                }


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".jsonl.tmp")
    rows = list(build())
    with tmp.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(DEST)
    print(f"{DEST}: {len(rows)} examples, SHA256 {hashlib.sha256(DEST.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
