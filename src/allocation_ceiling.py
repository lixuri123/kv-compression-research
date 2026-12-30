"""Retrospective, document-wide choices among observed codecs. No model inference."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "allocation_ceiling"
OPTIONS = {
    "20": ("20x.replay.bf16", "20x.replay.rot44", "20x.replay.rot33"),
    "32": ("32x.replay.bf16", "32x.replay.rot44", "32x.replay.rot33", "32.v32"),
    "64": ("64.v22", "64.v32", "64.v23", "64.v33"),
    "64_same_slots": ("64.v32", "64.v23"),
    "64_expanded": ("64.v22", "64.v32", "64.v23", "64.v33",
                    "64.bf16", "64.rot44", "64.rot33", "64.learned"),
}


def complete(rows, tasks):
    blocks = defaultdict(set)
    for sid in rows:
        task, block = sid.rsplit("-", 1)
        if task not in tasks:
            raise ValueError("unknown task")
        blocks[block].add(task)
    return sorted(block for block in blocks if blocks[block] == set(tasks))


def ceiling(panel, choices):
    """Equal task weight on complete panels. Each input has one question here."""
    if not panel or not choices:
        raise ValueError("empty selection panel")
    means = {m: 100*mean(doc[m]["score"] for doc in panel.values()) for m in choices}
    best = max(means, key=means.get)
    changed = {}
    spread = 0
    top = []
    for sid, doc in sorted(panel.items()):
        if len({doc[m]["cap"] for m in choices}) != 1:
            raise ValueError("unmatched byte limits")
        sizes = [doc[m]["payload"] for m in choices]
        if min(sizes) <= 0 or max(sizes)>doc[best]["cap"]:
            raise ValueError("invalid payload")
        spread = max(spread, max(sizes)-min(sizes))
        high = max(doc[m]["score"] for m in choices)
        top.append(high)
        if high>doc[best]["score"]:
            changed[sid] = dict(base=doc[best]["score"], best=high,
                                options=[m for m in choices if doc[m]["score"] == high])
    return dict(n=len(panel), scores=means, best_fixed=[m for m in means if means[m]==means[best]],
                fixed=means[best], oracle=100*mean(top), gain=100*mean(top)-means[best],
                max_byte_spread=spread, improved=changed)


def analyze(rows, tasks):
    groups = {name:complete(data,tasks) for name,data in rows.items()}
    shared = sorted(set.intersection(*(set(v) for v in groups.values())))
    if not shared:
        raise ValueError("no complete shared block")
    result = dict(complete=groups, common=shared, models={})
    for name,data in rows.items():
        result["models"][name] = parts = {}
        for view, blocks in [("common",shared),("all_complete",groups[name])]:
            panel = {f"{task}-{block}":data[f"{task}-{block}"] for block in blocks for task in tasks}
            stats = {tag:ceiling(panel,choices) for tag,choices in OPTIONS.items()}
            if stats["64_same_slots"]["max_byte_spread"] != 0:
                raise ValueError("mixed precision control no longer exact")
            stats["64_without_cwe"] = ceiling({k:v for k,v in panel.items() if not k.startswith("cwe-")},
                                              OPTIONS["64"])
            parts[view] = stats
    return result


def main():
    from transformers import AutoTokenizer
    from packed import QWEN, LLAMA, local_model
    import cpu_replication as cr
    from replication_report import audit

    protocol = json.loads((cr.OUT/"protocol.json").read_text())
    jobs = cr.jobs()
    # The frozen JSON stores the tuple of block indices as an array.
    if json.dumps(cr.plan(), sort_keys=True) != json.dumps(protocol, sort_keys=True):
        raise ValueError("replication configuration changed")
    tasks = sorted({r["task"] for r in jobs})
    if len(tasks) != 13:
        raise ValueError("broken task panel")
    rows = {}
    for name in [QWEN,LLAMA]:
        tok = AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
        rows[name] = {r["id"]:audit(name,r,tok,protocol) for r in jobs if cr.path(name,r).is_file()}
    result = analyze(rows,tasks)
    # Post-hoc sensitivity only. Never change the frozen dataset or its official scores.
    example = "qa_1-140"
    if example in rows[LLAMA]:
        from grade import score
        source = next(r for r in jobs if r["id"]==example)
        alternative = dict(source, answers=[*source["answers"], "size of the input"])
        changed = deepcopy(rows)
        for row in changed[LLAMA][example].values():
            row["score"] = score(alternative, row["pred"])
        result["sensitivity"] = dict(id=example, added_alias="size of the input",
                                     llama=analyze(changed,tasks)["models"][LLAMA]["all_complete"])
    result["records"] = {k:len(v)*len(protocol["arms"]) for k,v in rows.items()}
    result["source_revision"] = protocol["code"]
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT/"summary.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT/"summary.json")
    print(result["records"], result["complete"])
    for name, views in result["models"].items():
        for view, measurements in views.items():
            for tag,p in measurements.items():
                print(name.split("-")[0],view,tag,p["n"],",".join(p["best_fixed"]),
                      round(p["fixed"],3),round(p["oracle"],3),p["max_byte_spread"],list(p["improved"]))


if __name__ == "__main__":
    main()
