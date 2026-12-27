"""Immutable manifests for the post-screen development and confirmation rounds."""
from hashlib import sha256
from pathlib import Path
import json
import re
from datetime import datetime
from functools import lru_cache

from devpanel import ROOT, MODEL, sample

OUT=ROOT/"results"/"studies"
SECOND="Meta-Llama-3.1-8B-Instruct"
SPLITS={"screen":("dev",0,5),"expand":("dev",5,20),"validate":("dev",20,50),
        "confirm":("test",0,50)}
EXCLUDE=("190",)
# Hash all computation from scorer and tokenizer boundary through outputs.
CODE=("study_plan","policy","study_run","study_report","devpanel","compact_rules","overlap",
      "compact_plan","boundary","candidates","codec","restore","rank_store","scoring","experiment",
      "packed","graph","attic","grade","paired","public_matrix","public_fetch","leaderboard","ruler_data")


def encoded(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def digest(value): return sha256(encoded(value)).hexdigest()


def code_identity():
    return {name+".py":sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest() for name in CODE}


def location(label):
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,47}",label): raise ValueError("invalid study identifier")
    return OUT/label


@lru_cache(maxsize=4)
def docs(stage):
    split,start,end=SPLITS[stage]
    data=sample(end,start,split)
    # Interleave over tasks just as in worker.ruler.
    groups={}
    for r in data.values():
        if r['split']!=split: raise ValueError("split")
        groups.setdefault(r["task"],[]).append(r)
    return {r["id"]:r for block in zip(*groups.values(),strict=True) for r in block}


def config(label,phase,arms,primary,explanation):
    from policy import parse
    location(label)
    if phase not in SPLITS or not explanation.strip(): raise ValueError("split or rationale")
    if not arms or len(arms)!=len(set(arms)) or len(arms)>24: raise ValueError("invalid study size")
    parsed=[parse(x) for x in arms]
    stores={k for a,b,k in parsed}
    compact=stores-{"bf16"}
    for key in stores:
        for s in ("kvzip","attic"):
            if f"{s}.raw.{key}" not in arms: raise ValueError("need matched raw hosts for "+key)
    if len(compact)>2: raise ValueError("too many storage schemes")
    if not all(x in arms for x in primary): raise ValueError("unregistered primary")
    if phase in ("validate","confirm"):
        if len(compact)>1: raise ValueError("select one codec before validation")
        tests=["bf16" if parse(x)[2]=="bf16" else "compact" for x in primary]
        if len(set(tests))!=len(tests) or not tests or set(tests)!={"bf16" if k=="bf16" else "compact" for k in stores}:
            raise ValueError("one primary per track")
    if phase=="confirm":
        controls={f"{s}.raw.{k}" for k in stores for s in ("kvzip","attic","kvgrad")}
        if not set(arms)<=set(primary)|controls: raise ValueError("exploratory arm on confirmation")
    data=docs(phase)
    split,start,end=SPLITS[phase]
    models=[MODEL,SECOND] if phase=="confirm" else [MODEL]
    return dict(label=label,phase=phase,split=split,slice=[start,end],registry=1,arms=list(arms),
                primary=list(primary),models=models,keep=.05,restore=8,bytes_per_slot=512,
                compact_budget="min(rounded BF16 slots x 512, full payload bytes // 20)",
                ids=list(data),data_digest=digest(data),code=code_identity(),note=explanation,
                sensitivity_exclude=list(EXCLUDE) if phase=="confirm" else [],
                planned_documents=len(data)*len(models),planned_records=len(data)*len(models)*len(arms),
                created_local=datetime.now().isoformat(timespec="seconds"))


def seal(label,phase,arms,primary,explanation):
    """Create once. A second use of the same label must never silently change a study."""
    plan=config(label,phase,arms,primary,explanation)
    path=location(label)
    if phase=="confirm":
        # Restrict seed-7 to one joint declaration, including all storage tracks.
        for other in OUT.glob("*/manifest.json"):
            if json.loads(other.read_text())["phase"]=="confirm":
                raise ValueError("confirmation split has been reserved already")
    path.mkdir(exist_ok=False,parents=True)
    for topic in ("raw","error","masks","frozen","checks"):
        (path/topic).mkdir()
    for file,check in plan["code"].items():
        data=Path(__file__).with_name(file).read_bytes()
        if sha256(data).hexdigest()!=check: raise RuntimeError("source changed during freeze")
        (path/"frozen"/file).write_bytes(data)
    plan['sha256']=digest(plan)
    file=path/"manifest.json"
    tmp=path/"manifest.partial"
    tmp.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(file)
    return plan


def load(label,verify=True):
    path=location(label)
    p=json.loads((path/"manifest.json").read_text())
    signature=p.pop("sha256")
    if signature!=digest(p) or label!=p["label"]: raise ValueError("manifest integrity")
    if verify:
        if p["code"]!=code_identity(): raise ValueError("changed computation after freeze")
        if p["data_digest"]!=digest(docs(p["phase"])): raise ValueError("changed subjects")
    p["sha256"]=signature
    return p


def key(model,row):
    return model+"_"+row["id"]


def sources(model,row):
    ids=[model+"_"+s+"-"+row["split"]+"_"+row["id"] for s in ("core","attic")]
    return [ROOT/"results"/"ranks"/(tag+".npz") for tag in ids]


def ready(model,row):
    return all(p.exists() and (ROOT/"results"/"raw"/(p.stem+".jsonl")).exists() for p in sources(model,row))


def sealed():
    for f in sorted(OUT.glob("*/manifest.json")):
        if not (f.parent/"COMPLETE").exists() and not (f.parent/"PAUSE").exists():
            yield load(f.parent.name,verify=False)


def pending(plan,model):
    if model not in plan["models"]: return
    path=location(plan["label"])/"raw"
    for row in docs(plan["phase"]).values():
        if not (path/(key(model,row)+".jsonl")).exists() and ready(model,row):
            yield row


def counter():
    s={}
    for f in sorted(OUT.glob("*/manifest.json")):
        p=load(f.parent.name,verify=False)
        path=f.parent
        s[p["label"]]=dict(phase=p["phase"],records=len(list((path/"raw").glob("*.jsonl")))*len(p["arms"]),
                            expected=p["planned_records"],errors=len(list((path/"error").glob("*.txt"))),
                            audited=(path/"COMPLETE").exists())
    return s
