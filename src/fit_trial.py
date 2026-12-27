"""Pilot on a single complete dev block with an actual reconstruction group-mean baseline."""
import argparse
import hashlib
from pathlib import Path
import time
import json
import numpy as np
import torch
from packed import ROOT,template,pack_ids,pack_context
from cpu_prefix import enough,now,cases
from cpu_decode import CPUDecode,generate
from precision_cpu import check_full
from pilot_report import put
import cpu_replay_bank as bank
import fit_bank as fb
import fit_methods as methods
import head_precision
import grade

OUT=fb.OUT
MODELS=bank.MODELS
ARMS=methods.ARMS


def subjects():return cases(0)


def revision():
    h=hashlib.sha256(fb.signature().encode())
    for nm in ("fit_trial","fit_methods","head_precision","precision_cpu","precision_stress",
               "spherical","cpu_decode","short_probe","anchor_codec","grade"):
        h.update(Path(__file__).with_name(nm+".py").read_bytes())
    return h.hexdigest()


def seal():
    expected=len(subjects())*len(ARMS)*len(MODELS)
    ver=revision()
    manifest=dict(revision=ver,inputs=fb.signature(),models=MODELS,split="dev",ids=[r["id"] for r in subjects()],
                   arms=ARMS,primary=methods.PRIMARY,records=expected,
                   basis=[json.loads((OUT/"conversion"/(name+".json")).read_text()) for name in MODELS])
    raw=json.dumps(manifest,sort_keys=True,indent=2)+"\n"
    for sub in ("raw","diagnostics"):(OUT/sub).mkdir(parents=True,exist_ok=True)
    file=OUT/"protocol.json"
    if not file.exists():
        with file.open("x") as f:f.write(raw)
    if file.read_text()!=raw:raise RuntimeError("changed protocol")
    return manifest


def dest(name,row,part="raw"):
    return OUT/part/(name+"_"+row["id"]+(".jsonl" if part=="raw" else ".npz"))


@torch.inference_mode()
def run(name,row,model,tok,signature):
    enough()
    t=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    x,meta=fb.read(name,row,prefix,doc)
    n=len(prefix)+len(doc)
    print(now(),name,row["id"],"construct",flush=True)
    states,info,masks=methods.prepare(x)
    # Query is separated from every choice, including the calibration queries.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    ref=check_full(model,states[0],q)
    decoded=CPUDecode(states,len(q)+row["max_new"])
    print(now(),name,row["id"],"free generation",round(time.monotonic()-t,1),flush=True)
    answers,first=generate(model,tok,decoded,q,row["max_new"],verify=ref)
    del decoded
    end=time.monotonic()
    source=head_precision.future(model,x["rows"],q)
    observed=methods.measure_after(x,states,masks,source)
    del source,x,states
    results=[]
    for entry,(pred,ids,stop) in zip(info,answers,strict=True):
        results.append(dict(**entry,model=name,id=row["id"],split="dev",task=row["task"],version=signature,
                     pred=pred,tokens=ids,stopped=stop,score=grade.score(row,pred),gap=first,
                     duration=end-t,n=n,source=meta["digest"]))
    p=dest(name,row,"diagnostics")
    with p.with_suffix(".part").open("wb") as fp:
        np.savez(fp,meta=np.asarray(json.dumps(meta)),masks=masks,observed=np.asarray(list(observed)),
                 stats=np.stack(list(observed.values())),tags=np.asarray(ARMS[1:]))
    p.with_suffix(".part").replace(p)
    put(dest(name,row),"".join(json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n" for r in results))
    print(now(),name,row["id"],"saved",round(time.monotonic()-t,2),
          [round(r["score"],2) for r in results],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=MODELS)
    ap.add_argument("--limit",type=int,default=13)
    args=ap.parse_args()
    name=args.model
    ver=seal()["revision"]
    rows=[r for r in subjects() if not dest(name,r).exists()][:args.limit]
    if not rows:return
    model,tok=bank.load(name)
    for row in rows:
        if revision()!=ver:raise RuntimeError("revision changed")
        before=time.monotonic()
        while not fb.path(name,row).exists():
            if time.monotonic()-before>=2400:raise TimeoutError(row["id"])
            if (ROOT/"PAUSE_CPU").exists():return
            time.sleep(12)
        if (ROOT/"PAUSE_CPU").exists():return
        run(name,row,model,tok,ver)


if __name__=="__main__":main()
