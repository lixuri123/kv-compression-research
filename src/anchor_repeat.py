"""Replication on 3 balanced dev blocks. Never uses a question to choose a codec."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import torch

import anchor_trial as pilot
import fit_methods as fm
import cpu_replication as rep
import cpu_replay_bank as bank
import cpu_decode
import grade
from packed import ROOT,template,pack_context,pack_ids
from cpu_prefix import now,enough
from precision_cpu import check_full
from pilot_report import put

OUT=ROOT/"results"/"anchor_repeat"
EXT=("sphere","sphere_raw","noise_a","noise_b")
ARMS=pilot.LABELS+[f"{f}.{a}" for f in pilot.BUDGET for a in EXT]
PRIMARY=[(f"{f}.both4",f"{f}.exact22") for f in pilot.BUDGET]
OTHER=[(f"{f}.{x}",f"{f}.{y}") for f in pilot.BUDGET for x,y in (
        ("same","exact22"),("both4","same"),("both4","tail4"),("both4","both2"),
        ("both4","lean"),("dual","both4"),("norm","both4"),("dual","norm"),
        ("dual","sphere"),("dual","sphere_raw"),("both4","sphere"),("both4","sphere_raw"),
        ("noise_a","both4"),("noise_b","both4"))]


def revision():
    h=hashlib.sha256((rep.revision()+pilot.revision()).encode())
    for k in ("anchor_repeat","fit_methods","spherical","paired"):
        h.update(Path(__file__).with_name(k+".py").read_bytes())
    return h.hexdigest()


def seal():
    subjects=rep.jobs()
    init=dict(ids=[r["id"] for r in subjects],version=revision(),source=bank.revision(),models=bank.MODELS,
        data=hashlib.sha256(json.dumps(subjects,sort_keys=True).encode()).hexdigest(),
        primary=PRIMARY,other=OTHER,arms=ARMS,split="dev",expected=len(subjects)*len(ARMS)*len(bank.MODELS),
        jitter=fm.NOISE,against_best=[f"{f}.{a}" for f in pilot.BUDGET for a in ("both4","dual")])
    val=json.dumps(init,sort_keys=True,indent=2)+"\n"
    for sub in ("raw","masks"):(OUT/sub).mkdir(parents=True,exist_ok=True)
    p=OUT/"protocol.json"
    if not p.exists():
        with p.open("x") as fp:fp.write(val)
    if p.read_text()!=val:raise ValueError("changed plan")
    return init


def dest(model,row,sub="raw"):
    if row["split"]!="dev" or model not in bank.MODELS:raise ValueError("development only")
    return OUT/sub/(model+"_"+row["id"]+(".jsonl" if sub=="raw" else ".npz"))


def prepare(x):
    states,stats,prev=pilot.stores(x)
    masks=list(prev)
    extra={"rows":x["rows"],"plus":x["kvzip"]}
    cache={}
    for f in pilot.BUDGET:
        for key in EXT:
            state,item,bits=fm.one(extra,f"{f}.code.{key}",cache)
            ix=pilot.LABELS.index(f"{f}.both4")
            encoded=np.packbits(bits.numpy(),axis=-1,bitorder="little")
            if key.startswith("sphere") and not np.array_equal(masks[ix-1],encoded):
                raise ValueError("mask does not match")
            if (item["slots"],item["limit"],item["payload"])!=tuple(stats[ix][k] for k in ("slots","limit","size")):
                raise ValueError("different cost")
            states.append(state)
            stats.append(dict(label=f"{f}.{key}",sha=item["sha"],slots=item["slots"],size=item["payload"],
                              fixed=stats[ix]["fixed"],limit=item["limit"]))
            masks.append(encoded)
    if [w["label"] for w in stats]!=ARMS:raise ValueError("design")
    return states,stats,np.stack(masks)


@torch.inference_mode()
def run(model,tok,name,row,ver):
    enough()
    start=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    x,meta=bank.read(name,row,prefix,doc)
    print(now(),name,row["id"],"construct",flush=True)
    states,stats,masks=prepare(x)
    del x
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    ref=check_full(model,states[0],q)
    pk=cpu_decode.CPUDecode(states,len(q)+row["max_new"])
    del states
    print(now(),name,row["id"],"decode",round(time.monotonic()-start,1),flush=True)
    outputs,gap=cpu_decode.generate(model,tok,pk,q,row["max_new"],verify=ref)
    del pk
    duration=time.monotonic()-start
    values=[]
    for z,(pred,ids,stop) in zip(stats,outputs,strict=True):
        values.append(dict(**z,id=row["id"],model=name,version=ver,digest=meta["digest"],split=row["split"],
                       task=row["task"],n=len(prefix)+len(doc),pred=pred,tokens=ids,stopped=stop,
                       gap=gap,score=grade.score(row,pred),wall=duration))
    p=dest(name,row,"masks")
    with p.with_suffix(".part").open("wb") as fp:
        np.savez(fp,masks=masks,labels=np.asarray(ARMS[1:]),n=len(prefix)+len(doc))
    p.with_suffix(".part").replace(p)
    put(dest(name,row),"".join(json.dumps(z,allow_nan=False)+"\n" for z in values))
    print(now(),name,row["id"],"commit",round(duration,2),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=bank.MODELS)
    cli.add_argument("--limit",type=int,default=39)
    cli.add_argument("--wait",type=int,default=0)
    cli.add_argument("--blocks",type=int,nargs="+",choices=rep.BLOCKS,default=rep.BLOCKS)
    args=cli.parse_args()
    who=args.name
    init=seal()
    model=None
    done=0
    subjects=rep.jobs()
    for i,row in enumerate(subjects):
        if rep.BLOCKS[i//13] not in args.blocks or dest(who,row).exists():continue
        if (ROOT/"PAUSE_CPU").exists() or done>=args.limit:break
        if init["version"]!=revision():raise ValueError("changed program")
        start=time.monotonic()
        while not bank.path(who,row).exists():
            if (ROOT/"PAUSE_CPU").exists():return
            if time.monotonic()-start>=args.wait:break
            time.sleep(10)
        if not bank.path(who,row).exists():continue
        if model is None:model,tok=bank.load(who)
        run(model,tok,who,row,init["version"])
        done+=1
    print(now(),who,"added",done,"of",len(subjects),flush=True)


if __name__=="__main__":main()
