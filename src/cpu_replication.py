"""Balanced prospective dev replication on three previously unscreened blocks."""
from pathlib import Path
import argparse
import json
import hashlib
import time
from datetime import datetime
import numpy as np
import torch

import cpu_replay_bank as bank
import cpu_replay_eval as paired
import precision_stress as stress
import cpu_decode
from cpu_prefix import cases,now,enough
from packed import ROOT,QWEN,LLAMA,template,pack_ids,pack_context
import query_scores
import grade,restore
from short_probe import Arm
from precision_cpu import check_full
from head_precision import calibration

OUT=ROOT/"results"/"replication"
BLOCKS=(2,3,4)
BASE=(
   Arm(20,"replay","bf16"), Arm(20,"replay","rot44"), Arm(20,"replay","rot44",0),
   Arm(20,"replay","rot33"), Arm(20,"replay","rot33",0),
   Arm(32,"replay","bf16"), Arm(32,"replay","rot44"), Arm(32,"replay","rot44",0),
   Arm(32,"replay","rot33"), Arm(32,"replay","rot33",0)
)
MORE=("32.v32","64.bf16","64.rot44","64.rot33","64.v22","64.v33","64.v32","64.v23","64.learned","64.shuffle")
ARMS=["full"]+[a.label for a in BASE]+list(MORE)
PRIMARY=[["20x.replay.rot44","20x.replay.bf16"],["32x.replay.rot44","32x.replay.bf16"],
         ["64.v32","64.rot44"]]
EXTRA=[["64.v32","64.v23"],["64.v32","64.v22"],["64.v32","64.v33"],["64.v32","64.rot33"],
       ["64.learned","64.v32"],["64.learned","64.shuffle"],["32.v32","32x.replay.rot44"]]
for fac in (20,32):
    for bits in ("rot44","rot33"):
        key=f"{fac}x.replay.{bits}"
        EXTRA.append([key,key+".bare"])
    EXTRA.append([f"{fac}x.replay.rot33",f"{fac}x.replay.rot44"])


def jobs():
    subjects=[r for k in BLOCKS for r in cases(k)]
    if not (len(set(r["id"] for r in subjects))==len(subjects)==39 and all(
          r["split"]=="dev" and r["id"].rsplit("-",1)[1] in {"012","379","140"} for r in subjects)):
        raise ValueError("expected three untouched development blocks")
    return subjects


def revision():
    h=hashlib.sha256((stress.revision()+paired.revision()).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def plan():
    return dict(version=1,models=list(bank.MODELS),blocks=BLOCKS,ids=[r["id"] for r in jobs()],arms=ARMS,
         primary=PRIMARY,secondary=EXTRA,code=revision(),data=hashlib.sha256(json.dumps(jobs(),sort_keys=True).encode()).hexdigest(),
         bank=bank.revision(),expected=2*len(jobs())*len(ARMS))


def freeze():
    p=OUT/"protocol.json"
    obj=plan()
    raw=json.dumps(obj,sort_keys=True,indent=2)+"\n"
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("x") as f:f.write(raw)
    if p.read_text()!=raw:raise ValueError("pre-registration changed")
    return obj


def path(name,row,part="raw"):
    return OUT/part/(name+"_"+row["id"]+(".jsonl" if part=="raw" else ".npz"))


def prepare(x,probes):
    # A common byte-level control is generated with two independent layouts
    # and must have identical bytes, not just an equal number of KV rows.
    base,summary,a=paired.construct(x,BASE)
    items,meta,tr,_=stress.encode_all(x,probes)
    refs={m["arm"]:i for i,m in enumerate(meta)}
    j=refs["32.rot44"]
    index=ARMS.index("32x.replay.rot44")
    if not (summary[index]["serialization_sha256"]==meta[j]["sha"] and
            np.array_equal(a[index-1],tr["mask_32.rot44"]) and
            torch.equal(base[index].rows,items[j].rows)):raise ValueError("reconstruction controls disagree")
    masks={m["arm"]:a[i-1] for i,m in enumerate(summary) if i}
    for i,m in enumerate(summary):
        if i==0 or m["arm"] in ARMS:
            m["sha"]=m.pop("serialization_sha256")
    for k in MORE:
        m=meta[refs[k]]
        summary.append(m)
        base.append(items[refs[k]])
        masks[k]=tr["mask_"+k]
    if list(masks)!=ARMS[1:] or [m["arm"] for m in summary]!=ARMS:
        raise ValueError("bad labels")
    views=dict(masks=np.stack(list(masks.values())),actions=tr["swap_64.learned"],
               shuffle=tr["swap_64.shuffle"],cost=tr["risk_64.learned"])
    return base,summary,views


@torch.inference_mode()
def run(name,row,model,tok,adapter,signature):
    enough()
    t=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    x,info=bank.read(name,row,prefix,doc)
    probes,drift=calibration(model,adapter,x["rows"],list(map(int,info["control"].split())))
    stores,stats,selection=prepare(x,probes)
    del x,probes
    print(now(),"decode",name,row["id"],round(time.monotonic()-t,2),flush=True)
    # None of the preceding functions accepts a real task question or answer.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    full=check_full(model,stores[0],q)
    state=cpu_decode.CPUDecode(stores,len(q)+row["max_new"])
    del stores
    outputs,logit_difference=cpu_decode.generate(model,tok,state,q,row["max_new"],verify=full)
    elapsed=time.monotonic()-t
    rows=[]
    for s,(pred,ids,stopped) in zip(stats,outputs,strict=True):
        rows.append(dict(id=row["id"],model=name,split="dev",n_ctx=n,task=row["task"],revision=signature,
               tokens=ids,pred=pred,score=grade.score(row,pred),stopped=stopped,source=info["digest"],
               first_error=logit_difference,restore_error=drift,duration_s=elapsed,
               **{k:s[k] for k in ("arm","slots","cap","payload","sha")}))
    trace=path(name,row,"masks")
    with trace.with_suffix(".part").open("wb") as f:
        np.savez(f,**selection,meta=np.asarray(json.dumps(info)),arms=np.asarray(ARMS[1:]),n=n)
    trace.with_suffix(".part").replace(trace)
    out=path(name,row)
    out.with_suffix(".part").write_text("".join(json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n" for r in rows))
    out.with_suffix(".part").replace(out)
    print(now(),"commit",name,row["id"],round(elapsed,2),[round(r["score"],3) for r in rows],flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=bank.MODELS)
    cli.add_argument("--phase",choices=("contexts","read","both"),default="both")
    cli.add_argument("--blocks",nargs="+",choices=BLOCKS,type=int,default=BLOCKS)
    cli.add_argument("--wait",type=int,default=4200)
    args=cli.parse_args()
    name=args.model
    init=freeze()
    for sub in ("raw","masks"):(OUT/sub).mkdir(exist_ok=True,parents=True)
    (bank.BASE/name).mkdir(exist_ok=True,parents=True)
    def needed(r):
        return not (bank.path(name,r) if args.phase=="contexts" else path(name,r)).exists()
    pending=[r for b in dict.fromkeys(args.blocks) for r in cases(b) if needed(r)]
    print(now(),name,args.phase,len(pending),init["code"],flush=True)
    if not pending:return
    model,tok=bank.load(name)
    grams=query_scores.base_grams(model) if args.phase!="read" else None
    adapter=restore.prepare(model,name)
    model.requires_grad_(False)
    for r in pending:
        if (ROOT/"PAUSE_CPU").exists():return
        if revision()!=init["code"]:raise RuntimeError("changed program")
        if args.phase!="read" and not bank.path(name,r).is_file():
            bank.run(name,r,model,tok,adapter,grams,init["bank"])
        if args.phase=="contexts" or path(name,r).is_file():continue
        start=time.monotonic()
        while not bank.path(name,r).is_file():
            if (ROOT/"PAUSE_CPU").exists():return
            if time.monotonic()-start>args.wait:raise TimeoutError(r["id"])
            time.sleep(12)
        run(name,r,model,tok,adapter,init["code"])


if __name__=="__main__":main()

