"""Position coverage under realistic sub-two-bit storage. Isolated development block."""
import argparse
import time
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from packed import ROOT,template,pack_context,pack_ids
from cpu_prefix import now,enough,cases
from cpu_decode import CPUDecode,generate
from precision_cpu import check_full
from pilot_report import put
import cpu_replay_bank as bank
import breadth_methods as bm
import anchor_trial as base
import head_precision
import grade

OUT=ROOT/"results"/"breadth"
MODELS=bank.MODELS
ARMS=bm.ARMS


def revision():
    value=hashlib.sha256(base.revision().encode())
    for key in ("breadth_trial","breadth_methods","breadth_codec","head_precision"):
        value.update(Path(__file__).with_name(key+".py").read_bytes())
    return value.hexdigest()


def freeze():
    subjects=cases()
    if len(subjects)!=13 or not all(r["split"]=="dev" and r["id"].endswith("-327") for r in subjects):
        raise ValueError("pilot subjects")
    init=dict(subjects=[r["id"] for r in subjects],source=bank.revision(),code=revision(),
        digest=hashlib.sha256(json.dumps(subjects,sort_keys=True).encode()).hexdigest(),
        primary=bm.PRIMARY,secondary=bm.SECONDARY,models=MODELS,arms=ARMS,
        count=len(ARMS)*len(subjects)*len(MODELS),study="screen")
    obj=json.dumps(init,sort_keys=True,indent=2)+"\n"
    for sub in ("raw","diagnostics"):(OUT/sub).mkdir(exist_ok=True,parents=True)
    file=OUT/"protocol.json"
    if not file.exists():
        with file.open("x") as f:f.write(obj)
    if file.read_text()!=obj:raise ValueError("different program")
    return init


def dest(name,row,sub="raw"):
    return OUT/sub/(name+"_"+row["id"]+(".jsonl" if sub=="raw" else ".npz"))


@torch.inference_mode()
def run(name,model,tok,row,ver):
    enough()
    start=time.monotonic()
    print(now(),name,row["id"],"construct",flush=True)
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    source,meta=bank.read(name,row,prefix,doc)
    x=dict(rows=source["rows"],plus=source["kvzip"])
    del source
    states,info,masks,tier=bm.prepare(x)
    # All capacity and assignment decisions are final before appending the question.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    hf=check_full(model,states[0],q)
    decode=CPUDecode(states,len(q)+row["max_new"])
    print(now(),name,row["id"],"decode",round(time.monotonic()-start,1),flush=True)
    responses,diff=generate(model,tok,decode,q,row["max_new"],verify=hf)
    del decode
    packed=[]
    for item,(pred,ids,stop) in zip(info,responses,strict=True):
        packed.append(dict(**item,model=name,id=row["id"],split="dev",task=row["task"],version=ver,
                   pred=pred,tokens=ids,stopped=stop,score=grade.score(row,pred),gap=diff,
                   n=len(prefix)+len(doc),source=meta["digest"]))
    future=head_precision.future(model,x["rows"],q)
    errors=bm.measure(future,x,states,masks)
    p=dest(name,row,"diagnostics")
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez(f,n=len(doc)+len(prefix),masks=masks,high=tier,labels=np.array(ARMS[1:]),
                 diagnostics=np.array(list(errors)),errors=np.stack(list(errors.values())))
    p.with_suffix(".tmp").replace(p)
    put(dest(name,row),"".join(json.dumps(w,ensure_ascii=False,allow_nan=False)+"\n" for w in packed))
    print(now(),name,row["id"],"saved",round(time.monotonic()-start,1),len(packed),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=MODELS)
    cli.add_argument("--limit",type=int,default=13)
    args=cli.parse_args()
    init=freeze()
    jobs=[r for r in cases() if not dest(args.name,r).is_file()][:args.limit]
    if not jobs:return
    model,tok=bank.load(args.name)
    for row in jobs:
        if (ROOT/"PAUSE_CPU").exists():break
        if revision()!=init["code"]:raise ValueError("changed protocol")
        run(args.name,model,tok,row,init["code"])


if __name__=="__main__":main()
