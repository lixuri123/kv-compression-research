"""Pre-query replay gain pilot. No selection on NIAH target locations."""
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
from packed import ROOT,template,pack_context,pack_ids
from pilot_report import put
from cpu_prefix import now,enough
from cpu_decode import CPUDecode,generate
from precision_cpu import check_full
from audit_masks import require
from grade import score
import copy_bank as bank
import copy_methods as rules

OUT=ROOT/"results"/"copy_cpu"
ARMS=rules.ARMS
MODELS=bank.MODELS


def revision():
    h=hashlib.sha256(bank.signature().encode())
    for k in ("copy_trial","copy_methods","fit_methods","cpu_decode","anchor_codec","precision_stress","grade","candidates"):
        h.update(Path(__file__).with_name(k+".py").read_bytes())
    return h.hexdigest()


def freeze():
    data=bank.subjects(list(bank.BLOCKS))
    init=dict(ids=[r["id"] for r in data],version=revision(),source=bank.signature(),models=MODELS,arms=ARMS,
              primary=rules.PRIMARY,blocks=bank.BLOCKS,expected=len(MODELS)*len(ARMS)*len(data),
              data=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),stage="screen")
    payload=json.dumps(init,sort_keys=True,indent=2)+"\n"
    for kind in ("raw","masks"):(OUT/kind).mkdir(exist_ok=True,parents=True)
    path=OUT/"protocol.json"
    if not path.exists():
        with path.open("x") as f:f.write(payload)
    require(path.read_text()==payload,"protocol changed")
    return init


def dest(name,row,folder="raw"):
    bank.path(name,row)
    return OUT/folder/(name+"_"+row["id"]+(".jsonl" if folder=="raw" else ".npz"))


def prepare(name,row,prefix,doc):
    x,meta=bank.bank.read(name,row,prefix,doc)
    y,info=bank.read(name,row,prefix,doc)
    require(meta["digest"]==info["source"],"prefix digest")
    terms=rules.weights(y["nll"],doc,len(prefix))
    return rules.prepare(x["rows"],x["kvzip"],y["scale"],terms),info


@torch.inference_mode()
def run(name,model,tok,row,init):
    enough()
    start=time.monotonic()
    print(now(),name,row["id"],"construct",flush=True)
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    (stores,metadata,masks),info=prepare(name,row,prefix,doc)
    prepared=time.monotonic()
    # The prescribed question and answer prefix only enter after the selectors are done.
    question=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    hf=check_full(model,stores[0],question)
    engine=CPUDecode(stores,len(question)+row["max_new"])
    print(now(),name,row["id"],"decode",round(prepared-start,1),flush=True)
    replies,gap=generate(model,tok,engine,question,row["max_new"],verify=hf)
    del engine
    end=time.monotonic()
    results=[]
    for m,(text,ids,stop) in zip(metadata,replies,strict=True):
        results.append(dict(**m,model=name,id=row["id"],split="dev",task=row["task"],n=len(prefix)+len(doc),
             version=init["version"],source=info["source"],gap=gap,pred=text,tokens=ids,
             stopped=stop,score=score(row,text)))
    diag=dest(name,row,"masks")
    with diag.with_suffix(".part").open("wb") as f:
        np.savez(f,masks=masks,n=len(doc)+len(prefix),arms=np.array(ARMS[1:]),meta=np.array(json.dumps(info)),
             elapsed=np.array([prepared-start,end-prepared]))
    diag.with_suffix(".part").replace(diag)
    put(dest(name,row),"".join(json.dumps(w,allow_nan=False)+"\n" for w in results))
    print(now(),name,row["id"],"commit",len(results),round(end-start,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    cli.add_argument("--blocks",type=int,nargs="+",choices=bank.BLOCKS,default=list(bank.BLOCKS))
    cli.add_argument("--wait",type=int,default=0)
    cli.add_argument("--limit",type=int,default=26)
    args=cli.parse_args()
    init=freeze()
    model=None
    done=0
    for row in bank.subjects(args.blocks):
        if (ROOT/"PAUSE_CPU").exists() or done>=args.limit:break
        if dest(args.model,row).is_file():continue
        start=time.monotonic()
        while not bank.path(args.model,row).exists():
            if (ROOT/"PAUSE_CPU").exists():break
            if time.monotonic()-start>=args.wait:break
            time.sleep(10)
        if not bank.path(args.model,row).exists():continue
        if model is None:model,tok=bank.bank.load(args.model)
        require(revision()==init["version"],"revision")
        run(args.model,model,tok,row,init)
        done+=1
    print(now(),args.model,"added",done,flush=True)

