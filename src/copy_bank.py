"""Build first-exposure loss and reread loss on the early development documents only."""
import argparse
from pathlib import Path
import hashlib
import time
import json
import torch
from safetensors.torch import safe_open,save_file
from transformers import AutoTokenizer
import stream_layers
import cpu_replay_bank as bank
import copy_signal as signal
from packed import template,pack_context,local_model,ROOT
from cpu_prefix import cases,enough,now
from candidates import select
from audit_masks import require
from rank_store import digest

BASE=ROOT/".cache"/"copy_scores"
BLOCKS={0:"327",2:"012"}
MODELS=bank.MODELS


def subjects(blocks):
    if not blocks or len(set(blocks))!=len(blocks) or set(blocks)-set(BLOCKS):raise ValueError("pilot blocks")
    allrows=[]
    for i in blocks:
        records=cases(i)
        require(len(records)==13 and all(r["split"]=="dev" and r["id"].endswith("-"+BLOCKS[i]) for r in records),"pilot")
        allrows.extend(records)
    return allrows


def path(name,row):
    if (name not in MODELS or row["id"][-3:] not in BLOCKS.values() or row["split"]!="dev"):
        raise ValueError("development only")
    return BASE/name/(row["id"]+".safetensors")


def signature():
    h=hashlib.sha256(bank.revision().encode())
    for f in ("copy_signal","copy_bank","replay_moments","stream_layers","query_scores","vector_codec","codec"):
        h.update(Path(__file__).with_name(f+".py").read_bytes())
    return h.hexdigest()


def read(name,row,prefix,doc):
    n=len(prefix)+len(doc)
    with safe_open(str(path(name,row)),framework="pt",device="cpu") as f:
        info=f.metadata()
        require((info["version"],info["id"],info["source"],info["model"])==
            (signature(),row["id"],digest(name,prefix,doc),name),"unexpected source")
        data={k:f.get_tensor(k) for k in f.keys()}
    l,h=(36 if name==bank.QWEN else 32),8
    require(set(data)=={"nll","delta","scale","plus"} and data["nll"].shape==(2,n) and
        data["delta"].shape==(l,2) and data["plus"].shape==data["scale"].shape==(l,h,n) and
        all(y.isfinite().all() and y.min()>=0 for y in data.values()) and
        not data["nll"][:,:len(prefix)].any() and data["scale"].min()>=.75 and data["scale"].max()<=1.35001,
        "artifact shape or bounds")
    require(float(info["match"])>=.995 and float(info["relative"])<.003 and data["delta"].max()<=.01,"signal drift")
    return data,info


@torch.inference_mode()
def build(name,model,tok,row):
    enough()
    start=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(prefix)+len(doc)
    x,meta=bank.read(name,row,prefix,doc)
    plans=signal.repeats(model.config,tok,prefix,doc,suffix)
    print(now(),name,row["id"],"start",n,flush=True)
    def show(i,x):
        if (i+1)%8==0:print(now(),name,row["id"],i+1,"layers",round(time.monotonic()-start,1),x,flush=True)
    nll,delta,plus,scale=signal.score(model,x["rows"][:,:,:n],prefix,doc,plans,progress=show)
    z=x["kvzip"]
    diff=float((z-plus).norm()/z.norm())
    k=round(n*.05)*z.shape[0]*z.shape[1]
    match=float((select(plus,k)&select(z,k)).sum())/k
    diffkv=float(delta.max())
    elapsed=time.monotonic()-start
    print(now(),name,row["id"],"precheck",round(elapsed,1),diff,match,diffkv,flush=True)
    require(diff<.003 and match>=.995 and diffkv<=.01,"replay deviates from archived inputs")
    data=dict(nll=torch.nn.functional.pad(nll,(len(prefix),0)),delta=delta,scale=scale,plus=plus)
    details=dict(version=signature(),source=meta["digest"],id=row["id"],model=name,n=str(n),
        split="dev",elapsed=str(elapsed),relative=str(diff),match=str(match),prefix=str(len(prefix)))
    out=path(name,row)
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix(".part")
    save_file(data,str(tmp),metadata=details)
    tmp.replace(out)
    check,_=read(name,row,prefix,doc)
    require(all(torch.equal(data[k],v) for k,v in check.items()),"serialization")
    print(now(),name,row["id"],"committed",round(elapsed,1),"s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--blocks",type=int,nargs="+",choices=BLOCKS,default=[0])
    parser.add_argument("--limit",type=int,default=26)
    args=parser.parse_args()
    name=args.model
    docs=[r for r in subjects(args.blocks) if not path(name,r).is_file()]
    version=signature()
    torch.set_num_interop_threads(1)
    count=0
    if docs:
        enough()
        tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
        model=stream_layers.load(local_model(name))
        for row in docs[:args.limit]:
            if (ROOT/"PAUSE_CPU").exists():break
            require(signature()==version,"source changed")
            build(name,model,tok,row)
            count+=1
    print(now(),name,"new documents",count,flush=True)

