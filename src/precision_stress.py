"""Counterfactual precision split under identical locations and strict history bytes."""
import argparse
from datetime import datetime
from pathlib import Path
import hashlib
import time
import json

import numpy as np
import torch

import codec
import cpu_decode
from cpu_decode import Store
from cpu_prefix import now,enough,cases
import cpu_replay_bank as bank
from packed import ROOT,template,pack_ids,pack_context
from precision_cpu import check_full
from short_probe import bf_read,bf_bytes,COEFFICIENTS
from vector_codec import Encoder,VectorImage
from candidates import select
import head_precision as hp
import grade
import restore

OUT=ROOT/"results"/"stress"
FIXED=["bf16","rot44","rot33","v44","v33","v22","v32","v23"]
DYNAMIC=["learned","plain","shuffle","opposite"]
TARGETS=["full"]+["64."+v for v in FIXED+DYNAMIC+["reference"]]+["32."+v for v in ("rot44","v33","v32","learned")]
# Reference is a BF16 diagnostic with identical positions and extra bytes. Exclude from rankings.
MAIN="64.learned"


def revision():
    h=hashlib.sha256(bank.revision().encode())
    for name in ("precision_stress","cpu_decode","precision_cpu","short_probe","vector_codec","head_precision",
                 "grade","candidates","codec"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def seal(signature):
    subject_ids=[r["id"] for r in cases(0)]
    p=OUT/"pilot.json"
    data=dict(code=signature,bank=bank.revision(),ids=subject_ids,arms=TARGETS,models=list(bank.MODELS),
              primary=MAIN,against=["64.v32","64.v23","64.shuffle"],split="dev")
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("x") as f:json.dump(data,f,indent=2)
    if json.loads(p.read_text())!=data:raise ValueError("stress manifest changed")


def cap(n,lh,factor):
    return min(n*lh*512//factor,round(n/factor)*lh*512)


def encode_all(bankdata,probes):
    dense=bankdata["rows"]
    s=bankdata["kvzip"]
    l,h,n=s.shape
    lh=l*h
    stores={}
    stats={}
    trace={}
    def add(label,mask,factor,stream,decoded,swap=None):
        size=len(stream)
        raw,counts=decoded
        limit=cap(n,lh,factor)
        if raw.shape!=(int(mask.sum())+lh*8,2,128) or not torch.equal(mask.sum(-1)+8,counts):
            raise ValueError("size or head counts")
        if size>limit and not label.endswith(".reference"):raise ValueError("excessive payload")
        trace["mask_"+label]=np.packbits(mask.numpy(),axis=-1,bitorder="little")
        if swap is not None:trace["swap_"+label]=swap.cpu().numpy()
        stores[label]=Store(raw,counts,n+8)
        stats[label]=dict(arm=label,ratio=factor,payload=size,cap=limit,slots=len(raw),sha=hashlib.sha256(stream).hexdigest())
        return raw,counts
    def compressed(key,mask,factor,obj,swap=None):
        stream=obj.serialize()
        other=type(obj).parse(stream)
        if len(stream)!=obj.size or not all(torch.equal(a,b) for a,b in zip(obj.parts(),other.parts(),strict=True)):
            raise ValueError("decode mismatch")
        return add(key,mask,factor,stream,other.rows(),swap)
    stores["full"]=Store(dense[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)
    stats["full"]=dict(arm="full",ratio=1,payload=lh*n*512,cap=lh*n*512,slots=lh*n,sha="")
    for factor in (64,32):
        limit=cap(n,lh,factor)
        tag=str(factor)+"."
        if factor==64:
            k=(limit-64-4*lh)//512-lh*8
            mask=select(s,k)
            stream=bf_bytes(dense,mask,8)
            add(tag+"bf16",mask,factor,stream,bf_read(stream)[:2])
        for schema in (("rot44","rot33") if factor==64 else ("rot44",)):
            spec=COEFFICIENTS[schema]
            mask=select(s,spec.slots(n,l,h,8,limit)+lh*4)
            compressed(tag+schema,mask,factor,codec.encode(dense,mask,8,spec,limit))
        for b in ((4,3,2) if factor==64 else (3,)):
            enc=Encoder(dense,s,b,b,8,limit)
            compressed(f"{tag}v{b}{b}",enc.mask,factor,enc.image())
            del enc
        enc=Encoder(dense,s,3,2,8,limit)
        original=hp.selected(dense,enc.mask)
        if factor==64:
            stream=bf_bytes(dense,enc.mask,8)
            parsed=bf_read(stream)[:2]
            if not all(torch.equal(q,w) for q,w in zip(parsed,original)):raise ValueError("BF16 rows")
            add(tag+"reference",enc.mask,factor,stream,parsed)
        first=compressed(tag+"v32",enc.mask,factor,enc.image())
        b=enc.image(True)
        if factor==64:
            second=compressed(tag+"v23",enc.mask,factor,b)
        else:
            second=VectorImage.parse(b.serialize()).rows()
        views=(original,first,second)
        if factor==64:diagnostic=views
        sizes=(l,h)
        for method in (("learned","plain") if factor==64 else ("learned",)):
            cost=hp.source_read_risk(probes[method],views)
            trace["risk_"+tag+method]=cost.numpy()
            choice,shuffled=hp.orient(cost,sizes)
            compressed(tag+method,enc.mask,factor,enc.image(choice),choice)
            if method=="learned" and factor==64:
                compressed(tag+"shuffle",enc.mask,factor,enc.image(shuffled),shuffled)
                compressed(tag+"opposite",enc.mask,factor,enc.image(~choice),~choice)
        del enc
    if set(stores)!=set(TARGETS):raise ValueError("incomplete set")
    return [stores[k] for k in TARGETS],[stats[k] for k in TARGETS],trace,diagnostic


def dest(model,row,kind="raw"):
    if model not in bank.MODELS or row["split"]!="dev":raise ValueError("wrong set")
    return OUT/kind/(model+"_"+row["id"]+(".jsonl" if kind=="raw" else ".npz"))


@torch.inference_mode()
def run(name,model,tok,adapter,row,ver):
    enough()
    start=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    db,meta=bank.read(name,row,prefix,doc)
    control=[int(t) for t in meta["control"].split()]
    probes,drift=hp.calibration(model,adapter,db["rows"],control)
    print(now(),name,row["id"],"query match",drift,flush=True)
    stores,stats,trace,states=encode_all(db,probes)
    print(now(),name,row["id"],"encoded",len(stores),"after",round(time.monotonic()-start,1),flush=True)
    # After all bit decisions, read downstream question. No gold/prompt influence above.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    full=check_full(model,stores[0],q)
    pk=cpu_decode.CPUDecode(stores,len(q)+row["max_new"])
    del stores
    answers,gap=cpu_decode.generate(model,tok,pk,q,row["max_new"],verify=full)
    del pk
    # Downstream query traces are written only after all independent free generations.
    # Can the pre-question assignment predict which tradeoff works better on actual queries?
    future=hp.future(model,db["rows"],q)
    trace["future"]=hp.source_read_risk(future,states).numpy()
    elapsed=time.monotonic()-start
    raw=[]
    for (pred,ids,stop),s in zip(answers,stats,strict=True):
        raw.append(dict(**s,id=row["id"],model=name,task=row["task"],split="dev",revision=ver,
                        source=meta["digest"],n=n,score=grade.score(row,pred),pred=pred,tokens=ids,stopped=stop,
                        first_error=gap,restore_error=drift,seconds=elapsed))
    store=dest(name,row,"traces")
    with store.with_suffix(".part").open("wb") as f:
        np.savez(f,**trace,n=n,arms=np.asarray(TARGETS))
    store.with_suffix(".part").replace(store)
    path=dest(name,row)
    path.with_suffix(".part").write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in raw))
    path.with_suffix(".part").replace(path)
    print(now(),name,row["id"],"committed",round(elapsed,1),[round(x["score"],3) for x in raw],flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=bank.MODELS)
    cli.add_argument("--limit",type=int,default=13)
    cli.add_argument("--wait",type=int,default=4200)
    args=cli.parse_args()
    ver=revision()
    seal(ver)
    for sub in ("traces","raw"):(OUT/sub).mkdir(exist_ok=True,parents=True)
    subjects=[r for r in cases(0)[:args.limit] if not dest(args.model,r).exists()]
    print(now(),args.model,ver,"jobs",len(subjects),flush=True)
    if not subjects:return
    model,tok=bank.load(args.model)
    adapter=restore.prepare(model,args.model)
    model.requires_grad_(False)
    for row in subjects:
        if (ROOT/"PAUSE_CPU").exists():return
        t=time.monotonic()
        while not bank.path(args.model,row).is_file():
            if time.monotonic()-t>args.wait:raise TimeoutError(row["id"])
            if (ROOT/"PAUSE_CPU").exists():return
            time.sleep(10)
        if revision()!=ver:raise ValueError("changed code")
        run(args.model,model,tok,adapter,row,ver)


if __name__=="__main__":main()

