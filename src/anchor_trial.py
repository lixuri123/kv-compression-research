"""How much should a compact cache spend on its protected rows? CPU pilot, dev only."""
from dataclasses import dataclass,asdict
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
from cpu_prefix import cases,enough,now
import cpu_replay_bank as bank
from precision_stress import cap
from precision_cpu import check_full
from packed import ROOT,pack_context,pack_ids,template
from anchor_codec import Layout,Image,encode
from cpu_decode import Store,CPUDecode,generate
from pilot_report import put
import grade

OUT=ROOT/"results"/"anchors"
MODELS=bank.MODELS
BUDGET=(64,128)


@dataclass(frozen=True)
class Arm:
    name:str
    policy:Layout
    fit:str="ls"
    restrict:bool=False


ARMS=(
    Arm("exact22",Layout(16,16)),Arm("exact32",Layout(16,16,3,2)),
    Arm("bare",Layout(16,0)),Arm("lean",Layout(4,0)),
    Arm("tail4",Layout(16,4)),Arm("same",Layout(),restrict=True),
    Arm("both4",Layout()),Arm("both2",Layout(2,2)),
    Arm("key3",Layout(4,4,3,2)),Arm("norm",Layout(),fit="norm"),
    Arm("dual",Layout(),fit="dual"),
)
LABELS=["full"]+[str(b)+"."+a.name for b in BUDGET for a in ARMS]
PRIMARY=("both4","exact22")


def revision():
    sig=hashlib.sha256(bank.revision().encode())
    for key in ("anchor_trial","anchor_codec","vector_codec","codec","precision_stress",
                "precision_cpu","cpu_decode","grade","candidates"):
        sig.update(Path(__file__).with_name(key+".py").read_bytes())
    return sig.hexdigest()


def subjects():
    return cases(0)


def freeze():
    spec=dict(names=list(MODELS),rows=[r["id"] for r in subjects()],arms=[asdict(a) for a in ARMS],
               budgets=list(BUDGET),primary=list(PRIMARY),bank=bank.revision(),version=revision(),
               count=len(MODELS)*len(subjects())*len(LABELS))
    for sub in ("raw","mask"):(OUT/sub).mkdir(exist_ok=True,parents=True)
    file=OUT/"design.json"
    obj=json.dumps(spec,sort_keys=True,indent=2)+"\n"
    if not file.exists():
        with file.open("x") as f:f.write(obj)
    if file.read_text()!=obj:raise ValueError("change to pilot")
    return spec


def dest(model,row,ext="raw"):
    return OUT/ext/(model+"_"+row["id"]+(".jsonl" if ext=="raw" else ".npz"))


def stores(x):
    score=x["kvzip"];src=x["rows"]
    l,h,n=score.shape
    total=l*h*n*512
    dense=Store(src[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)
    states=[dense]
    data=[dict(label="full",slots=l*h*n,size=total,limit=total,sha="",fixed=0)]
    masks=[]
    for f in BUDGET:
        budget=cap(n,l*h,f)
        sizes=ARMS[0].policy.slots(score.shape,budget)
        same={}
        for j,a in enumerate(ARMS):
            tag=str(f)+"."+a.name
            image,mask=encode(src,score,a.policy,budget,a.fit,sizes if a.restrict else None)
            raw=image.serialize()
            recovered=Image.parse(raw)
            if recovered.fields!=a.policy or recovered.serialize()!=raw:raise ValueError("changed image")
            matched=mask.sum().item()
            if matched not in same:same[matched]=mask
            if not torch.equal(mask,same[matched]):raise ValueError("matched masks disagree")
            masks.append(np.packbits(mask.numpy(),axis=-1,bitorder="little"))
            y,counts=recovered.rows()
            if (not torch.equal(counts,mask.sum(-1)+a.policy.tail)
                or len(y)!=int(counts.sum()) or not torch.isfinite(y).all()):
                raise ValueError("rows")
            states.append(Store(y,counts,n+a.policy.tail))
            data.append(dict(label=tag,size=len(raw),slots=len(y),limit=budget,fixed=a.policy.overhead(l*h),
                             sha=hashlib.sha256(raw).hexdigest()))
    return states,data,np.stack(masks)


@torch.inference_mode()
def run(name,model,tok,row,version):
    enough()
    start=time.monotonic()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    x,meta=bank.read(name,row,prefix,doc)
    print(now(),name,row["id"],"source",flush=True)
    states,info,masks=stores(x)
    del x
    # Only now is the real task question read.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    ref=check_full(model,states[0],q)
    state=CPUDecode(states,len(q)+row["max_new"])
    del states
    print(now(),name,row["id"],"decode",round(time.monotonic()-start,2),flush=True)
    responses,diff=generate(model,tok,state,q,row["max_new"],verify=ref)
    records=[]
    for z,(pred,ids,stop) in zip(info,responses,strict=True):
        records.append(dict(**z,id=row["id"],model=name,version=version,digest=meta["digest"],split=row["split"],
                           task=row["task"],n=len(prefix)+len(doc),pred=pred,tokens=ids,stopped=stop,
                           gap=diff,score=grade.score(row,pred),wall=time.monotonic()-start))
    archive=dest(name,row,"mask")
    with archive.with_suffix(".tmp").open("wb") as f:np.savez(f,masks=masks,n=records[0]["n"],labels=np.array(LABELS[1:]))
    archive.with_suffix(".tmp").replace(archive)
    put(dest(name,row),"".join(json.dumps(o,allow_nan=False)+"\n" for o in records))
    print(now(),name,row["id"],"saved",round(time.monotonic()-start,2),[round(i["score"],2) for i in records],flush=True)


def main():
    cmd=argparse.ArgumentParser()
    cmd.add_argument("model",choices=MODELS)
    cmd.add_argument("--limit",type=int,default=13)
    args=cmd.parse_args()
    init=freeze();name=args.model
    pending=[row for row in subjects() if not dest(name,row).exists()][:args.limit]
    if not pending:return
    if not all(bank.path(name,r).is_file() for r in pending):raise RuntimeError("missing CPU contexts")
    model,tok=bank.load(name)
    for row in pending:
        if (ROOT/"PAUSE_CPU").exists():return
        if revision()!=init["version"]:raise RuntimeError("modified study")
        run(name,model,tok,row,init["version"])


if __name__=="__main__":main()
