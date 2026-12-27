"""Free greedy decoding for a second CPU study, with identical generation on two models."""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import cpu_replay_bank as bank
import cpu_prefix
from cpu_prefix import now
import cpu_decode
from cpu_decode import Store
from packed import ROOT,template,pack_context,pack_ids
from precision_cpu import check_full
import codec
import grade
from short_probe import ARMS,choices,COEFFICIENTS,bf_bytes,bf_read

OUT=bank.AUDIT
ALL=["full"]+[a.label for a in ARMS]


def revision():
    h=hashlib.sha256(bank.revision().encode())
    for k in ("cpu_replay_eval","precision_cpu","cpu_decode","grade","short_probe","codec","candidates"):
        h.update(Path(__file__).with_name(k+".py").read_bytes())
    return h.hexdigest()


def construct(x,arms=ARMS):
    """Consume a pre-query bank. Do not use the original text in the decode store."""
    dense=x["rows"]
    l,h,n=dense.shape[:3]
    n-=8
    stores=[Store(dense[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n)]
    stats=[dict(arm="full",factor=1,key="full",schema="bf16",tail=0,cap=n*l*h*512,payload=n*l*h*512,
                slots=n*l*h,serialization_sha256="",pack_s=0.)]
    masks=[]
    for a,m,limit in choices(x,arms):
        start=time.perf_counter()
        if not m[...,:4].all():raise ValueError("sinks")
        source=dense if a.tail else dense[:,:,:n].contiguous()
        if a.schema=="bf16":
            data=bf_bytes(source,m,a.tail)
            rows,counts,at=bf_read(data)
            valid=torch.nn.functional.pad(m,(0,a.tail),value=True)
            if not torch.equal(rows,source[valid]):raise ValueError("BF16 round trip")
        else:
            image=codec.encode(source,m,a.tail,COEFFICIENTS[a.schema],limit)
            data=image.serialize()
            fresh=codec.Image.parse(data)
            if len(data)!=image.size or not all(torch.equal(b,c) for b,c in zip(
                    image.parts(),fresh.parts(),strict=True)):raise ValueError("packed roundtrip")
            rows,counts=fresh.rows()
            at=fresh.info()[0]+fresh.info()[3]
        count=int(m.sum())+l*h*a.tail
        if not (len(data)<=limit and at==n+a.tail and len(rows)==count and torch.equal(counts,m.sum(-1)+a.tail)):
            raise ValueError("inconsistent geometry")
        stores.append(Store(rows,counts,at))
        stats.append(dict(arm=a.label,**asdict(a),cap=limit,payload=len(data),slots=len(rows),
                          serialization_sha256=hashlib.sha256(data).hexdigest(),pack_s=time.perf_counter()-start))
        masks.append(np.packbits(m.numpy(),axis=-1,bitorder="little"))
    return stores,stats,np.stack(masks)


def artifact(name,row,suffix):
    if name not in bank.MODELS or row["split"]!="dev":raise ValueError("bad frame")
    sub="raw" if suffix=="jsonl" else "masks"
    return OUT/sub/(name+"_"+row["id"]+"."+suffix)


def seal_once(signature):
    p=OUT/"pilot.json"
    target=dict(algorithm=signature,bank=bank.revision(),subjects=[r["id"] for r in cpu_prefix.cases(0)],
                arms=ALL,models=list(bank.MODELS),version=1)
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open("x") as f:json.dump(target,f,indent=2)
    if json.loads(p.read_text())!=target:raise ValueError("changed CPU design")


@torch.inference_mode()
def run(name,row,model,tok,signature):
    cpu_prefix.enough()
    begin=time.perf_counter()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    x,meta=bank.read(name,row,prefix,doc)
    stores,stats,masks=construct(x)
    del x
    if [a["arm"] for a in stats]!=ALL:raise ValueError("unexpected actions")
    print(now(),name,row["id"],"stores",len(stores),"ready",round(time.perf_counter()-begin,2),flush=True)
    # All decisions and serialization finished before the question is appended.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    ref=check_full(model,stores[0],q)
    pk=cpu_decode.CPUDecode(stores,len(q)+row["max_new"])
    del stores
    outputs,gap=cpu_decode.generate(model,tok,pk,q,row["max_new"],verify=ref)
    elapsed=time.perf_counter()-begin
    records=[]
    for (pred,tokens,stopped),stat in zip(outputs,stats,strict=True):
        records.append(dict(id=row["id"],split=row["split"],task=row["task"],model=name,revision=signature,
                            n_ctx=n,pred=pred,tokens=tokens,stopped=stopped,score=grade.score(row,pred),
                            first_error=gap,duration_s=elapsed,source=meta["digest"],**stat))
    target=artifact(name,row,"npz")
    with target.with_suffix(".partial").open("wb") as f:
        np.savez(f,masks=masks,arms=np.asarray(ALL[1:]),n=n,metadata=np.asarray(json.dumps(meta)))
    target.with_suffix(".partial").replace(target)
    target=artifact(name,row,"jsonl")
    target.with_suffix(".partial").write_text("".join(json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n"
                                                        for r in records))
    target.with_suffix(".partial").replace(target)
    print(now(),name,row["id"],"committed",round(elapsed,1),"s",[round(r["score"],2) for r in records],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=bank.MODELS)
    parser.add_argument("--limit",type=int,default=13)
    parser.add_argument("--wait",type=int,default=3600)
    cli=parser.parse_args()
    for sub in ("raw","masks"):(OUT/sub).mkdir(exist_ok=True,parents=True)
    signature=revision()
    seal_once(signature)
    jobs=[r for r in cpu_prefix.cases(0)[:cli.limit] if not artifact(cli.model,r,"jsonl").exists()]
    print(now(),"start",cli.model,len(jobs),signature,flush=True)
    if not jobs:return
    model,tok=bank.load(cli.model)
    for row in jobs:
        if (ROOT/"PAUSE_CPU").exists():return
        print(now(),"acquiring",row["id"],flush=True)
        start=time.monotonic()
        while not bank.path(cli.model,row).is_file():
            if time.monotonic()-start>=cli.wait:raise TimeoutError(row["id"])
            if (ROOT/"PAUSE_CPU").exists():return
            time.sleep(12)
        if revision()!=signature:raise ValueError("changed CPU code")
        run(cli.model,row,model,tok,signature)


if __name__=="__main__":main()

