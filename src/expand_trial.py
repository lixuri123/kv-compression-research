"""First four fresh development blocks. No access to confirmation or validation data."""
import argparse
from pathlib import Path
import hashlib
import json
import time

import torch
import numpy as np

import grade
import fit_trial
import fit_bank as bank
import expand_methods as config
import expand_diag
from packed import ROOT,template,pack_context,pack_ids
from cpu_prefix import now,enough
from cpu_decode import CPUDecode,generate
from precision_cpu import check_full
from pilot_report import put
from devpanel import sample

OUT=ROOT/"results"/"expand_cpu"
BLOCKS=(5,6,7,8)
MODELS=bank.bank.MODELS
ARMS=config.ARMS


def subjects(blocks=BLOCKS):
    if not blocks or len(set(blocks))!=len(blocks) or set(blocks)-set(BLOCKS):
        raise ValueError("development blocks 5 to 8 only")
    data=[row for i in blocks for row in sample(i+1,i).values()]
    if not (len({r["id"] for r in data})==len(data)==len(blocks)*13 and
              all(r["split"]=="dev" and r["id"][-3:] in {"071","114","125","377"} for r in data)):
        raise ValueError("unexpected dev panel")
    return data


def version():
    h=hashlib.sha256(fit_trial.revision().encode())
    for nm in ("expand_trial","expand_methods","expand_diag","channel_codec","anchor_codec","codec",
               "devpanel","paired","grade","cpu_decode","precision_cpu","fit_methods","spherical"):
        h.update(Path(__file__).with_name(nm+".py").read_bytes())
    return h.hexdigest()


def freeze():
    examples=subjects()
    policy=dict(blocks=BLOCKS,models=MODELS,ids=[r["id"] for r in examples],
              input_sha=hashlib.sha256(json.dumps(examples,sort_keys=True).encode()).hexdigest(),
              arms=ARMS,primaries=config.PRIMARY,calibration_controls=config.FORECAST,
              phase="expand-dev",code=version(),bank=bank.signature(),teacher=config.MAX_STEPS,
              expected=len(MODELS)*len(ARMS)*len(examples))
    raw=json.dumps(policy,sort_keys=True,indent=2)+"\n"
    for part in ("raw","masks"):(OUT/part).mkdir(exist_ok=True,parents=True)
    f=OUT/"protocol.json"
    if not f.exists():
        with f.open("x") as fp:fp.write(raw)
    if f.read_text()!=raw:raise RuntimeError("expansion changed")
    return policy


def dest(name,row,sub="raw"):
    if name not in MODELS or row["split"]!="dev" or row["id"][-3:] not in {"071","114","125","377"}:
        raise ValueError("unregistered subject")
    return OUT/sub/(name+"_"+row["id"]+(".jsonl" if sub=="raw" else ".npz"))


@torch.inference_mode()
def run(name,model,tok,row,init):
    enough()
    started=time.monotonic()
    if init["code"]!=version() or row["id"] not in init["ids"]:raise RuntimeError("different inputs")
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    x,meta=bank.read(name,row,prefix,doc)
    print(now(),name,row["id"],"construct",flush=True)
    states,summary,masks=config.prepare(x)
    prepared=time.monotonic()
    # The full question and generation prefix only enter after the bytes are final.
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    ref=check_full(model,states[0],q)
    engine=CPUDecode(states,len(q)+row["max_new"])
    print(now(),name,row["id"],"free",round(time.monotonic()-started,1),flush=True)
    answers,gap=generate(model,tok,engine,q,row["max_new"],verify=ref)
    del engine
    generated=time.monotonic()
    rows=[]
    for z,(text,ids,stopped) in zip(summary,answers,strict=True):
        rows.append(dict(**z,model=name,split="dev",task=row["task"],id=row["id"],n=len(prefix)+len(doc),
                        version=init["code"],source=meta["digest"],gap=gap,pred=text,tokens=ids,
                        stopped=stopped,score=grade.score(row,text)))
    print(now(),name,row["id"],"diagnostics",round(generated-started,2),flush=True)
    diag=expand_diag.diagnostics(model,x,states,masks,q,rows[0]["tokens"])
    end=time.monotonic()
    extra=dest(name,row,"masks")
    with extra.with_suffix(".part").open("wb") as f:
        np.savez(f,**diag,labels=np.asarray(ARMS[1:]),masks=masks,context=rows[0]["n"],q_length=len(q),
                 source=np.asarray(json.dumps(meta)),elapsed=np.array([prepared-started,generated-prepared,end-generated]))
    extra.with_suffix(".part").replace(extra)
    put(dest(name,row),"".join(json.dumps(v,ensure_ascii=False,allow_nan=False)+"\n" for v in rows))
    print(now(),name,row["id"],"saved",round(end-started,2),len(rows),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("name",choices=MODELS)
    ap.add_argument("--blocks",nargs="+",choices=BLOCKS,type=int,default=BLOCKS)
    ap.add_argument("--limit",type=int,default=52)
    ap.add_argument("--wait",type=int,default=0)
    args=ap.parse_args()
    init=freeze()
    name=args.name
    data=subjects(args.blocks)
    model=None
    count=0
    for row in data:
        if (ROOT/"PAUSE_CPU").exists() or count>=args.limit:break
        if dest(name,row).exists():continue
        start=time.monotonic()
        while not bank.path(name,row).exists():
            if (ROOT/"PAUSE_CPU").exists():return
            if time.monotonic()-start>=args.wait:break
            time.sleep(10)
        if not bank.path(name,row).exists():continue
        if model is None:model,tok=bank.bank.load(name)
        run(name,model,tok,row,init)
        count+=1
    print(now(),name,"added",count,"complete documents",flush=True)


if __name__=="__main__":main()
