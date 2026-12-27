"""Value-trajectory diagnosis only. Target and sham interventions are not deployable."""
import argparse
import time
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from devpanel import ROOT,sample
from cpu_prefix import now,enough
from cpu_decode import CPUDecode
from packed import template,pack_context,pack_ids
from audit_masks import require
from pilot_report import put
from needle_audit import locate
from grade import score
import cpu_replay_bank as bank
import relay_masks as design

OUT=ROOT/"results"/"relay_cpu"
PANELS={0:("327","anchors"),2:("012","anchor_repeat")}
PRIMARY=("record","rest","match_in","sham_in","match_out","sham_out")
METRICS=("nll","kl","top","margin")
MODELS=bank.MODELS


def subjects(blocks):
    require(len(blocks)==len(set(blocks)) and blocks and set(blocks)<=set(PANELS),"registered subjects")
    rows=[r for i in blocks for k,r in sample(i+1,i).items() if k.startswith("niah_")]
    require(len(rows)==8*len(blocks) and all(r["split"]=="dev" for r in rows),"unexpected set")
    return rows


def freeze():
    examples=subjects(list(PANELS))
    code=hashlib.sha256(bank.revision().encode())
    for k in ("relay_masks","relay_trial","anchor_codec","precision_stress","cpu_decode",
              "vector_codec","codec","candidates","needle_audit","grade"):
        code.update(Path(__file__).with_name(k+".py").read_bytes())
    init=dict(mode="oracle-diagnostic-only",ids=[r["id"] for r in examples],panels=PANELS,models=MODELS,
          sha=code.hexdigest(),input=hashlib.sha256(json.dumps(examples,sort_keys=True).encode()).hexdigest(),
          radius=design.RADIUS,arms=design.ARMS,primary=PRIMARY,metrics=METRICS,
          expected=len(examples)*len(MODELS)*len(design.ARMS))
    f=OUT/"protocol.json"
    for directory in ("raw","masks"):(OUT/directory).mkdir(parents=True,exist_ok=True)
    payload=json.dumps(init,indent=2,sort_keys=True)+"\n"
    if not f.exists():
        with f.open("x") as fh:fh.write(payload)
    require(f.read_text()==payload,"diagnostic protocol changed")
    return init


def dest(name,row,folder="raw"):
    require(name in MODELS and row["id"].startswith("niah_") and row["split"]=="dev" and
            row["id"][-3:] in [s[0] for s in PANELS.values()],"unregistered diagnostic")
    return OUT/folder/(name+"_"+row["id"]+(".json" if folder=="raw" else ".npz"))


def origin(name,row):
    group=next(s[1] for s in PANELS.values() if s[0]==row["id"][-3:])
    return ROOT/"results"/group/"raw"/(name+"_"+row["id"]+".jsonl")


def targets(tok,seq,pred,labels):
    """Use the actual generated IDs. Never re-encode the teacher continuation."""
    def text(ids):
        return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    require(text(seq)==pred and pred and labels,"bad trajectory")
    prev="";spans=[]
    for i in range(len(seq)):
        part=text(seq[:i+1])
        require(part.startswith(prev) and pred.startswith(part),"tokenization not monotone")
        spans.append((len(prev),len(part)))
        prev=part
    cn=np.zeros(len(seq),dtype=np.int16)
    for j,s in enumerate(labels,1):
        start=pred.lower().find(s.lower())
        if start<0:continue
        end=start+len(s)
        ix=[i for i,(a,b) in enumerate(spans) if b>a and b>start and a<end]
        require(ix and not cn[ix].any() and s.lower() in text(seq[ix[0]:ix[-1]+1]).lower(),"ambiguous target")
        cn[ix]=j
    return cn


def build(name,row,tok):
    org=origin(name,row)
    old={z["label"]:z for z in map(json.loads,org.read_text().splitlines())}
    first,second=old["128.same"],old["128.both4"]
    full=old["full"]
    prefix,suffix=template(tok)
    ctx=pack_context(row["context"],tok,prefix)
    x,meta=bank.read(name,row,prefix,ctx)
    n,off,_,found=locate(row,name)
    require(n==len(prefix)+len(ctx) and off==len(prefix),"token offsets")
    for z in (full,first,second):
        require((z["id"],z["model"],z["split"],z["digest"],z["n"])==
                (row["id"],name,"dev",meta["digest"],n) and z["score"]==score(row,z["pred"]),"origin")
    states,masks,info=design.prepare(x,found)
    require((info["sha_first"],info["sha_second"])==(first["sha"],second["sha"]),"reference byte hash")
    ids=full["tokens"]
    labels=targets(tok,ids,full["pred"],row["answers"])
    prompt=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    info.update(source=hashlib.sha256(org.read_bytes()).hexdigest(),ref=meta["digest"],
           historical=[z["score"] for z in (full,first,second)],lengths=[len(prompt),len(ids)],
           labels=len(row["answers"]))
    return states,masks,ids,labels,prompt,info


@torch.inference_mode()
def diagnostic(model,states,prompt,ids,labels,chunk=3):
    # Only process the prefix until the last relevant output, and compute the
    # vocabulary projection only at targets, plus the first step as a control.
    points=np.unique(np.r_[0,np.where(labels>0)[0]]).astype(np.int64)
    length=int(points[-1])+1
    engine=CPUDecode(states,len(prompt)+length)
    q=torch.tensor([prompt+ids[:length-1]]).expand(len(states),-1)
    z=engine.forward(model,q,last_states=length).index_select(1,torch.from_numpy(points))
    pieces=[]
    for i in range(0,len(points),chunk):
        s=z[:,i:i+chunk]
        logp=model.lm_head(s).float().log_softmax(-1)
        index=torch.tensor([ids[int(j)] for j in points[i:i+chunk]])[None,:,None].expand(len(states),-1,1)
        nll=-logp.gather(2,index).squeeze(2)
        kl=(logp[:1].exp()*(logp[:1]-logp)).sum(-1)
        top=(logp.argmax(-1)==index[...,0]).float()
        logp.scatter_(2,index,-torch.inf)
        margin=-nll-logp.max(-1).values
        pieces.append(torch.stack((nll,kl,top,margin),-1))
    d=torch.cat(pieces,dim=1)
    require(torch.isfinite(d).all() and d[:,:,1].min()>=-1.e-4 and d[0,:,1].abs().max()<1.e-6,"probability")
    return d.numpy(),points


def run(model,tok,name,row,init):
    enough()
    start=time.monotonic()
    print(now(),name,row["id"],"interventions",flush=True)
    states,masks,ids,labels,prompt,info=build(name,row,tok)
    print(now(),name,row["id"],"margin",int((labels>0).sum()),round(time.monotonic()-start,1),flush=True)
    y,ix=diagnostic(model,states,prompt,ids,labels)
    target=dest(name,row,"masks")
    part=target.with_suffix(".part")
    with part.open("wb") as f:np.savez(f,masks=masks,indices=ix,values=y,labels=labels,ids=np.array(ids))
    part.replace(target)
    info.update(sha=init["sha"],id=row["id"],model=name,split=row["split"],wall=time.monotonic()-start,
                filehash=hashlib.sha256(target.read_bytes()).hexdigest())
    put(dest(name,row),json.dumps(info,allow_nan=False,indent=2)+"\n")
    print(now(),name,row["id"],"saved",round(info["wall"],1),"s",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=MODELS)
    ap.add_argument("--blocks",nargs="+",type=int,choices=PANELS,default=list(PANELS))
    args=ap.parse_args()
    model=None
    init=freeze()
    added=0
    for row in subjects(args.blocks):
        if (ROOT/"PAUSE_CPU").exists():break
        if dest(args.model,row).exists() or not origin(args.model,row).exists():continue
        if model is None:model,tok=bank.load(args.model)
        require(init["sha"]==freeze()["sha"],"protocol changed")
        run(model,tok,args.model,row,init)
        added+=1
    print(now(),args.model,"added",added,flush=True)

