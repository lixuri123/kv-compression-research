"""Readout-free test of V neighbourhood selection on an unchanged 128x cache."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from cpu_decode import CPUDecode
from cpu_prefix import enough, now
from cpu_replay_bank import load
from frequency_bank import OUT as FREQ, MODELS, atomic, dump, sha, cases, read
import frequency_geometry as geometry
from frequency_readout import ordinary
from frequency_report import require
import frequency_trial as trial
import frequency_transfer as other
from packed import stop_tokens

ROOT = geometry.DEST/"decode"
RAW = ROOT/"raw"
STOP = (ROOT/"PAUSE", FREQ/"attention"/"PAUSE", FREQ/"PAUSE")


def screen():
    data=json.loads((geometry.DEST/"stats.json").read_text())
    chosen=[]
    for rule in geometry.METHODS:
        test={(r["model"],r["split"]):r for r in data if r["method"]==rule}
        ok=all(test[name,split]["n"]==n and test[name,split]["passed"]>=n*.75
               for name in MODELS for split,n in (("first",4),("rest",8)))
        if ok:
            chosen.append(rule)
    require(len(chosen)>0,"no rule qualified")
    return chosen


def protocol():
    qualifying=screen()
    arms=["base"]+[k+str(r) for r in (4,2,8) for k in (*qualifying,"random","global")]
    files=("frequency_geo_decode","frequency_geometry","frequency_transfer",
           "frequency_readout","grade","strict_readout")
    return dict(models=list(MODELS),cases=[r["id"] for r in cases()],transfer=list(other.DOCS),
                source={k:sha(Path(__file__).with_name(k+".py").read_bytes()) for k in files},
                study=sha((FREQ/"protocol.json").read_bytes()),
                screen=sha((geometry.DEST/"stats.json").read_bytes()), methods=qualifying,arms=arms,
                primary=qualifying[0]+"4 versus random4, global4 and base",
                rule="ordinary history, all queries, per-head 15 percent of rows if >=16, exact inputs, no dictionary",
                seed="geo1 plus model and document id; control rows sampled once per head for all scales")


def freeze():
    raw=dump(protocol())
    RAW.mkdir(parents=True,exist_ok=True)
    file=ROOT/"protocol.json"
    if file.exists():
        require(file.read_text()==raw,"geometry trial changed")
    else:
        atomic(file,raw)
    print(now(),"frozen",sha(raw.encode()),flush=True)


def select(state, methods, seed):
    # Model only. The seed affects the shuffled control, not either geometry rule.
    generator=torch.Generator().manual_seed(seed)
    selections=[]
    for v in ordinary(state):
        scores=geometry.scores(v)
        sel={k:scores[k] for k in methods}
        n=int(sel[methods[0]].sum())
        require(all(int(a.sum())==n for a in sel.values()), "unequal budget")
        idx=torch.randperm(len(v), generator=generator)[:n]
        sel["random"]=torch.zeros(len(v),dtype=torch.bool).scatter_(0,idx,True)
        sel["global"]=torch.ones(len(v),dtype=torch.bool)
        sel["base"]=torch.zeros(len(v),dtype=torch.bool)
        selections.append(sel)
    return selections


def mask_info(selections):
    data={k:torch.cat([s[k] for s in selections]) for k in selections[0]}
    return dict(counts={k:int(m.sum()) for k,m in data.items()},
                digests={k:sha(m.numpy().tobytes()) for k,m in data.items()})


class Read:
    """Add log multipliers only to selected positions. Never alter K, V or output logits."""
    def __init__(self,bucket,layer,heads,arms,selections):
        self.b=bucket
        self.log=torch.zeros((len(bucket.index),1,bucket.k.shape[1]))
        for j,idx in enumerate(bucket.index.tolist()):
            tag=arms[idx//heads]
            if tag=="base":
                continue
            flags=selections[layer*heads+idx%heads][tag[:-1]]
            end=int(bucket.base[j])-8
            require(end-4==len(flags),"offset error")
            self.log[j,0,4:end]=flags*math.log(int(tag[-1]))

    def apply(self,q,k,v,step,dest):
        b=self.b
        width=b.longest+int(step[-1])+1
        where=b.base[:,None]+step[None,:]
        b.k[b.offset,where]=k.index_select(0,b.index)
        b.v[b.offset,where]=v.index_select(0,b.index)
        query=q.index_select(0,b.index)
        a=torch.bmm(query.flatten(1,2),b.k[:,:width].transpose(1,2))*(1/math.sqrt(q.shape[-1]))
        a+=self.log[:,:,:width]
        allowed=b.arange[None,None,:width]<=where[:,:,None]
        a.view(len(where),-1,len(step),width).masked_fill_(~allowed[:,None],-torch.inf)
        out=torch.bmm(a.softmax(-1),b.v[:,:width])
        dest.index_copy_(0,b.index,out.view_as(query))


def prepare(state,arms,selections,room):
    pack=CPUDecode([state]*len(arms),room)
    pack.layers=[[Read(b,i,pack.h,arms,selections) for b in group] for i,group in enumerate(pack.layers)]
    return pack


def inputs(name,tok,doc):
    if doc in other.DOCS:
        state,meta,q,row=other.load_transfer(name,doc,tok)
        return state,meta,q,int(row["max_new"])
    row=next(r for r in cases() if r["id"]==doc)
    x,_,_,suffix=read(name,doc,row["context"],tok)
    states,sizes,_=trial.prepare(x)
    meta=sizes["128.peak"]
    ref=json.loads((trial.RAW/f"{name}_{doc}.json").read_text())
    require(ref["sizes"]["128.peak"]==meta,"different cache")
    _,q=trial.prompts(tok,row,suffix)
    return states[trial.ARMS.index("128.peak")],meta,q,trial.MAX_NEW


def decode(model,tok,state,arms,selection,q,limit):
    ref=CPUDecode([state],len(q)).forward(model,torch.tensor([q]))[0]
    pk=prepare(state,arms,selection,len(q)+limit)
    cur=torch.tensor([q]*len(arms))
    ends=stop_tokens(model,tok)
    stop=torch.tensor(ends)
    done=torch.zeros(len(arms),dtype=torch.bool)
    tokens=[]
    for i in range(limit):
        logits=pk.forward(model,cur)
        require(bool(logits.isfinite().all()), "nonfinite logits")
        if not i:
            gap=float((ref-logits[0]).abs().max())
            require(gap<=.002 and ref.argmax()==logits[0].argmax(),"base mismatch")
        cur=logits.argmax(1,keepdim=True)
        tokens.append(cur)
        done|=(cur==stop).any(1)
        if done.all():
            break
    out={}
    for a,ids in zip(arms,torch.cat(tokens,dim=1).tolist(),strict=True):
        ids=ids[:next((j+1 for j,x in enumerate(ids) if x in ends),len(ids))]
        out[a]=dict(tokens=ids,stopped=ids[-1] in ends,
                    text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
    return out,gap


@torch.inference_mode()
def run(name,tok,model,doc,plan,version):
    enough()
    start=time.monotonic()
    print(now(),name,doc,"loading",flush=True)
    state,meta,q,limit=inputs(name,tok,doc)
    require(0<meta["payload"]<=meta["limit"],"invalid bytes")
    seed=int(sha(("geo1/"+name+"/"+doc).encode())[:14],16)
    t=time.monotonic()
    selected=select(state,plan["methods"],seed)
    timing=time.monotonic()-t
    info=mask_info(selected)
    print(now(),name,doc,"ready",round(timing,2),info["counts"],flush=True)
    outputs,gap=decode(model,tok,state,plan["arms"],selected,q,limit)
    rec=dict(id=doc,model=name,cache=meta,cap=limit,version=version,seed=seed,
             mask=info,select_s=timing,replay_gap=gap,lists=outputs,seconds=time.monotonic()-start)
    atomic(RAW/f"{name}_{doc}.json",dump(rec))
    print(now(),name,doc,"saved",round(rec["seconds"],2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=["freeze",*MODELS])
    name=p.parse_args().job
    if name=="freeze":
        return freeze()
    with (ROOT/(name+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raw=(ROOT/"protocol.json").read_text()
        plan=protocol()
        require(raw==dump(plan),"different design")
        model=None
        for doc in plan["cases"]+plan["transfer"]:
            if any(path.exists() for path in STOP):
                return
            if (RAW/f"{name}_{doc}.json").exists():
                continue
            if model is None:
                model,tok=load(name)
            run(name,tok,model,doc,plan,sha(raw.encode()))


if __name__=="__main__":
    main()
