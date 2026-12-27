"""Independent CPU diagnostic for the answer-history experiment. No GPU artifacts."""
import argparse
import math
import json
from pathlib import Path
import time
from dataclasses import asdict
import hashlib
import torch
import numpy as np
import grade
import cpu_replay_bank as bank
from cpu_prefix import now,enough
from cpu_decode import Store,CPUDecode
from packed import ROOT,pack_context,pack_ids,template,stop_tokens
from precision_cpu import check_full
from mass_plan import ARMS,FREE,TRACE,MODELS,BUDGETS,subjects,label
from mass_ops import adjust,repeat_penalty
from scoring import selection,encode_mask
from pilot_report import put

OUT=ROOT/"results"/"cpu_mass"


def revision():
    h=hashlib.sha256(bank.revision().encode())
    for name in ("cpu_mass","mass_plan","mass_ops","cpu_decode","precision_cpu","scoring","grade"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def dest(model,row):
    return OUT/"raw"/(label(model,row)+".jsonl")


def experimental_order():
    # 057 was absent from the earlier replay. Compute only this one extra
    # prefill, then consume ongoing independent replication archives.
    rows=subjects()
    return sorted(rows,key=lambda r:["327","057","012","379","140"].index(r["id"][-3:]))


def freeze():
    spec=dict(revision=revision(),models=list(MODELS),rows=[r["id"] for r in experimental_order()],
              arms=[asdict(a) for a in ARMS],free=FREE,trace=TRACE,bank=bank.revision())
    raw=json.dumps(spec,sort_keys=True,indent=2)+"\n"
    (OUT/"raw").mkdir(parents=True,exist_ok=True)
    (OUT/"traces").mkdir(exist_ok=True)
    lock=OUT/"protocol.json"
    if not lock.exists():
        with lock.open("x") as f:f.write(raw)
    if raw!=lock.read_text():raise RuntimeError("registered arms changed")
    return spec


class BiasRead:
    """Dense tail log biases after question prefill. GPU uses a probability correction."""
    def __init__(self,bucket,cut,heads,factors,layer,observations,checks):
        self.b=bucket
        self.cut=cut
        self.factors=factors[bucket.index//heads]
        self.log=self.factors.log()
        self.layer=layer
        self.obs=observations
        self.checks=checks

    def apply(self,q,k,v,step,dest):
        b=self.b
        if int(step[0])<self.cut:
            if int(step[-1])>=self.cut:raise ValueError("prefill crosses boundary")
            return b.apply(q,k,v,step,dest)
        if len(step)!=1:raise ValueError("single generated position only")
        at=int(step[0])
        size=b.longest+at+1
        newest=b.base+at
        b.k[b.offset.flatten(),newest]=k[b.index,0]
        b.v[b.offset.flatten(),newest]=v[b.index,0]
        qt=q[b.index,:,0]
        dot=torch.bmm(qt,b.k[:,:size].transpose(1,2))*(1/math.sqrt(q.shape[-1]))
        rel=b.arange[None,:size]-b.base[:,None]
        dot.masked_fill_((rel>at)[:,None],-torch.inf)
        idx=(rel>=self.cut).long()
        bias=self.log.gather(1,idx).masked_fill_(rel<0,0)
        biased=dot+bias[:,None]
        probs=biased.softmax(-1)
        value=b.v[:,:size]
        ans=torch.bmm(probs,value)
        dest[b.index,:,0]=ans
        # Only the unchanged Full and two matched teacher traces are used in reporting.
        bykey=probs.mean(1)
        question=((rel>=0)&(rel<self.cut))
        answer=(rel>=self.cut)
        self.obs[self.layer,b.index]=torch.stack(((bykey*question).sum(1),(bykey*answer).sum(1)),1)
        if at==self.cut:
            where=b.base[:,None]+b.arange[None,:at+1]
            orig=torch.bmm(dot.softmax(-1),value)
            amp=torch.cat((self.factors[:,:1].expand(-1,self.cut),self.factors[:,1:]),1)
            other,raw=adjust(qt,b.k[b.offset,where],b.v[b.offset,where],
                         orig,dot.logsumexp(-1),amp,self.cut)
            err=float(((ans-other).abs().amax(-1)/ans.abs().amax(-1).clamp_min(1)).max())
            same=(self.factors==1).all(-1)
            direct=self.obs[self.layer,b.index[same]]
            mass=float((raw[same].mean(1)-direct).abs().max()) if same.any() else 0.
            if not (torch.equal(orig[same],ans[same]) and err<2e-5 and mass<2e-5):
                raise ArithmeticError(("dense correction",err,mass,self.layer))
            self.checks.append((len(b.index),err,mass))


def instrument(state,cut,arms=ARMS):
    obs=torch.full((state.l,state.n*state.h,2),torch.nan)
    checks=[]
    factors=torch.tensor([[a.question,a.answer] for a in arms])
    if len(arms)!=state.n or (factors<=0).any():raise ValueError("bad factors")
    for i,buckets in enumerate(state.layers):
        state.layers[i]=[BiasRead(b,cut,state.h,factors,i,obs,checks) for b in buckets]
    return obs,checks


def make_stores(x):
    scores=x["kvzip"]
    l,h,n=scores.shape
    masks=[torch.nn.functional.pad(torch.ones_like(scores,dtype=torch.bool),(0,8),value=False)]
    for r in BUDGETS[1:]:
        use=selection(scores,"restore",n,r,8)
        masks.append(torch.nn.functional.pad(use,(0,8),value=True))
    byratio={}
    for m,r in zip(masks,BUDGETS):
        if m.sum()!=l*h*round(n*r):raise ValueError("bad retention")
        byratio[r]=Store(x["rows"][m],m.sum(-1,dtype=torch.int32),n+8*int(r<1))
    return [byratio[a.keep] for a in ARMS],encode_mask(torch.stack(masks))


def teacher(logits,ids,prior):
    y=logits[TRACE].log_softmax(-1)
    p=y.exp()
    n=ids[0]
    kl=(p[0]*(y[0]-y)).sum(-1)
    history=torch.zeros(len(TRACE))
    if prior is not None:history=p[:,prior[0].unique()].sum(-1)
    return torch.stack((y[:,n],kl,history),-1)


@torch.inference_mode()
def emit(model,tok,state,q,limit,reference):
    obs,checks=instrument(state,len(q))
    inp=torch.tensor([q]).expand(len(ARMS),-1)
    stop=torch.tensor(stop_tokens(model,tok))
    scales=torch.tensor([a.penalty for a in ARMS])[:,None]
    done=torch.zeros(len(ARMS),dtype=torch.bool)
    stack=[];prior=None;prob=[];attention=[]
    for i in range(limit):
        y=state.forward(model,inp)
        if i==0:
            gap=float((y[0]-reference).abs().max())
            if gap>=.002 or reference.argmax()!=y[0].argmax():raise ValueError("HF first token")
            for r in BUDGETS:
                group=y[[j for j,a in enumerate(ARMS) if a.keep==r]]
                if (group-group[:1]).abs().max()>.002 or group.argmax(1).unique().numel()!=1:
                    raise ArithmeticError("action before answer")
        else:
            if not obs.isfinite().all():raise ValueError("missing readout")
            attention.append(obs.view(state.l,state.n,state.h,2)[:,TRACE].mean(2))
            obs.fill_(torch.nan)
            y=repeat_penalty(y,prior,scales)
        if not y.isfinite().all():raise ArithmeticError("nonfinite logits")
        nxt=y.argmax(1)
        prob.append(teacher(y,nxt,prior))
        nxt[TRACE[1:]]=nxt[0].clone()
        inp=nxt[:,None]
        stack.append(nxt)
        done|=(inp==stop).any(1)
        if done.all():break
        prior=torch.stack(stack,1)
    if not checks or sum(x[0] for x in checks)!=state.l*state.h*state.n:
        raise ValueError("unverified bias")
    ids=torch.stack(stack,1)
    outputs=[]
    for j in FREE:
        seq=ids[j].tolist()
        pos=next((i+1 for i,t in enumerate(seq) if t in stop.tolist()),len(seq))
        pred=tok.decode(seq[:pos],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        outputs.append(dict(pred=pred,n_gen=pos,stopped=seq[pos-1] in stop.tolist(),arm_index=j,**asdict(ARMS[j])))
    length=outputs[0]["n_gen"]
    return outputs,dict(tokens=ids.numpy(),mass=torch.stack(attention[:length-1]).numpy(),
                       trace=torch.stack(prob[:length]).numpy(),checks=np.asarray(checks),gap=gap)


@torch.inference_mode()
def run(model,tok,name,row,signature):
    enough()
    t=time.monotonic()
    if row not in subjects() or row["split"]!="dev":raise ValueError("wrong dev sample")
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    n=len(doc)+len(prefix)
    x,meta=bank.read(name,row,prefix,doc)
    stores,masks=make_stores(x)
    del x
    q=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    reference=check_full(model,stores[0],q)
    state=CPUDecode(stores,len(q)+row["max_new"])
    del stores
    print(now(),name,row["id"],"answer bias",flush=True)
    outputs,aux=emit(model,tok,state,q,row["max_new"],reference)
    filename=OUT/"traces"/(label(name,row)+".npz")
    with filename.with_suffix(".part").open("wb") as f:
        np.savez(f,masks=masks,n=n,qlen=len(q),extra=8,**aux)
    filename.with_suffix(".part").replace(filename)
    wall=time.monotonic()-t
    for r in outputs:
        r.update(score=grade.score(row,r["pred"]),model=name,split="dev",task=row["task"],id=row["id"],
                 n_ctx=n,revision=signature,trace=str(filename.relative_to(ROOT)),digest=meta["digest"],
                 duration_s=wall,payload_bytes=round(r["keep"]*n)*state.l*state.h*512)
    put(dest(name,row),"".join(json.dumps(r,allow_nan=False)+"\n" for r in outputs))
    print(now(),name,row["id"],"done",round(wall,1),[round(r["score"],2) for r in outputs],flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    cli.add_argument("--limit",type=int,default=5)
    cli.add_argument("--available",action="store_true")
    args=cli.parse_args()
    init=freeze()
    name=args.model
    pending=[r for r in experimental_order() if not dest(name,r).is_file() and
             (not args.available or bank.path(name,r).is_file())][:args.limit]
    print(now(),name,len(pending),init["revision"],flush=True)
    if not pending:return
    model,tok=bank.load(name)
    for r in pending:
        if (ROOT/"PAUSE_CPU").exists():return
        if revision()!=init["revision"]:raise ValueError("changed version")
        if r["id"]=="cwe-057" and not bank.path(name,r).is_file():
            import restore,query_scores
            grams=query_scores.base_grams(model)
            adapter=restore.prepare(model,name)
            model.requires_grad_(False)
            bank.run(name,r,model,tok,adapter,grams,init["bank"])
            del grams,adapter
        if not bank.path(name,r).is_file():continue
        run(model,tok,name,r,init["revision"])


if __name__=="__main__":main()
