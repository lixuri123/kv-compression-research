"""CWE output repetition under fixed cached histories. Full-prefix traces are offline only."""
from contextlib import ExitStack
from dataclasses import asdict
import argparse
import os
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F

import grade
from mass_plan import ARMS,BUDGETS,FREE,TRACE,MODELS,OUT,dest,identity,label,subjects,waiting
from mass_ops import Intervention,repeat_penalty
from gpu_watch import exclusive_load,yield_if_shared
from joint import write_raw
from packed import Packed, ROOT, pack_ids, pack_context, tensor, stop_tokens, clock
from scoring import encode_mask


def unpack_retention(ranked,extra):
    parts={}
    pos={}
    for name,ratio,mask,score,position,_ in ranked:
        if name not in ("full","restore") or ratio in parts:raise ValueError("unexpected scoring branch")
        n=mask.shape[-1]
        count=round(n*ratio)*mask.shape[0]*mask.shape[1]
        restored=name=="restore"
        parts[ratio]=F.pad(mask,(0,extra),value=restored)
        pos[ratio]=position
        if int(parts[ratio].sum())!=count or position!=n+int(restored)*extra:raise ValueError("capacity")
    if set(parts)!=set(BUDGETS):raise ValueError("budgets")
    return torch.stack([parts[r] for r in BUDGETS]),pos


def trace_stats(logits,token,seen):
    # All members of this small subset have the exact same generated prefix.
    selected=logits[TRACE].float()
    logs=selected.log_softmax(1)
    prob=logs.exp()
    kl=(prob[0:1]*(logs[0:1]-logs)).sum(1)
    logp=logs[:,token[0]]
    previous=torch.zeros_like(prob)
    if seen is not None:
        previous.scatter_(1,seen[0:1].expand(len(TRACE),-1),1.)
    likelihood=(prob*previous).sum(1)
    return torch.stack([logp,kl,likelihood],1)


def emit(engine,pk,q,limit):
    ctrl=Intervention(pk,len(q),[a.question for a in ARMS],[a.answer for a in ARMS])
    pk.intervention=ctrl
    ids=tensor([q]).expand(pk.n,-1)
    eot=tensor(stop_tokens(engine.model,engine.tok))
    penalty=torch.tensor([a.penalty for a in ARMS],device=ids.device,dtype=torch.float32)[:,None]
    done=torch.zeros(pk.n,device=ids.device,dtype=torch.bool)
    generated=[]
    prob=[]
    attention=[]
    seen=None
    for s in range(limit):
        if s and s%32==0:yield_if_shared()
        logits=pk.forward(engine.model,ids)
        if s:
            attention.append(ctrl.latest[:,TRACE].clone())
            logits=repeat_penalty(logits,seen,penalty)
        token=logits.argmax(1)
        prob.append(trace_stats(logits,token,seen))
        token[TRACE[1:]]=token[0].clone()
        ids=token[:,None]
        generated.append(token)
        done.logical_or_((ids==eot).any(1))
        if done.all().item():break
        seen=torch.stack(generated,1)
    if not attention or len(ctrl.tests)<3: raise ValueError("no verified single-token readout")
    all_ids=torch.stack(generated,1).cpu().numpy()
    stats=torch.stack(prob).cpu().numpy()
    weights=torch.stack(attention).cpu().numpy()
    if not np.isfinite(stats).all() or not np.isfinite(weights).all() or weights.max()>1.01:
        raise ArithmeticError("invalid probability trace")
    if not np.array_equal(all_ids[TRACE],np.repeat(all_ids[:1],len(TRACE),axis=0)):
        raise ValueError("teacher trace divergence")
    results=[]
    stop=set(eot.tolist())
    for i in FREE:
        line=all_ids[i].tolist()
        n=next((j+1 for j,v in enumerate(line) if v in stop),len(line))
        results.append((i,engine.tok.decode(line[:n],skip_special_tokens=True,
                   clean_up_tokenization_spaces=False),n,line[n-1] in stop))
    length=results[0][2]
    return results,dict(tokens=all_ids,trace=stats[:length],mass=weights[:length-1]),ctrl.tests


@torch.no_grad()
def run(engine,row):
    if engine.name not in MODELS or row not in subjects():raise ValueError("diagnostic frame")
    now=clock()
    torch.cuda.reset_peak_memory_stats()
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    kv,ranked,_,n,_=engine.rank(doc,["full","restore"],list(BUDGETS[1:]))
    compact,pos=unpack_retention(ranked,engine.nrest)
    unique=encode_mask(compact)
    del ranked
    masks=torch.stack([compact[BUDGETS.index(a.keep)] for a in ARMS])
    starts=tensor([pos[a.keep] for a in ARMS])
    # Only now allow the actual question and continuation prefix.
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    pk=Packed(kv,masks,len(q)+row["max_new"],starts)
    del kv,masks,compact
    sizes={k:round(n*k)*engine.nlayers*engine.nheads*engine.nbytes for k in BUDGETS}
    if pk.stored_bytes!=sum(sizes[v.keep] for v in ARMS):raise ValueError("packed size")
    texts,diagnostic,verified=emit(engine,pk,q,row["max_new"])
    wall=clock()-now
    version=identity()
    outputs=[]
    trace=OUT/"traces"/(label(engine.name,row)+".npz")
    with trace.with_suffix(".partial").open("wb") as buf:
        np.savez(buf,masks=unique,n=n,extra=engine.nrest,qlen=len(q),**diagnostic)
    trace.with_suffix(".partial").replace(trace)
    peak=torch.cuda.max_memory_allocated()
    for i,pred,count,stopped in texts:
        arm=ARMS[i]
        outputs.append(dict(model=engine.name,split="dev",task=row["task"],id=row["id"],
            pred=pred,n_gen=count,stopped=stopped,score=grade.score(row,pred),n_ctx=n,revision=version,
            trace=str(trace.relative_to(ROOT)),arm_index=i,check=verified,gpu=engine.gpu,duration_s=wall,
            batch=len(ARMS),payload_bytes=sizes[arm.keep],batch_peak_bytes=peak,**asdict(arm)))
    write_raw(dest(engine.name,row),outputs)
    print(time.ctime(),"CWE trace",row["id"],round(wall,2),"s",engine.name,
          [round(x["score"],2) for x in outputs],flush=True)


def entry(model):
    import worker
    if not waiting(model):return
    for sub in ("raw","error","traces","locks"):(OUT/sub).mkdir(parents=True,exist_ok=True)
    yield_if_shared()
    if torch.cuda.mem_get_info()[0]<43*2**30:raise SystemExit(75)
    from experiment import Engine
    with exclusive_load():
        engine=Engine(model)
    for row in waiting(model):
        if (OUT/"PAUSE").exists():return
        tag=label(model,row)
        with ExitStack() as locks:
            if not worker.acquire(locks,OUT,tag) or dest(model,row).exists():continue
            worker.checkpoint()
            error=OUT/"error"/(tag+".txt")
            try:run(engine,row)
            except Exception as e:
                if isinstance(e,torch.cuda.OutOfMemoryError):yield_if_shared()
                error.write_text(traceback.format_exc())
                raise
            if error.exists():error.replace(error.with_suffix(".resolved"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    entry(cli.parse_args().model)
