"""Controlled restoration comparisons using three independent continuations."""
import hashlib
import json
import time
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn import functional as F

import grade
import restore
import boundary
from candidates import normalized, select
from compact_rules import combined
from compact_run import ready, source_files
from devpanel import MODEL, ROOT, original, sample
from factor_plan import ARMS, CASES, TAILS, SELECTORS, JOINT, OUT, MATCHES, cost_offset
from joint import write_raw
from packed import Packed, pack_context, pack_ids, as_tuple, as_cache, tensor, clock, generate
from rank_store import load_scores, save_scores
from scoring import selection, encode_mask, prefill, kvscore

CONTROL=" Please use the preceding text as reference for the next part of the conversation."


def target(row):
    return OUT/"raw"/(MODEL+"_"+row["id"]+".jsonl")


def replays(engine,kv):
    """All tails see the same unmodified full prefix; LoRA only runs on the final branch."""
    model=engine.model
    n=kv[0][0].size(2)
    x=engine.nrest
    control=pack_ids(CONTROL,engine.tok)[:x]
    if len(control)!=x:
        raise ValueError("short control sequence")
    def tail(cache):
        return tuple(tuple(v[:,:,n:].clone() for v in layer) for layer in as_tuple(cache))
    ordinary=tail(model.model(input_ids=tensor([control]),past_key_values=as_cache(kv),use_cache=True).past_key_values)
    embedded=tail(model.model(inputs_embeds=engine.adapter.embeddings.unsqueeze(0),
                               past_key_values=as_cache(kv),use_cache=True).past_key_values)
    restored=tail(restore.append(model,as_cache(kv),engine.adapter))
    # Packed keys are already rotated at n..n+7; virtual tail segments are disjoint.
    sources=[kv,ordinary,embedded,restored]
    packed=tuple(tuple(torch.cat([part[i][j] for part in sources],dim=2) for j in range(2)) for i in range(len(kv)))
    if not all(k.size(2)==v.size(2)==n+len(TAILS)*x for k,v in packed):
        raise ValueError("non-independent tail construction")
    return packed,control


def matrices(scores,n,x,ratio=.05):
    l,h,_=scores["kvzip"].shape
    slots=(round(n*ratio)-x)*l*h
    full,small={},{}
    for s in SELECTORS:
        full[s]=selection(scores[s],s,n,ratio)
        small[s]=selection(scores[s],s,n,ratio,x)
    g=normalized(scores["kvgrad"],slots)
    for a,b in zip(JOINT,("kvzip","attic"),strict=True):
        small[a]=select(combined(normalized(scores[b],slots),g),slots)
    masks,positions=[],[]
    for s,arm in CASES:
        d,shift=cost_offset(arm,x)
        m=F.pad(full[s] if arm=="plain" else small[s],(0,len(TAILS)*x))
        if arm in TAILS:
            at=n+TAILS.index(arm)*x
            m[...,at:at+x]=True
        masks.append(m)
        positions.append(n+shift)
    masks=torch.stack(masks)
    want=[l*h*(round(n*ratio)+cost_offset(a,x)[0]) for s,a in CASES]
    if masks.sum((1,2,3)).tolist()!=want:
        raise ValueError("unexpected memory budget")
    return masks,positions,want


def references(row):
    groups={k:list(map(json.loads,original(k,row).read_text().splitlines())) for k in ("kvzip","attic")}
    return {pair:next(r for r in groups[k] if r["method"]==m and r["keep"]==.05) for pair,(k,m) in MATCHES.items()}


def save_boundary(engine,row,mask,mark,n,x,texts,wall,refs):
    path=boundary.target(engine.name,row["id"])
    archive=boundary.OUT/"masks"/(path.stem+".npz")
    archive.parent.mkdir(exist_ok=True,parents=True)
    source=mask[...,:n]
    if mask[...,n:n+2*x].any() or not mask[...,n+2*x:].all(): raise ValueError("invalid recovery tail")
    encoded=encode_mask(F.pad(source,(0,x),value=True))
    with archive.with_suffix(".tmp").open("wb") as f:
        np.savez(f,masks=encoded,fields=np.asarray(boundary.CASES),n=n,x=x,mark=mark)
    archive.with_suffix(".tmp").replace(archive)
    slots=round(.05*n)*engine.nlayers*engine.nheads
    records=[]
    digest=boundary.revision()
    for i,((source_name,arm),(pred,k,stop)) in enumerate(zip(boundary.CASES,texts,strict=True)):
        ref=next(r for r in refs if r["host"]==source_name and r["arm"]=="restore")
        records.append(dict(id=row["id"],task=row["task"],model=engine.name,split="dev",suite="ruler",
            selector=source_name,arm=arm,mask_index=i,mask_file=str(archive.relative_to(ROOT)),
            n_ctx=n,position=n+x,slots=slots,kv_bytes=slots*engine.nbytes,revision=digest,
            pred=pred,n_gen=k,stopped=stop,score=grade.score(row,pred),batch=len(CASES)+len(texts),
            same_text=pred==ref["pred"],original_score=ref["score"],gpu=engine.gpu,duration_batch_s=wall))
    write_raw(path,records)
    print(time.ctime(),"boundary",row["id"],[round(r["score"],2) for r in records],flush=True)


def done_with(row):
    return target(row).exists() and boundary.target(MODEL,row["id"]).exists()


@torch.no_grad()
def run_dev(engine,row):
    if row["id"] not in sample() or engine.name!=MODEL or row["split"]!="dev":
        raise ValueError("incorrect panel")
    t=clock()
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    paths=source_files(row)
    scores={}
    for path in paths.values():
        scores.update(load_scores(path,engine.name,engine.prefix,doc,"cuda"))
    ids=tensor([engine.prefix+doc])
    n=ids.shape[-1]
    x=engine.nrest
    kv,_=prefill(engine.model,ids,False)
    if "kvgrad" not in scores:
        scores["kvgrad"]=kvscore(engine.model,engine.tok,ids,kv,engine.prefix,engine.suffix,True)
        name=ROOT/"results"/"masks"/paths["kvzip"].name
        save_scores(name,engine.name,engine.prefix,doc,[(k,.05,None,scores[k]) for k in ("kvgrad","kvzip")])
    if not all(s.isfinite().all() for s in scores.values()): raise ValueError("nonfinite scores")
    masks,pos,counts=matrices(scores,n,x)
    mark=boundary.flags(engine.tok,doc,engine.prefix)
    reference={name:masks[CASES.index((name,"restore")),...,:n] for name in boundary.HOSTS}
    edge_masks=boundary.panel(scores,mark,reference,(round(.05*n)-x)*engine.nlayers*engine.nheads,x)
    nb=len(boundary.CASES)
    count=round(.05*n)*engine.nlayers*engine.nheads
    augmented,control=replays(engine,kv)
    del kv,scores
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    pk=Packed(augmented,torch.cat([masks,edge_masks]),len(q)+row["max_new"],tensor(pos+[n+x]*nb))
    del augmented
    if pk.stored_bytes!=(sum(counts)+count*nb)*engine.nbytes: raise ValueError("variable cache sizes")
    texts,_,_=generate(engine.model,engine.tok,pk,q,row["max_new"])
    wall=clock()-t
    if target(row).exists():
        # Early cases keep their initial results. Compare the references explicitly.
        old=list(map(json.loads,target(row).read_text().splitlines()))
        diffs=sum(a["pred"]!=b[0] for a,b in zip(old,texts[:len(CASES)],strict=True))
        print("factor joint replay", row["id"], "texts differing",diffs,flush=True)
        save_boundary(engine,row,edge_masks,mark,n,x,texts[len(CASES):],wall,old)
        return
    refs=references(row)
    archive=OUT/"masks"/(target(row).stem+".npz")
    archive.parent.mkdir(parents=True,exist_ok=True)
    encoded=encode_mask(masks)
    with archive.with_suffix(".tmp").open("wb") as f:
        np.savez(f,masks=encoded,fields=np.asarray(CASES),n=n,positions=pos,x=x,ordinary=control)
    archive.with_suffix(".tmp").replace(archive)
    records=[]
    for i,((s,a),(pred,tokens,ended)) in enumerate(zip(CASES,texts[:len(CASES)],strict=True)):
        ref=refs.get((s,a))
        record=dict(model=engine.name,id=row["id"],task=row["task"],split="dev",suite="ruler",host=s,arm=a,
             n_ctx=n,position=pos[i],slots=counts[i],kv_bytes=counts[i]*engine.nbytes,mask_index=i,
             mask_file=str(archive.relative_to(ROOT)),pred=pred,score=grade.score(row,pred),n_gen=tokens,stopped=ended,
             duration_batch_s=wall,batch=len(texts),gpu=engine.gpu)
        if ref:
            record["original_same_text"]=pred==ref["pred"]
            record["original_score"]=ref["score"]
        records.append(record)
    write_raw(target(row),records)
    save_boundary(engine,row,edge_masks,mark,n,x,texts[len(CASES):],wall,records)
    print(time.ctime(),"factor dev",row["id"],"s",round(wall,2),"scores",
          [round(r["score"],2) for r in records],flush=True)


def backfill(engine,out,limit=1):
    import worker
    done=0
    from study_plan import docs
    for row in docs("screen").values():
        if done_with(row) or not ready(row): continue
        with ExitStack() as locks:
            if not worker.acquire(locks,out,"factor_"+target(row).stem) or done_with(row): continue
            worker.checkpoint()
            issue=OUT/"error"/(target(row).stem+".txt")
            try:
                run_dev(engine,row)
            except Exception:
                import traceback
                issue.parent.mkdir(exist_ok=True,parents=True)
                issue.write_text(traceback.format_exc())
                raise
            if issue.exists(): issue.replace(issue.with_suffix(".resolved"))
        done+=1
        if limit and done>=limit: break
    return done

