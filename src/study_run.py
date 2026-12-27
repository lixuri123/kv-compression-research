"""Replay sealed, query-blind methods on bit-exact, pre-answer score archives."""
from contextlib import ExitStack
import hashlib
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

import boundary
import codec
import grade
import policy
import restore
import study_plan as plan
from joint import write_raw
from packed import Packed, ROOT, as_tuple, as_cache, clock, generate, pack_context, pack_ids, tensor
from rank_store import digest, load_scores
from scoring import prefill, encode_mask
from compact_plan import QUANTIZERS


def freeze_image(image):
    data=image.serialize()
    decoded=codec.Image.parse(data,device=image.counts.device)
    if len(data)!=image.size or any(not torch.equal(a,b) for a,b in zip(image.parts(),decoded.parts(),strict=True)):
        raise ValueError("storage image failed round trip")
    return decoded,hashlib.sha256(data).hexdigest()


def snapshot(out,tag,arms,masks,n,extra):
    path=out/"masks"/(tag+".npz")
    with path.with_suffix(".partial").open("wb") as f:
        np.savez(f,masks=encode_mask(torch.stack(masks)),fields=np.asarray(arms),n=n,extra=extra)
    path.with_suffix(".partial").replace(path)
    return str(path.relative_to(ROOT))


def construct(kv,scores,extra,arms,mark,roundtrip,*,prefix=None):
    """Inputs stop at the document boundary. Produce a BF16 mask or a packed image."""
    dense=None
    plain,quant,stats,masks={}, {}, {}, []
    for name,store,mask,cap in policy.decisions(scores,extra,arms,mark,prefix=prefix):
        l,h,n=mask.shape
        slots=int(mask.sum())+l*h*extra
        sha=""
        if store=="bf16":
            plain[name]=F.pad(mask,(0,extra),value=True)
            size=slots*codec.BPS
            if size!=cap: raise ValueError("BF16 slot mismatch")
        else:
            if dense is None: dense=codec.as_dense(kv)
            spec=QUANTIZERS[store]
            image=codec.encode(dense,mask,extra,spec,cap)
            size=image.size
            if not 0<=cap-size<spec.row_bytes: raise ValueError("storage budget")
            if roundtrip: image,sha=freeze_image(image)
            quant[name]=image
        masks.append(mask)
        stats[name]=dict(store=store,slots=slots,cap=cap,payload_bytes=size,check=sha)
    return plain,quant,stats,masks


def answer_batch(engine,n,x,pk,arms,q,limit):
    if pk.n!=len(arms): raise ValueError("wrong packed batch")
    if pk.starts.flatten().tolist()!=[n+x]*len(arms): raise ValueError("restored RoPE positions")
    texts,_,_=generate(engine.model,engine.tok,pk,q,limit)
    meta=dict(batch=len(arms),workspace_bytes=pk.stored_bytes,workspace_reserve=pk.reserved_bytes,
              workspace_meta=pk.meta_bytes)
    return {name:(pred,k,stop,meta) for name,(pred,k,stop) in zip(arms,texts,strict=True)}


@torch.no_grad()
def run(engine,row,p):
    out=plan.location(p["label"])
    if engine.name not in p["models"] or row["id"] not in p["ids"] or row["split"]!=p["split"]:
        raise ValueError("unregistered trial")
    tag=plan.key(engine.name,row)
    start=clock()
    torch.cuda.reset_peak_memory_stats()
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    context_hash=digest(engine.name,engine.prefix,doc)
    scores={}
    for f in plan.sources(engine.name,row):
        part=load_scores(f,engine.name,engine.prefix,doc,"cuda")
        if set(scores)&set(part): raise ValueError("duplicated source")
        scores.update(part)
    ids=tensor([engine.prefix+doc])
    n=ids.size(1)
    x=engine.nrest
    if x!=p["restore"] or engine.nbytes!=p["bytes_per_slot"]: raise ValueError("wrong restore adapter")
    if not all(s.shape==(engine.nlayers,engine.nheads,n) for s in scores.values()):
        raise ValueError("score geometry")
    mark=boundary.flags(engine.tok,doc,engine.prefix) if any(".mark_" in a for a in p["arms"]) else None
    kv,_=prefill(engine.model,ids,False)
    kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
    plain,quant,stats,masks=construct(kv,scores,x,p["arms"],mark,row["id"]==p["ids"][0],
                                      prefix=len(engine.prefix))
    mask_file=snapshot(out,tag,p["arms"],masks,n,x)
    del scores,masks,mark,doc,ids
    # All branches have finished compression before any downstream question is read.
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    room=len(q)+row["max_new"]
    result={}
    if plain:
        pk=Packed(kv,torch.stack(list(plain.values())),room,tensor([n+x]*len(plain)))
        if pk.stored_bytes!=sum(stats[a]["payload_bytes"] for a in plain): raise ValueError("BF16 packing")
        result.update(answer_batch(engine,n,x,pk,plain,q,row["max_new"]))
        del pk
    del kv,plain
    if quant:
        pk=codec.materialize(list(quant.values()),room)
        if pk.stored_bytes!=sum(stats[a]["slots"]*codec.BPS for a in quant): raise ValueError("unpack geometry")
        result.update(answer_batch(engine,n,x,pk,quant,q,row["max_new"]))
        del pk
    duration_s=clock()-start
    peak=torch.cuda.max_memory_allocated()
    records=[]
    for i,arm in enumerate(p["arms"]):
        pred,k,stop,meta=result[arm]
        records.append(dict(study=p["label"],manifest=p["sha256"],model=engine.name,id=row["id"],
            task=row["task"],split=p["split"],method=arm,context_hash=context_hash,n_ctx=n,extra=x,
            mask_index=i,mask_file=mask_file,position=n+x,pred=pred,n_gen=k,stopped=stop,
            score=grade.score(row,pred),gpu=engine.gpu,peak_batch_bytes=peak,duration_bundle_s=duration_s,
            **stats[arm],**meta))
    write_raw(out/"raw"/(tag+".jsonl"),records)
    print(time.ctime(),"sealed",p["label"],tag,len(records),"sec",round(duration_s,2),flush=True)


def backfill(engine,out,limit=1,only=None):
    import worker
    count=0
    for manifest in plan.sealed():
        if only and manifest["label"]!=only: continue
        if engine.name not in manifest["models"]:continue
        verified=None
        for row in plan.pending(manifest,engine.name):
            if verified is None: verified=plan.load(manifest["label"])
            tag=plan.key(engine.name,row)
            dest=plan.location(manifest["label"])
            with ExitStack() as locks:
                name="trial_"+manifest["label"]+"_"+tag
                if not worker.acquire(locks,out,name) or (dest/"raw"/(tag+".jsonl")).exists():
                    continue
                if (dest/"PAUSE").exists(): break
                worker.checkpoint()
                error=dest/"error"/(tag+".txt")
                try: run(engine,row,verified)
                except Exception:
                    error.write_text(traceback.format_exc())
                    raise
                if error.exists(): error.replace(error.with_suffix(".resolved"))
                count+=1
                if limit and count>=limit:return count
    return count
