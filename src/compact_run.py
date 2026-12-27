"""Storage-budgeted replay on a frozen list of development documents."""
import json
import hashlib
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import numpy as np

import codec
import grade
import restore
from compact_plan import OUT, PANEL, QUANTIZERS, method_name, identifier
from compact_rules import choices
from devpanel import MODEL, original, sample, dest
from joint import write_raw
from packed import as_cache, as_tuple, clock, pack_context, pack_ids, generate, tensor
from rank_store import load_scores
from scoring import prefill, encode_mask


def source_files(row):
    return {k:original(k,row).parent.parent/"ranks"/(original(k,row).stem+".npz")
            for k in ("kvzip","attic")}


def target(row):
    return OUT/"raw"/(MODEL+"_"+row["id"]+".jsonl")


def ready(row):
    return all(p.exists() and original(k,row).exists() and dest(MODEL,k,row).exists()
               for k,p in source_files(row).items())


def serving(model,tok,question,limit,images):
    # Only serialized tensors and the question cross the storage boundary.
    tm=clock()
    pk=codec.materialize(images,len(question)+limit)
    unpack=clock()-tm
    texts,tfirst,tgen=generate(model,tok,pk,question,limit)
    return texts,dict(workspace_used=pk.stored_bytes,workspace_reserved=pk.reserved_bytes,
                      workspace_meta=pk.meta_bytes,unpack_batch_ms=1000*unpack,
                      first_batch_ms=tfirst,tpot_batch_ms=tgen)


def roundtrip(image,root):
    data=image.serialize()
    new=codec.Image.parse(data,device=image.counts.device)
    if any(not torch.equal(a,b) for a,b in zip(image.parts(),new.parts(),strict=True)):
        raise ValueError("GPU codec tensor mismatch")
    if len(data)!=new.size:
        raise ValueError("GPU codec size")
    root.parent.mkdir(exist_ok=True,parents=True)
    tmp=root.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(root)
    return new,hashlib.sha256(data).hexdigest()


def encode_many(dense,scores,extra,cap,plans,checkpoint=None):
    images,metadata,masks=[],[],[]
    now=clock if dense.is_cuda else time.perf_counter
    for rule,key,mask in choices(scores,plans,QUANTIZERS,cap,extra):
        t=now()
        spec=QUANTIZERS[key]
        image=codec.encode(dense,mask,extra,spec,cap)
        latency=1000*(now()-t)
        name=method_name(rule,key)
        check=""
        if name=="kvzip_rot43" and checkpoint is not None:
            image,check=roundtrip(image,checkpoint)
        m=image.info()[-1]
        exact=image.exact.nbytes
        params=image.kparam.nbytes+image.vparam.nbytes
        codes=image.k.nbytes+image.v.nbytes
        center=image.center.nbytes
        overhead=image.header.nbytes+image.counts.nbytes
        if exact+params+codes+center+overhead!=image.size:
            raise ValueError("payload accounting")
        images.append(image)
        masks.append(mask)
        metadata.append(dict(method=name,selector=rule,codec=key,k_bits=spec.k,v_bits=spec.v,
                             n_normal=m,ordinary_bytes=spec.row_bytes,cap=cap,image_bytes=image.size,
                             exact_bytes=exact,params_bytes=params,codes_bytes=codes,center_bytes=center,
                             overhead_bytes=overhead,encode_ms=latency,image_sha256=check))
    return images,metadata,torch.stack(masks)


@torch.no_grad()
def run_dev(engine,row):
    if row["id"] not in sample() or engine.name!=MODEL or row["split"]!="dev":
        raise ValueError("Only predeclared development data")
    torch.cuda.reset_peak_memory_stats()
    start=clock()
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    scores={k:load_scores(p,engine.name,engine.prefix,doc,"cuda")[k] for k,p in source_files(row).items()}
    ids=tensor([engine.prefix+doc])
    n=ids.shape[-1]
    lh=engine.nheads*engine.nlayers
    cap=round(n*.05)*lh*codec.BPS
    extra=engine.nrest
    kv,_=prefill(engine.model,ids,False)
    kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
    dense=codec.as_dense(kv)
    if dense.shape[2]!=n+extra:
        raise ValueError("rotary length")
    check=OUT/"checks"/(row["id"]+".kv") if row["id"]==next(iter(sample())) else None
    del kv
    images,metadata,masks=encode_many(dense,scores,extra,cap,PANEL,check)
    # Nothing from the source exemplars is needed to answer new questions.
    del dense, scores, doc, ids
    archive=OUT/"masks"/(target(row).stem+".npz")
    archive.parent.mkdir(exist_ok=True,parents=True)
    with archive.with_suffix(".tmp").open("wb") as f:
        np.savez(f,masks=encode_mask(masks),n=n,extra=extra,fields=np.asarray([r["method"] for r in metadata]))
    archive.with_suffix(".tmp").replace(archive)
    del masks
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    texts,during=serving(engine.model,engine.tok,q,row["max_new"],images)
    duration=clock()-start
    peak=torch.cuda.max_memory_allocated()
    revision=identifier()
    records=[]
    for i, (meta,(pred,count,stopped)) in enumerate(zip(metadata,texts,strict=True)):
        total=meta["n_normal"]+lh*(extra+codec.SINKS)
        records.append(dict(model=engine.name,id=row["id"],task=row["task"],split="dev",suite="ruler",
            n_ctx=n,restore_n=extra,reference_bf16_bytes=n*lh*codec.BPS,actual_ratio=meta["image_bytes"]/(n*lh*codec.BPS),
            slot_ratio=total/(n*lh),slots=total,mask_file=str(archive.relative_to(OUT.parent.parent)),mask_index=i,
            duration_batch_s=duration,peak_batch_bytes=peak,gpu=engine.gpu,batch=len(images),revision=revision,
            pred=pred,n_gen=count,stopped=stopped,score=grade.score(row,pred),**meta,**during))
    write_raw(target(row), records)
    print(time.ctime(),"compact dev",row["id"],"s",round(duration,2),"peak GiB",round(peak/2**30,2),
          [round(r["score"],2) for r in records], flush=True)


def backfill(engine,out,limit=1):
    import worker
    from study_plan import docs
    done=0
    for row in docs("screen").values():
        if target(row).exists() or not ready(row): continue
        with ExitStack() as locks:
            if not worker.acquire(locks,out,"compact_"+target(row).stem) or target(row).exists(): continue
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

