"""Small predeclared development panel. Independent answer generation for actual ablations."""
import json, hashlib, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from packed import ROOT, Packed, tensor, generate, pack_ids, pack_context, as_cache, as_tuple, clock
import candidates, grade
from scoring import prefill, selection, encode_mask, attic_scores
import restore
from rank_store import load_scores, save_scores

from devpanel import PANEL, METHODS, HOSTS, sample, dest


def safe_write(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".temp")
    tmp.write_text("".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in rows))
    tmp.replace(path)


def suitable(engine,row,mask_path):
    if mask_path.parent != ROOT/"results"/"masks" or row.get("split")!="dev" or row['id'] not in sample():
        return None
    kind="attic" if "_attic-dev_" in mask_path.name else "kvzip"
    if dest(engine.name,kind,row).exists():return None
    return kind


@torch.no_grad()
def run(engine,row,kv,score,base,kind,ref_pred,*,loaded=False):
    if row["id"] not in sample() or row["split"]!="dev":raise ValueError("development only")
    target=dest(engine.name,kind,row)
    if target.exists():return
    n=score.shape[-1]
    extra=engine.nrest
    capacity=round(.05*n)*engine.nheads*engine.nlayers
    slots=capacity-extra*engine.nheads*engine.nlayers
    assert int(base.sum())==slots
    t=clock()
    iterations=[("reference",base)]
    iterations.extend(candidates.masks(score,slots,METHODS[1:]))
    packed=F.pad(torch.stack([m for _,m in iterations]),(0,extra),value=True)
    assert list(packed.sum((1,2,3)).tolist())==[capacity]*len(iterations)
    # Nothing above this line needs to know the text of the real question.
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row['answer_prefix'],engine.tok)
    position=tensor([n+extra]*len(iterations))
    pk=Packed(kv,packed,len(q)+row["max_new"],position)
    assert pk.stored_bytes==capacity*engine.nbytes*len(iterations)
    texts,_,_=generate(engine.model,engine.tok,pk,q,row["max_new"])
    duration=clock()-t
    archive=PANEL/"masks"/(target.stem+".npz")
    archive.parent.mkdir(exist_ok=True,parents=True)
    with archive.with_suffix(".tmp").open("wb") as fp:
        np.savez(fp,masks=encode_mask(packed),fields=np.asarray(METHODS),n=n,restored=extra)
    archive.with_suffix(".tmp").replace(archive)
    rev=hashlib.sha256(Path(candidates.__file__).read_bytes()).hexdigest()[:16]
    ref_match=ref_pred==texts[0][0]
    records=[]
    for i,((name,m),(pred,count,stop)) in enumerate(zip(iterations,texts,strict=True)):
        records.append(dict(model=engine.name,id=row["id"],task=row["task"],split="dev",
            method=name,host=HOSTS[kind],keep=.05,suite="ruler",kv_bytes=capacity*engine.nbytes,
            n_ctx=n,restore_n=extra,batch=len(iterations),mask_index=i,actual_keep=round(.05*n)/n,
            mask_file=str(archive.relative_to(ROOT)),n_gen=count,pred=pred,score=grade.score(row,pred),
            reference_same_text=ref_match,reference_original_score=grade.score(row,ref_pred),
            stopped=stop,changed_slots=int((m&~base).sum()),slots=capacity,
            gpu=engine.gpu,revision=rev,replayed=loaded,duration_batch_s=duration))
    safe_write(target,records)
    print(time.ctime(),"dev rerank",row['id'],kind,"same text",ref_match,
          "sec",round(duration,2),"scores",[round(r['score'],3) for r in records],flush=True)


@torch.no_grad()
def backfill(engine,row,kind):
    """For completed pilot documents, reuse the exact QA ids from the matched host."""
    if dest(engine.name,kind,row).exists():return
    stage="core-dev" if kind=="kvzip" else "attic-dev"
    ident=f"{engine.name}_{stage}_{row['id']}"
    raw=ROOT/"results"/"raw"/(ident+".jsonl")
    if not raw.exists():return
    rec=next(r for r in map(json.loads,raw.read_text().splitlines())
             if r["method"]==HOSTS[kind] and r["keep"]==.05)
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    ids=tensor([engine.prefix+doc])
    n=ids.size(1)
    assert rec["n_ctx"]==n
    with np.load(ROOT/rec["mask_file"],allow_pickle=False) as data:
        qa=data["qa"].tolist()
        base=torch.from_numpy(np.unpackbits(data["masks"][rec["mask_index"]],axis=-1,count=n,bitorder="little")).bool().cuda()
    rank=ROOT/"results"/"ranks"/(ident+".npz")
    if rank.exists():
        score=load_scores(rank,engine.name,engine.prefix,doc,"cuda")[kind]
        kv,_=prefill(engine.model,ids,False)
        kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
    elif kind=="attic":
        kv,_=prefill(engine.model,ids,False)
        score=attic_scores(engine.model,engine.tok,doc,kv,engine.prefix,engine.suffix,[.05],qa)[.05]
        kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
        save_scores(ROOT/rec['mask_file'],engine.name,engine.prefix,doc,[(kind,.05,None,score)])
    else:
        from scoring import kvscore
        kv,_=prefill(engine.model,ids,False)
        score=kvscore(engine.model,engine.tok,ids,kv,engine.prefix,engine.suffix)
        kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
        save_scores(ROOT/rec['mask_file'],engine.name,engine.prefix,doc,[(kind,.05,None,score)])
    reconstructed=selection(score,HOSTS[kind],n,.05,engine.nrest)
    overlap=(base&reconstructed).sum().item()/base.sum().item()
    if overlap<.99:raise ValueError((ident,overlap))
    print("score replay",ident,round(overlap,5),flush=True)
    run(engine,row,kv,score,base,kind,rec['pred'],loaded=True)

