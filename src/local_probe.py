"""Single-case causal check: swap record edits vs equal, head-matched outside edits."""
from contextlib import ExitStack
import json
import time

import numpy as np
import torch

from devpanel import ROOT, MODEL, sample, dest, METHODS
import grade
import restore
from joint import write_raw
from packed import pack_context, pack_ids, Packed, generate, tensor, as_cache, as_tuple, clock
from scoring import prefill

ID="niah_multikey_1-327"
SRC="kvzip"
POS="left"
NEG="bridge_weak"
SEED=122729
REPS=8
OUT=ROOT/"results/local"
RAW=OUT/(ID+".jsonl")


def outside_match(diff, region, rng):
    """Draw from the same directional difference, layer and head without replacement."""
    local=diff&region
    pool=diff&~region
    sham=np.zeros_like(pool)
    for l,h in np.argwhere(local.any(axis=-1)):
        k=int(local[l,h].sum())
        opts=np.flatnonzero(pool[l,h])
        if len(opts)<k: raise ValueError("no matched outside edits")
        sham[l,h,rng.choice(opts,k,replace=False)]=True
    return local,sham,pool&~sham


def arms(neg,pos,span,reps=REPS,seed=SEED):
    if neg.shape!=pos.shape or neg.sum()!=pos.sum() or neg.dtype!=bool or pos.dtype!=bool:
        raise ValueError("different budgets or mask geometry")
    start,end=span
    region=np.zeros(neg.shape[-1],dtype=bool)
    region[start:end]=True
    add=pos&~neg
    remove=neg&~pos
    rng=np.random.default_rng(seed)
    yield "neg",-1,neg
    yield "pos",-1,pos
    for rep in range(reps):
        plus,a,available_add=outside_match(add,region,rng)
        minus,b,available_drop=outside_match(remove,region,rng)
        excess=int(plus.sum())-int(minus.sum())
        same=np.zeros_like(neg)
        if excess:
            pool=available_drop if excess>0 else available_add
            same.flat[rng.choice(np.flatnonzero(pool),abs(excess),replace=False)]=True
        local=plus|minus|same
        sham=a|b|same
        assert not (sham&region).any()
        assert np.array_equal(local.sum(-1),sham.sum(-1))
        for name,base in (("neg",neg),("pos",pos)):
            test=base^local
            control=base^sham
            other=pos if name=="neg" else neg
            if not np.array_equal(test[...,region],other[...,region]): raise ValueError("region transfer")
            if not np.array_equal(control.sum(-1),test.sum(-1)) or test.sum()!=base.sum():
                raise ValueError("head-matched budget")
            yield name+"_local",rep,test
            yield name+"_sham",rep,control


def design():
    from needle_audit import locate,metrics,MEASURES
    row=sample()[ID]
    n,_,_,targets=locate(row,MODEL)
    [(k,v,spans)]=targets
    records=list(map(json.loads,dest(MODEL,SRC,row).read_text().splitlines()))
    ref={r["method"]:r for r in records}
    with np.load(ROOT/records[0]["mask_file"],allow_pickle=False) as f:
        d=f["masks"]
    neg,pos=[d[METHODS.index(name)] for name in (NEG,POS)]
    both=[dict(zip(MEASURES,metrics(m,n,spans)[0]))["joint_complete"] for m in (neg,pos)]
    if not np.array_equal(*both) or both[0].sum()!=6: raise ValueError("unexpected joint heads")
    masks=[np.unpackbits(m,axis=-1,bitorder="little",count=n+8).astype(bool) for m in (neg,pos)]
    plans=list(arms(*masks,spans["record"]))
    return row,n,ref,spans,plans


@torch.no_grad()
def run_dev(engine):
    row,n,ref,spans,plans=design()
    started=clock()
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    assert len(engine.prefix)+len(doc)==n and engine.nrest==8
    kv,_=prefill(engine.model,tensor([engine.prefix+doc]),False)
    kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    masks=torch.from_numpy(np.stack([m for _,_,m in plans])).cuda()
    pk=Packed(kv,masks,len(q)+row["max_new"],tensor([n+8]*len(plans)))
    assert pk.stored_bytes==ref[NEG]["kv_bytes"]*len(plans)
    texts,_,_=generate(engine.model,engine.tok,pk,q,row["max_new"])
    duration=clock()-started
    records=[]
    for (arm,rep,m),(pred,nt,stop) in zip(plans,texts,strict=True):
        source=0 if arm.startswith("neg") else 1
        old=plans[source][2]
        records.append(dict(id=ID,task=row["task"],arm=arm,rep=rep,seed=SEED,model=MODEL,gpu=engine.gpu,
              record=spans["record"],slots=int(m.sum()),swaps=int((m&~old).sum()),pred=pred,
              score=grade.score(row,pred),n_gen=nt,stopped=stop,query_visible_intervention=True,
              seconds_batch=duration,reference_text=ref[POS if source else NEG]["pred"]))
    name=RAW.with_suffix(".npz")
    name.parent.mkdir(parents=True,exist_ok=True)
    with name.with_suffix(".partial").open("wb") as f:
        np.savez(f,masks=np.packbits(masks.cpu().numpy(),axis=-1,bitorder="little"),n=n)
    name.with_suffix(".partial").replace(name)
    write_raw(RAW,records)
    print(time.ctime(),"local diagnostic",ID,round(duration,2),[r["score"] for r in records],flush=True)


def run_once(engine,out):
    import worker
    if RAW.exists() or not dest(MODEL,SRC,sample()[ID]).exists(): return
    with ExitStack() as locks:
        if not worker.acquire(locks,out,"local_"+ID) or RAW.exists(): return
        worker.checkpoint()
        run_dev(engine)


def report():
    if not RAW.exists(): return
    batch=list(map(json.loads,RAW.read_text().splitlines()))
    row,n,ref,spans,plans=design()
    with np.load(RAW.with_suffix(".npz")) as archive:
        masks=archive["masks"]
    scores={}
    for r,(arm,rep,m),bits in zip(batch,plans,masks,strict=True):
        assert r["arm"]==arm and r["rep"]==rep and r["score"]==grade.score(row,r["pred"])
        assert np.array_equal(bits,np.packbits(m,axis=-1,bitorder="little"))
        scores.setdefault(arm,[]).append(r["score"])
    stable=all(r["pred"]==r["reference_text"] for r in batch[:2])
    means={k:float(np.mean(v)) for k,v in scores.items()}
    data=dict(verified=len(batch),scores=means,replicates=REPS,same_text=stable,unique_documents=1)
    (OUT/"audit.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)


if __name__=="__main__": report()

