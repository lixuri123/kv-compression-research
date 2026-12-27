"""2^4 split of a single within-record counterfactual; no claim of cross-document transfer."""
import json
from contextlib import ExitStack
from statistics import mean
import time

import numpy as np
import torch

import grade
import restore
from devpanel import MODEL, sample
from joint import write_raw
import local_probe as lp
from packed import pack_context, pack_ids, as_cache, as_tuple, clock, tensor, Packed, generate
from scoring import prefill

NAMES=["entity","separator","value","surround"]
FINE_NAMES=["prefix","copula","colon","period"]
SEED=122730
RAW=lp.OUT/(lp.ID+"_parts.jsonl")
DETAIL=lp.OUT/(lp.ID+"_detail.jsonl")


def design(fine=False):
    first=json.loads(lp.RAW.read_text().splitlines()[0])
    with np.load(lp.RAW.with_suffix(".npz")) as f:
        n=int(f["n"])
        endpoints=np.unpackbits(f["masks"][:2],axis=-1,count=n+8,bitorder="little").astype(bool)
    lo,hi=first["record"]
    if (lo,hi,n)!=(1390,1412,3811): raise ValueError("wrong registered example")
    positions=np.arange(n+8)-lo
    groups=np.full(n+8,-1)
    groups[(positions>=0)&(positions<22)]=3
    groups[lo+7:lo+11]=0
    groups[lo+11:lo+14]=1
    groups[lo+14:lo+21]=2
    if fine:
        # Recombine only the regions that interacted. Keep the entity and value
        # fixed to the background, keep every outside compensation off the record.
        groups[:]=-1
        groups[lo:lo+7]=0
        groups[lo+11]=1
        groups[lo+12:lo+14]=2
        groups[lo+21]=3
    exterior=(positions<0)|(positions>=22)
    diff=endpoints[1]^endpoints[0]
    for rep in range(2):
        rng=np.random.default_rng(SEED+rep+int(fine)*2)
        take=[rng.permutation(np.flatnonzero((m&diff)&exterior)) for m in endpoints]
        for side,base in enumerate(endpoints):
            for code in range(16):
                activate=np.array([(code>>i)&1 for i in range(4)],bool)
                target=(groups>=0)&(activate[groups]!=side)
                mask=base^(diff&target)
                excess=int(mask.sum())-int(base.sum())
                if excess:
                    # Drop from positions unique to the current outer context, or add from the other one.
                    donors=take[side if excess>0 else 1-side][:abs(excess)]
                    mask.flat[donors]=excess<0
                assert mask.sum()==base.sum()
                for j in range(4):
                    inside=groups==j
                    assert np.array_equal(mask[...,inside],endpoints[int(activate[j])][...,inside])
                yield (rep,side,code,excess,mask)


@torch.no_grad()
def run(engine,fine=False):
    t=clock()
    row=sample()[lp.ID]
    doc=pack_context(row["context"],engine.tok,engine.prefix)
    n=len(engine.prefix)+len(doc)
    path=DETAIL if fine else RAW
    plans=list(design(fine))
    assert n==3811 and len(plans)==64
    kv,_=prefill(engine.model,tensor([engine.prefix+doc]),False)
    kv=as_tuple(restore.append(engine.model,as_cache(kv),engine.adapter))
    q=pack_ids(row["question"],engine.tok)+engine.suffix+pack_ids(row["answer_prefix"],engine.tok)
    m=np.stack([p[-1] for p in plans])
    pk=Packed(kv,torch.from_numpy(m).cuda(),len(q)+row["max_new"],tensor([n+8]*len(m)))
    assert pk.stored_bytes==len(m)*55008*engine.nbytes
    texts,_,_=generate(engine.model,engine.tok,pk,q,row["max_new"])
    elapsed=clock()-t
    records=[]
    for plan,(pred,k,ended) in zip(plans,texts,strict=True):
        rep,side,code,excess,_=plan
        records.append(dict(id=lp.ID,arm=code,outer=side,rep=rep,excess=excess,pred=pred,n_gen=k,
                       stopped=ended,score=grade.score(row,pred),elapsed=elapsed,model=MODEL,gpu=engine.gpu,
                       diagnostic=True,slots=55008,visible_target=True))
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f,masks=np.packbits(m,axis=-1,bitorder="little"),n=n)
    path.with_suffix(".part").replace(path.with_suffix(".npz"))
    write_raw(path,records)
    print(time.ctime(),"detail" if fine else "parts",lp.ID,"s",round(elapsed,2),"pattern",
          "".join(str(int(r["score"])) for r in records),flush=True)
    report(fine)


def run_once(engine,out,fine=False):
    import worker
    path=DETAIL if fine else RAW
    if path.exists() or not lp.RAW.exists(): return
    if fine and not (lp.OUT/"parts_audit.json").exists(): return
    with ExitStack() as locks:
        if not worker.acquire(locks,out,path.stem) or path.exists(): return
        worker.checkpoint()
        run(engine,fine)


def report(fine=False):
    path=DETAIL if fine else RAW
    rows=list(map(json.loads,path.read_text().splitlines()))
    src=list(map(json.loads,lp.RAW.read_text().splitlines()))[:2]
    with np.load(path.with_suffix(".npz")) as f:
        masks=f["masks"]
    row=sample()[lp.ID]
    scores={}
    for r,mask,plan in zip(rows,masks,design(fine),strict=True):
        rep,side,code,excess,m=plan
        assert (r["rep"],r["outer"],r["arm"],r["excess"])==(rep,side,code,excess)
        assert grade.score(row,r["pred"])==r["score"]
        assert np.array_equal(mask,np.packbits(m,axis=-1,bitorder="little"))
        scores[rep,side,code]=r["score"]
        if code in (0,15) and side==code//15:
            assert r["pred"]==src[side]["pred"]
    data={}
    for j,name in enumerate(FINE_NAMES if fine else NAMES):
        effect=[scores[rep,side,code|(1<<j)]-s for (rep,side,code),s in scores.items() if not code&(1<<j)]
        data[name]=dict(mean=mean(effect),positive=sum(x>0 for x in effect),negative=sum(x<0 for x in effect))
    data["rows"]=[dict(rep=k,outer=s,outcomes=[scores[k,s,i] for i in range(16)]) for k in range(2) for s in range(2)]
    data["verified"]=len(rows)
    data["independent_documents"]=1
    path=lp.OUT/("detail_audit.json" if fine else "parts_audit.json")
    path.write_text(json.dumps(data,indent=2)+"\n")
    print(data)


if __name__=="__main__":
    report()
    if DETAIL.exists(): report(True)

