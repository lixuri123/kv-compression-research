"""Fixed GPU score archives and a separate CPU execution for precision-allocation tests."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import numpy as np

import codec
from compact_rules import combined
from candidates import normalized,select
from cpu_decode import Store,CPUDecode,generate,prefix_compare
import cpu_prefix
from cpu_prefix import now
from devpanel import ROOT,MODEL,STAGES,HOSTS
from packed import template,pack_ids,as_cache
import grade
import mixed_bits

OUT=ROOT/"results"/"precision_cpu"
PROBES=("kvzip","attic","joint")
RULES={"kvzip":("risk",),"attic":("risk",),"joint":mixed_bits.MODES}
BRANCHES=["full","kvzip.base","attic.base"]
for source in PROBES:
    BRANCHES.extend(source+"."+k for k in ("ceiling","flat",*RULES[source]))
PRIMARY="joint.risk"


def revision():
    h=hashlib.sha256()
    for name in ("precision_cpu","cpu_decode","cpu_prefix","mixed_bits","codec","compact_rules",
                 "candidates","restore","grade","rank_store","devpanel","packed"):
        h.update(Path(__file__).with_name(name+".py").read_bytes())
    return h.hexdigest()


def archived(row,source,n):
    path=ROOT/"results"/"masks"/f"{MODEL}_{STAGES[source]}_{row['id']}.npz"
    with np.load(path,allow_pickle=False) as f:
        tag=f"{row['id']}:{HOSTS[source]}:0.05:base"
        ix=f["fields"].tolist().index(tag)
        if int(f["n"])!=n:raise ValueError("prefix changed")
        mask=torch.from_numpy(np.unpackbits(f["masks"][ix],axis=-1,count=n+8,bitorder="little")).bool()
    if not (mask[...,-8:].all() and mask[...,:4].all() and int(mask.sum())==round(n*.05)*mask.size(0)*mask.size(1)):
        raise ValueError("unusable archive")
    return mask


def bits(t):
    return np.packbits(t.cpu().numpy(),axis=-1,bitorder="little")


def unpack(image,mask):
    raw=image.serialize()
    copy=type(image).parse(raw)
    if len(raw)!=image.size or not all(torch.equal(a,b) for a,b in zip(image.parts(),copy.parts(),strict=True)):
        raise ValueError("serialization")
    values,counts=copy.rows()
    if not torch.equal(counts,mask.sum(-1)+8):raise ValueError("head count")
    return Store(values,counts,mask.size(-1)+8),hashlib.sha256(raw).hexdigest()


def matrix(scores,dense,baselines):
    """No fields from the downstream question or generated continuation."""
    l,h,dlen,_,_=dense.shape
    n=dlen-8
    fullsize=n*l*h*codec.BPS
    cap=min(round(.05*n)*l*h*codec.BPS,fullsize//20)
    slots=codec.Spec().slots(n,l,h,8,cap)+l*h*4
    normalized_scores={s:normalized(v,slots) for s,v in scores.items()}
    a,z=normalized_scores["attic"],normalized_scores["kvzip"]
    conflict=(a-z).abs()/(a+z).clamp_min(1e-12)
    normalized_scores["joint"]=combined(a,z)
    stores={}
    views={}
    accounting={}
    refs={}
    def record(label,storage,size=None,host=None,**kw):
        stores[label]=storage
        refs[label]=host or label
        accounting[label]=dict(payload=size if size is not None else storage.rows.nbytes,
                slot_count=len(storage.rows),full_bytes=fullsize,storage_cap=cap,**kw)
    record("full",Store(dense[:,:,:n].reshape(-1,2,128),torch.full((l,h),n),n))
    for key in PROBES[:2]:
        mask=baselines[key]
        views[key+"_base"]=bits(mask)
        record(key+".base",Store(dense[mask],mask.sum(-1),dlen))
    for key in PROBES:
        rank=normalized_scores[key]
        mask=select(rank,slots)
        views[key]=bits(mask)
        exact=torch.nn.functional.pad(mask,(0,8),value=True)
        upper=key+".ceiling"
        record(upper,Store(dense[exact],exact.sum(-1),dlen))
        image=codec.encode(dense,mask,8,codec.Spec(),cap)
        view,sha=unpack(image,mask)
        record(key+".flat",view,image.size,upper,hash=sha)
        for kind,packed,hi,detail in mixed_bits.images(dense,mask,8,cap,rank,conflict,RULES[key]):
            view,sha=unpack(packed,mask)
            if view.rows.shape!=stores[upper].rows.shape:raise ValueError("position drift")
            views[key+"_"+kind]=bits(hi)
            record(key+"."+kind,view,packed.size,upper,hash=sha,**detail)
    if list(stores)!=BRANCHES:raise ValueError("unexpected CPU branches")
    reference=[BRANCHES.index(refs[k]) for k in BRANCHES]
    return list(stores.values()),accounting,views,reference


def check_full(model,store,q):
    l,h=store.counts.shape
    if not torch.all(store.counts==store.start):raise ValueError("full expected")
    values=store.rows.reshape(l,h,store.start,2,128).float()
    state=as_cache(tuple((v[None,:,:,0],v[None,:,:,1]) for v in values))
    return model(input_ids=torch.tensor([q]),past_key_values=state,use_cache=True,logits_to_keep=1).logits[0,-1]


@torch.inference_mode()
def run(model,tok,row,rev):
    cpu_prefix.enough()
    start=time.perf_counter()
    prefix,doc,scores=cpu_prefix.inputs(tok,row)
    d=cpu_prefix.read(row,prefix,doc)
    n=len(prefix)+len(doc)
    base={k:archived(row,k,n) for k in PROBES[:2]}
    stores,stats,views,refs=matrix(scores,d,base)
    print(now(),"assembled",row["id"],len(stores),"branches",round(time.perf_counter()-start,2),flush=True)
    del d,base,scores
    # Every byte and every allocation has been fixed before this boundary.
    q=pack_ids(row["question"],tok)+template(tok)[1]+pack_ids(row["answer_prefix"],tok)
    room=len(q)+row["max_new"]
    verify=check_full(model,stores[0],q)
    pk=CPUDecode(stores,room)
    print(now(),"begin free generation",row["id"],"input",len(q),flush=True)
    answers,gap=generate(model,tok,pk,q,row["max_new"],verify=verify)
    print(now(),"greedy",row["id"],[len(x[1]) for x in answers],"gap",gap,flush=True)
    pk.at=0  # First forward overwrites all question and Full-prefix slots.
    trace=prefix_compare(model,pk,q,answers[0][1],refs)
    if trace[0,:,3].mean()<.95:raise ArithmeticError("Full answer unstable during teacher forcing")
    elapsed=time.perf_counter()-start
    results=[]
    for i,(pred,ids,stopped) in enumerate(answers):
        name=BRANCHES[i]
        fx=trace[i].mean(0).tolist()
        results.append(dict(id=row["id"],model=MODEL,split=row["split"],task=row["task"],cpu_revision=rev,
                arm=name,pred=pred,tokens=ids,stopped=stopped,score=grade.score(row,pred),n=n,extra=8 if i else 0,
                kl_full=fx[0],kl_ref=fx[1],nll=fx[2],agreement=fx[3],ref=BRANCHES[refs[i]],
                first_token_max_error=gap,wall=elapsed,**stats[name]))
    dst=OUT/"traces"/(row["id"]+".npz")
    with dst.with_suffix(".partial").open("wb") as f:
        np.savez(f,trace=trace.numpy(),methods=np.asarray(BRANCHES),**views)
    dst.with_suffix(".partial").replace(dst)
    path=OUT/"raw"/(row["id"]+".jsonl")
    path.with_suffix(".partial").write_text("".join(json.dumps(d,ensure_ascii=False,allow_nan=False)+"\n" for d in results))
    path.with_suffix(".partial").replace(path)
    print(now(),"committed",row["id"],round(elapsed,2),[round(x["score"],3) for x in results],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--block",type=int,default=0)
    parser.add_argument("--limit",type=int,default=13)
    parser.add_argument("--wait",type=int,default=1500)
    cli=parser.parse_args()
    for sub in ("traces","raw"):(OUT/sub).mkdir(parents=True,exist_ok=True)
    rev=revision()
    jobs=[r for r in cpu_prefix.cases(cli.block)[:cli.limit] if not (OUT/"raw"/(r["id"]+".jsonl")).exists()]
    print(now(),"cpu precision",len(jobs),rev,flush=True)
    if not jobs:return
    tok,model=cpu_prefix.load()
    for row in jobs:
        if (ROOT/"PAUSE_CPU").exists():return
        t=time.monotonic()
        print(now(),"read",row["id"],flush=True)
        while not cpu_prefix.path(row).is_file():
            if time.monotonic()-t>cli.wait:raise TimeoutError(row["id"])
            if (ROOT/"PAUSE_CPU").exists():return
            time.sleep(12)
        if rev!=revision():raise RuntimeError("code changed during CPU trial")
        run(model,tok,row,rev)


if __name__=="__main__":main()

