"""Build the post-prefill state for matched RestoreKV and calibrated quantization."""
import hashlib
from pathlib import Path
import time
import json
import torch
from safetensors.torch import save_file,safe_open
from packed import ROOT,template,pack_context,pack_ids,as_tuple,as_cache
from cpu_prefix import enough,now,cases
import cpu_replay_bank as bank
import replay_moments as moments
from plain_adapter import original_pass,prepare_two,OUT
import plain_adapter
import query_scores
import restore
from candidates import select
from rank_store import digest

BASE=ROOT/".cache"/"fit_bank"


def signature():
    h=hashlib.sha256(bank.revision().encode())
    for filename in ("fit_bank","replay_moments","plain_adapter","vector_codec","codec","candidates"):
        h.update(Path(__file__).with_name(filename+".py").read_bytes())
    return h.hexdigest()


def path(name,row):
    if row["split"]!="dev" or name not in bank.MODELS:raise ValueError("restricted to development")
    return BASE/name/(row["id"]+".safetensors")


def read(name,row,prefix,doc):
    with safe_open(str(path(name,row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        if (meta["version"],meta["digest"],meta["id"],meta["model"])!=(
              signature(),digest(name,prefix,doc),row["id"],name):raise ValueError("source changed")
        obj={k:f.get_tensor(k) for k in f.keys()}
    n=len(prefix)+len(doc)
    l,h=(36 if name==bank.QWEN else 32),8
    if meta["base"]=="external":
        src,ref=bank.read(name,row,prefix,doc)
        if ref["signature"]!=meta["parent"]:raise ValueError("prefix mismatch")
        obj["rows"]=src["rows"]
    if (set(obj)!={*moments.FIELDS,"rows","original"} or obj["rows"].shape!=(l,h,n+8,2,128)
        or obj["original"].shape!=(l,h,8,2,128)):raise ValueError("shape")
    for k,v in obj.items():
        if k in ("rows","original"):
            if v.dtype!=torch.bfloat16:raise ValueError("BF16 history")
        elif v.shape!=(l,h,n) or v.dtype!=torch.float32:raise ValueError("map dimensions")
        if not v.isfinite().all():raise ValueError("nonfinite")
    if not torch.all((obj["scale"]>=.75)&(obj["scale"]<=1.35)):raise ValueError("scale bounds")
    return obj,meta


def prepared(model,name):
    grams=query_scores.base_grams(model)
    plus,orig=prepare_two(model,name)
    return grams,plus,orig


@torch.inference_mode()
def build(name,row,model,tok,resources,rev):
    enough()
    if path(name,row).exists():return
    grams,plus,original=resources
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    ids=torch.tensor([prefix+doc])
    n=ids.size(1)
    t=time.monotonic()
    reuse=bank.path(name,row).is_file()
    print(now(),name,row["id"],"fit prefix",n,reuse,flush=True)
    if reuse:
        ref,source=bank.read(name,row,prefix,doc)
        values=ref["rows"][:,:,:n]
    else:
        values=bank.collect(as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values),n)
    pre=time.monotonic()
    base=bank.native_kv(values)
    maps=moments.compute(model,tok,ids,prefix,suffix,base,grams)
    replay=time.monotonic()
    reg=original_pass(model,as_cache(base),original)
    maps["original"]=bank.collect(tuple((k[:,:,-8:],v[:,:,-8:]) for k,v in as_tuple(reg)),8)
    del reg
    plain=time.monotonic()
    delta,match,tail=0.,1.,0.
    augmented=restore.append(model,as_cache(base),plus)
    new=bank.collect(as_tuple(augmented),n+8)
    if not torch.equal(new[:,:,:n],values):raise ArithmeticError("prefix drift")
    if reuse:
        # Detect accidental use of one adapter for both branches and mistimed score hooks.
        p=ref["kvzip"];q=maps["plus"]
        delta=float((q-p).norm()/p.norm())
        slots=round(n/16)*p.shape[0]*p.shape[1]
        match=float((select(p,slots)&select(q,slots)).sum())/slots
        tail=float((ref["rows"][:,:,n:].float()-new[:,:,n:].float()).norm()/new[:,:,n:].float().norm())
        if delta>.002 or match<.998 or tail>.003:raise ArithmeticError(("reference drift",delta,match,tail))
    else:maps["rows"]=new
    changed=float((maps["original"].float()-new[:,:,n:].float()).norm()/new[:,:,n:].float().norm())
    if changed<.01:raise ArithmeticError("identical restoration outputs")
    end=time.monotonic()
    meta=dict(id=row["id"],digest=digest(name,prefix,doc),model=name,version=rev,
              base="external" if reuse else "internal",parent=bank.revision() if reuse else "",
              n=str(n),delta=str(delta),match=str(match),tail=str(tail),changed=str(changed),
              elapsed=json.dumps([pre-t,replay-pre,plain-replay,end-plain]))
    dest=path(name,row)
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(".part")
    save_file({k:v.contiguous() for k,v in maps.items()},str(tmp),metadata=meta)
    tmp.replace(dest)
    print(now(),name,row["id"],"replay saved",round(end-t,1),round(delta,6),
          round(match,6),round(tail,6),round(changed,3),flush=True)


def main():
    import argparse
    from devpanel import sample
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=bank.MODELS)
    cli.add_argument("--blocks",nargs="+",type=int,default=[0])
    cli.add_argument("--limit",type=int,default=650)
    args=cli.parse_args()
    name=args.model
    work=[]
    for b in dict.fromkeys(args.blocks):
        if b in (2,3,4) or not 0<=b<20:raise ValueError("do not overlap the new replication or validation sets")
        docs=cases(b) if b<=1 else list(sample(b+1,b).values())
        work.extend(r for r in docs if not path(name,r).exists())
    if not work:return
    ver=signature()
    print(now(),name,"new fit",ver,len(work),flush=True)
    model,tok=bank.load(name)
    setup=prepared(model,name)
    print(now(),name,"dual adapter verified",flush=True)
    for row in work[:args.limit]:
        if (ROOT/"PAUSE_CPU").is_file():return
        if not signature()==ver:raise ValueError("changed replay")
        build(name,row,model,tok,setup,ver)


if __name__=="__main__":main()
