"""FP32 independent CPU rerun on early Qwen dev contexts. No GPU task is changed."""
from datetime import datetime
from pathlib import Path
from time import perf_counter
import argparse
import os

import torch
from safetensors.torch import save_file, safe_open
from transformers import AutoTokenizer, AutoModelForCausalLM
from devpanel import MODEL, ROOT, sample
from packed import local_model, template, pack_context, as_tuple
from rank_store import digest, load_scores
import restore

CACHE=ROOT/".cache"/"cpu_dev"
SCHEMA="fp32-sdpa-bf16-v1"


def now():return datetime.now().isoformat(timespec="seconds")


def enough():
    available=next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    if available<84*2**20:
        raise RuntimeError("insufficient CPU memory headroom")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":raise RuntimeError("CPU-only diagnostic")


def cases(block=0):
    if not 0<=block<5:raise ValueError("development panel only")
    docs=list(sample(block+1,block).values())
    priority=["qa_1","cwe","qa_2","fwe","niah_multikey_1","vt"]
    return sorted(docs,key=lambda row:priority.index(row["task"]) if row["task"] in priority else len(priority))


def load():
    enough()
    torch.set_num_interop_threads(1)
    t=perf_counter()
    path=local_model(MODEL)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation="sdpa",
                                             local_files_only=True).eval().requires_grad_(False)
    if model.device.type!="cpu" or model.dtype!=torch.float32:raise RuntimeError("FP32 model expected")
    print(now(),"FP32 Qwen ready",round(perf_counter()-t,2),"s",torch.get_num_threads(),"threads",flush=True)
    return tok,model


def path(row):
    if row["split"]!="dev":raise ValueError("refusing held-out data")
    return CACHE/(MODEL+"_"+row["id"]+".safetensors")


def inputs(tok,row):
    if row["split"]!="dev":raise ValueError("refusing held-out data")
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    scores={}
    for key in ("core","attic"):
        dest=ROOT/"results"/"ranks"/f"{MODEL}_{key}-dev_{row['id']}.npz"
        scores.update(load_scores(dest,MODEL,prefix,doc))
    # Some early core archives predate gradient scoring. The CPU study uses
    # just the two replay selectors and must never mix in an unpaired gradient arm.
    if not {"kvzip","attic"}<=scores.keys():raise ValueError("incomplete replay archives")
    scores.pop("kvgrad",None)
    return prefix,doc,scores


def read(row,prefix,doc):
    with safe_open(str(path(row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        if meta["schema"]!=SCHEMA or meta["digest"]!=digest(MODEL,prefix,doc):
            raise ValueError("different CPU source")
        d=f.get_tensor("rows")
    if d.shape!=(36,8,len(prefix)+len(doc)+8,2,128) or d.dtype!=torch.bfloat16:raise ValueError("unexpected geometry")
    return d


@torch.inference_mode()
def precompute(model,tok,adapter,row):
    enough()
    t=perf_counter()
    prefix,doc,scores=inputs(tok,row)
    del scores
    x=torch.tensor([prefix+doc])
    n=x.shape[1]
    print(now(),"start",row["id"],n,"positions",flush=True)
    cache=model.model(input_ids=x,use_cache=True).past_key_values
    tm=perf_counter()
    raw=as_tuple(restore.append(model,cache,adapter))
    image=torch.empty(len(raw),8,n+8,2,128,dtype=torch.bfloat16)
    for i,(k,v) in enumerate(raw):
        image[i,:,:,0]=k[0]
        image[i,:,:,1]=v[0]
    del cache,raw
    if not torch.isfinite(image).all():raise ArithmeticError("invalid cache")
    out=path(row)
    tmp=out.with_suffix(".partial")
    save_file({"rows":image},str(tmp),metadata=dict(schema=SCHEMA,digest=digest(MODEL,prefix,doc),
              time=now(),prefill_s=str(tm-t),model=MODEL,subject=row["id"]))
    tmp.replace(out)
    if not torch.equal(image,read(row,prefix,doc)):raise ArithmeticError("CPU reread")
    print(now(),"saved",row["id"],"prefill",round(tm-t,2),"total",round(perf_counter()-t,2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--block",type=int,default=0)
    parser.add_argument("--limit",type=int,default=13)
    cli=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    rows=[r for r in cases(cli.block)[:cli.limit] if not path(r).exists()]
    if not rows:return
    tokenizer=AutoTokenizer.from_pretrained(local_model(MODEL),local_files_only=True)
    for r in rows:inputs(tokenizer,r)
    print(now(),"validated archive pairs",len(rows),flush=True)
    del tokenizer
    tok,model=load()
    adapter=restore.prepare(model,MODEL)
    model.requires_grad_(False)
    for row in rows:
        if (ROOT/"PAUSE_CPU").exists():break
        precompute(model,tok,adapter,row)


if __name__=="__main__":main()

