"""Context-only controls for the paired Qwen/Llama FP32 CPU experiments."""
from datetime import datetime
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import time
import logging

import torch
from safetensors.torch import safe_open,save_file
from transformers import AutoModelForCausalLM,AutoTokenizer

import cpu_prefix
from cpu_prefix import enough,now
from packed import QWEN,LLAMA,ROOT,local_model,template,pack_context,pack_ids,as_tuple
import query_scores as qs
from rank_store import digest
import restore

BASE=ROOT/".cache"/"cpu_replay"
AUDIT=ROOT/"results"/"cpu_replay"
MODELS=(QWEN,LLAMA)
logging.getLogger("kvpress.presses.kvzip_press").setLevel(logging.ERROR)


def revision():
    h=hashlib.sha256()
    for k in ("cpu_replay_bank","cpu_prefix","query_scores","packed","rank_store","restore","devpanel"):
        h.update(Path(__file__).with_name(k+".py").read_bytes())
    for f in ("presses/kvzip_press.py","utils.py"):
        h.update((ROOT/"third_party"/"kvpress"/"kvpress"/f).read_bytes())
    return h.hexdigest()


def path(name,row):
    if row["split"]!="dev" or name not in MODELS: raise ValueError("development only")
    return BASE/name/(row["id"]+".safetensors")


def read(name,row,prefix,doc):
    with safe_open(str(path(name,row)),framework="pt",device="cpu") as f:
        meta=f.metadata()
        if meta["id"]!=row["id"] or meta["signature"]!=revision() or meta["model"]!=name or meta["split"]!="dev":
            raise ValueError("study changed")
        if meta["digest"]!=digest(name,prefix,doc):raise ValueError("document or template mismatch")
        x={k:f.get_tensor(k) for k in f.keys()}
    l,h,n=(36 if name==QWEN else 32),8,len(prefix)+len(doc)
    if set(x)!={"rows","kvzip","learned","plain"} or x["rows"].shape!=(l,h,n+8,2,128):
        raise ValueError("missing rows")
    for k,v in x.items():
        if k!="rows" and v.shape!=(l,h,n):raise ValueError("rank dimensions")
        if k=="rows" and v.dtype!=torch.bfloat16:raise ValueError("raw storage must be bf16")
        if not torch.isfinite(v).all():raise ValueError("nonfinite scores or storage")
    return x,meta


def load(name):
    enough()
    torch.set_num_interop_threads(1)
    t=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(local_model(name),dtype=torch.float32,
        attn_implementation="sdpa",local_files_only=True).eval().requires_grad_(False)
    if model.dtype!=torch.float32 or model.device.type!="cpu":raise ValueError("CPU float32")
    print(now(),name,"ready",round(time.perf_counter()-t,2),torch.get_num_threads(),"threads",flush=True)
    return model,tok


def native_kv(dense):
    return tuple((layer[None,:,:,0].float().contiguous(),layer[None,:,:,1].float().contiguous()) for layer in dense)


def collect(past,n):
    rows=torch.empty(len(past),8,n,2,128,dtype=torch.bfloat16)
    for i,(k,v) in enumerate(past):
        rows[i,:,:,0]=k[0]
        rows[i,:,:,1]=v[0]
    return rows


@torch.inference_mode()
def run(name,row,model,tok,adapter,grams,signature):
    enough()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    ids=torch.tensor([prefix+doc])
    n=ids.size(1)
    t=time.perf_counter()
    print(now(),name,row["id"],"prefill",n,flush=True)
    reuse=name==QWEN and cpu_prefix.path(row).is_file()
    if reuse:
        source=cpu_prefix.read(row,prefix,doc)[:,:,:n]
    else:
        source=collect(as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values),n)
    kv=native_kv(source)
    pre=time.perf_counter()
    print(now(),row["id"],"KVzip+ FP32",round(pre-t,1),"preparation s",flush=True)
    replay=qs.reconstruct(model,tok,ids,prefix,suffix,kv,grams)
    second=time.perf_counter()
    status=pack_ids("\n\nRepeat the previous context exactly.",tok)+suffix
    prompt=status[:8]
    control,_=qs.gather(model,kv,adapter,grams,prompt)
    del _
    third=time.perf_counter()
    score,aug=qs.gather(model,kv,adapter,grams)
    end=time.perf_counter()
    filled=collect(aug,n+8)
    if not torch.equal(filled[:,:,:n],source):raise ArithmeticError("prefix mutation")
    meta=dict(model=name,id=row["id"],split="dev",schema="cpu-context-1",n=str(n),
              digest=digest(name,prefix,doc),signature=signature,read_time=now(),
              cached=str(reuse),prefix=str(len(prefix)),control=" ".join(map(str,prompt)),start=str(t),
              context_s=str(pre-t),replay_s=str(second-pre),control_s=str(third-second),learned_s=str(end-third),
              threads=str(torch.get_num_threads()))
    dst=path(name,row)
    tmp=dst.with_suffix(".partial")
    save_file(dict(rows=filled,kvzip=replay.contiguous(),learned=score,plain=control),str(tmp),metadata=meta)
    tmp.replace(dst)
    x,m=read(name,row,prefix,doc)
    if not torch.equal(x["rows"],filled) or not torch.equal(x["kvzip"],replay) or m!=meta:raise ArithmeticError("readback")
    print(now(),name,row["id"],"saved prefill/reh/ctrl/learned",
          [round(q,2) for q in (pre-t,second-pre,third-second,end-third)],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--block",type=int,default=0)
    parser.add_argument("--limit",type=int,default=13)
    parser.add_argument("--tasks",nargs="+")
    args=parser.parse_args()
    rows=cpu_prefix.cases(args.block)
    if args.tasks:
        bykey={r["task"]:r for r in rows}
        rows=[bykey[k] for k in dict.fromkeys(args.tasks)]
    dest=BASE/args.model
    dest.mkdir(parents=True,exist_ok=True)
    jobs=[r for r in rows[:args.limit] if not path(args.model,r).exists()]
    signature=revision()
    print(now(),args.model,args.block,len(jobs),"bank",signature,flush=True)
    if not jobs:return
    model,tok=load(args.model)
    grams=qs.base_grams(model)
    adapter=restore.prepare(model,args.model)
    model.requires_grad_(False)
    for r in jobs:
        if (ROOT/"PAUSE_CPU").exists():return
        if signature!=revision():raise ValueError("CPU code changed")
        run(args.model,r,model,tok,adapter,grams,signature)


if __name__=="__main__":main()

