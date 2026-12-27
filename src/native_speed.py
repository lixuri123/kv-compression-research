"""CPU attention-only measurements on all layers. Both native readers use one thread."""
from functools import lru_cache
import subprocess
import argparse
from hashlib import sha256
from statistics import median
from pathlib import Path
import os
import ctypes as ct
import json
import time
import torch
from direct_read import read,FLAGS,DirectDecode,build
from direct_serve import open_images
from direct_packets import output,MODELS,TASKS
from packed import ROOT,template,pack_context
from cpu_prefix import now,enough,cases
import cpu_replay_bank as bank
from pilot_report import put

SOURCE=Path(__file__).with_name("dense_read.cpp")
METHODS=("compact","selected_fp32","selected_bf16","full_fp32","full_bf16")


@lru_cache(maxsize=1)
def compile_dense():
    version=subprocess.check_output(["g++","--version"]).splitlines()[0]
    sig=sha256(SOURCE.read_bytes()+version+str(FLAGS).encode()).hexdigest()[:16]
    folder=ROOT/".cache"/"direct"/sig
    folder.mkdir(exist_ok=True,parents=True)
    lib=folder/"dense.so"
    if not lib.is_file():
        tmp=folder/f"dense-{os.getpid()}.so"
        subprocess.run(["g++",*FLAGS,str(SOURCE),"-o",str(tmp)],cwd=folder,check=True)
        tmp.replace(lib)
    fn=ct.CDLL(str(lib)).dense_decode
    ptr=ct.c_void_p
    fn.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ct.c_int,ct.c_int,ptr,ptr,ptr,ptr]
    fn.restype=ct.c_int
    return fn,sig


def dense(history,lengths,q,k,v):
    h=q.size(0)
    if (q.shape!=(h,4,1,128) or k.ndim!=3 or v.shape!=k.shape or k.size(0)!=h or k.size(2)!=128
        or history.ndim!=3 or history.shape[1:]!=(2,128) or lengths.shape!=(h,) or
        lengths.dtype!=torch.int32 or history.dtype not in (torch.float32,torch.bfloat16) or
        any(t.dtype!=torch.float32 for t in (q,k,v)) or any(not t.is_contiguous() or t.device.type!="cpu"
        for t in (q,k,v,history,lengths))):raise ValueError("invalid dense shape")
    fn,_=compile_dense()
    dest=torch.empty_like(q)
    err=fn(history.data_ptr(),len(history),history.element_size(),lengths.data_ptr(),h,k.size(1),
           q.data_ptr(),k.data_ptr(),v.data_ptr(),dest.data_ptr())
    if err:raise ValueError(("native reader rejected request",err))
    return dest


class Track:
    def __init__(self,inner,collection):
        self.inner=inner
        self.collection=collection

    def apply(self,q,k,v,step,out):
        self.inner.apply(q,k,v,step,out)
        if len(step)<1 or int(step[0])!=0:raise ValueError("one forward")
        self.collection.append((q[:,:,-1:].contiguous(),k.contiguous(),v.contiguous(),out[:,:,-1:].contiguous()))


def schedule(image,captured,full,repeats=15):
    # The q from the actual 64x path is fixed for all methods. Dense controls
    # represent the same compressed positions or the uncompressed body.
    layers,heads,n=full.shape[:3]
    if len(captured)!=layers:raise ValueError("missing layers")
    ks=image.lengths.new_full((heads,),n)
    states,counts=image.rows(torch.float32)
    chunks=states.split(counts.sum(-1).tolist())
    fns=[]
    errs=[]
    for layer,(q,k,v,reference) in enumerate(captured):
        x=chunks[layer].contiguous()
        y=x.bfloat16()
        body=full[layer].reshape(-1,2,128).contiguous()
        big=body.float()
        sz=counts[layer].int().contiguous()
        calls=[(read,(image,layer,q,k,v,k.size(1)-1)),
               (dense,(x,sz,q,k,v)),(dense,(y,sz,q,k,v)),
               (dense,(big,ks,q,k,v)),(dense,(body,ks,q,k,v))]
        a,b,c,d,e=[fn(*z) for fn,z in calls]
        err=float(torch.stack([(a-b).abs().max(),(a-reference).abs().max()]).max())/max(float(b.abs().max()),1.)
        if err>=.0002 or not torch.equal(d,e):raise ValueError(("different read",layer,err))
        errs.append(err)
        fns.append(calls)
    # Each timing sweeps the complete history in ascending layer order. Cyclic
    # order gives every algorithm one turn in every position per five rounds.
    samples={name:[] for name in METHODS}
    for step in range(5+repeats):
        for j in range(len(METHODS)):
            order=(step+j)%len(METHODS)
            t0=time.perf_counter_ns()
            for layer in fns:
                fn,z=layer[order]
                fn(*z)
            dt=(time.perf_counter_ns()-t0)/1e6
            if step>=5:samples[METHODS[order]].append(dt)
    times={key:median(times) for key,times in samples.items()}
    return dict(samples_ms=samples,median_ms=times,max_error=max(errs),
             persistent=[image.size,states.nbytes,states.nbytes//2,full.numel()*4,full.numel()*2],
             tail=captured[0][1].size(1),launches=layers,seeded="64x direct last prediction")


@torch.inference_mode()
def run(name,task,model,tok):
    enough()
    row=next(r for r in cases(0) if r["task"]==task)
    spec,images=open_images(name,task)
    path=output(name,task,"direct")
    served=json.loads(path.read_text())
    result=served["answers"][0]
    if result["factor"]!=64 or result["sha"]!=spec["images"][0]["sha"]:
        raise ValueError("unexpected response")
    ids=spec["prompt"]+result["tokens"][:-1]
    s=DirectDecode([images[0]],len(ids))
    inputs=[]
    for i,group in enumerate(s.layers):group[0]=Track(group[0],inputs)
    logits=s.forward(model,torch.tensor([ids]))
    same=int(logits[0].argmax())==result["tokens"][-1]
    del s,logits
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    body,meta=bank.read(name,row,prefix,doc)
    if meta["digest"]!=spec["source"]:raise ValueError("different body")
    prior=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        res=schedule(images[0],inputs,body["rows"][:,:,:-8])
    finally:torch.set_num_threads(prior)
    rec=dict(**res,model=name,task=task,answer_end=same,signature=sha256(path.read_bytes()).hexdigest(),
             compiler=[build()[1].parent.name,compile_dense()[1]],threads=1)
    put(output(name,task,"speed"),json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(now(),name,task,res["median_ms"],flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    name=cli.parse_args().model
    jobs=[t for t in TASKS if output(name,t,"direct").exists() and not output(name,t,"speed").exists()]
    if not jobs:return
    model,tok=bank.load(name)
    for task in jobs:
        if (ROOT/"PAUSE_CPU").exists():return
        run(name,task,model,tok)


if __name__=="__main__":main()
