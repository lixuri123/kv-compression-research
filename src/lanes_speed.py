"""Head-group SIMD readout, compared against a dense kernel with the same instructions."""
from statistics import median
from pathlib import Path
from hashlib import sha256
import time
import argparse
import json

import torch
import lanes
import native_speed as ns
from cpu_prefix import enough,now,cases
from packed import template,pack_context,ROOT
from direct_serve import open_images
from direct_packets import output,MODELS,TASKS
from direct_read import DirectDecode
from pilot_report import put


METHODS=("generic","simd","selected","full")


def version():
    h=sha256()
    for f in ("lanes_speed.py","lanes.py","read_lanes.cpp","native_speed.py","read_compact.cpp","direct_read.py"):
        h.update(Path(__file__).with_name(f).read_bytes())
    return h.hexdigest()


def bench(image,inputs,body,count=16):
    layers,heads,n=body.shape[:3]
    lengths=torch.full((heads,),n,dtype=torch.int32)
    if len(inputs)!=layers:raise ValueError("missing captures")
    expanded,c=image.rows(torch.float32)
    exact=expanded.split(c.sum(-1).tolist())
    calls=[];errors=[];dense_err=[]
    for idx,(q,k,v,truth) in enumerate(inputs):
        sz=c[idx].int().contiguous()
        hit=exact[idx].bfloat16().contiguous()
        allkv=body[idx].reshape(-1,2,128).contiguous()
        t=k.size(1)
        params=[(ns.read,(image,idx,q,k,v,t-1)),(lanes.packed,(image,idx,q,k,v,t)),
                (lanes.dense,(hit,sz,q,k,v,t)),(lanes.dense,(allkv,lengths,q,k,v,t))]
        orig,simd,lo,hi=[fn(*arg) for fn,arg in params]
        fp=lanes.dense(exact[idx],sz,q,k,v,t)
        ref=ns.dense(allkv,lengths,q,k,v)
        ref2=ns.dense(hit,sz,q,k,v)
        def err(x,y):
            if not (x.isfinite().all() and y.isfinite().all()):raise ArithmeticError("nonfinite read")
            return float((x-y).abs().amax()/y.abs().amax().clamp_min(1.))
        errors.append(max(err(simd,truth),err(simd,orig),err(simd,fp)))
        dense_err.append(max(err(lo,ref2),err(hi,ref)))
        if max(errors+dense_err)>.0002:raise ArithmeticError((idx,errors[-1],dense_err[-1]))
        calls.append(params)
    if len(METHODS)!=4 or count%4:raise ValueError("unbalanced cycles")
    times={k:[] for k in METHODS}
    for rep in range(count+4):
        for j in range(4):
            i=(rep+j)%4
            start=time.perf_counter_ns()
            for group in calls:
                f,a=group[i]
                result=f(*a)
            dt=(time.perf_counter_ns()-start)/1e6
            if rep>=4:times[METHODS[i]].append(dt)
    return dict(timings=times,medians={k:median(v) for k,v in times.items()},
                max_read=max(errors),max_dense=max(dense_err),layers=layers,context=n,tail=t,
                sizes=[image.size,image.size,expanded.numel()*2,body.numel()*2])


@torch.inference_mode()
def measured(name,task,model,tok):
    enough()
    row=next(r for r in cases() if r["task"]==task)
    spec,images=open_images(name,task)
    path=output(name,task,"direct")
    data=json.loads(path.read_text())
    result=data["answers"][0]
    if result["factor"]!=64 or result["sha"]!=spec["images"][0]["sha"]:
        raise ValueError("unmatched 64x conditions")
    ids=spec["prompt"]+result["tokens"][:-1]
    graph=DirectDecode(images[:1],len(ids))
    captures=[]
    for group in graph.layers:group[0]=ns.Track(group[0],captures)
    logits=graph.forward(model,torch.tensor([ids]))
    same=int(logits[0].argmax())==result["tokens"][-1]
    del graph
    prefix,_=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    body,meta=ns.bank.read(name,row,prefix,doc)
    if meta["digest"]!=spec["source"]:raise ValueError("mismatched body")
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rec=bench(images[0],captures,body["rows"][:,:,:-8])
    finally:
        torch.set_num_threads(old)
    rec.update(model=name,id=row["id"],task=task,answer_end=same,threads=1,
               source=sha256(path.read_bytes()).hexdigest(),revision=version(),
               build=lanes.compile_code()[2])
    put(output(name,task,"lanes"),json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(now(),name,task,rec["medians"],rec["max_read"],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=MODELS)
    ap.add_argument("--reference",action="store_true")
    args=ap.parse_args()
    name=args.model
    pending=[task for task in TASKS if not output(name,task,"lanes").exists() or
             args.reference and not output(name,task,"speed").exists()]
    if not pending:return
    print(now(),name,"build",lanes.compile_code()[2],version(),flush=True)
    model,tok=ns.bank.load(name)
    for task in pending:
        if (ROOT/"PAUSE_CPU").exists():return
        if args.reference and not output(name,task,"speed").exists():ns.run(name,task,model,tok)
        if not output(name,task,"lanes").exists():measured(name,task,model,tok)


if __name__=="__main__":main()
