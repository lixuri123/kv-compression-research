"""Offline checks only. Replay the direct answers on exact FP32 expansion.

This script explicitly expands historical data *after* the other program has
exited. Its latency and allocations are not assigned to serving.
"""
import argparse
import json
from statistics import median
import time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import torch.nn.functional as F
from direct_serve import open_images
from direct_packets import output,TASKS,MODELS,FACTORS
from direct_read import DirectDecode,read,build
from cpu_decode import CPUDecode,Store
import cpu_replay_bank as bank
from packed import ROOT,template,pack_context,pack_ids
from pilot_report import put
from cpu_prefix import enough,cases,now
import grade


class Record:
    """Capture one real next-token query per layer, outside the timing loop."""
    def __init__(self,source,j,records,point):
        self.source=source
        self.j=j
        self.records=records
        self.point=point

    def apply(self,q,k,v,step,dest):
        self.source.apply(q,k,v,step,dest)
        if self.source.index!=0 or self.j not in (0,self.source.img.lengths.shape[0]//2,self.source.img.lengths.shape[0]-1):
            return
        h=self.source.h
        n=self.point+1
        self.records[self.j]=(q[:h,:,n-1:n].contiguous(),self.source.keys[:,:n].contiguous(),
                             self.source.vals[:,:n].contiguous(),dest[:h,:,n-1:n].contiguous())


def dense_qkv(query,kv):
    k,v=kv
    logits=torch.bmm(query[:,:,0],k.transpose(1,2))*(1/128**.5)
    return torch.bmm(logits.softmax(-1),v)[:,:,None]


def dense_heads(layer,counts,bytesource,k,v):
    base=int(counts[:layer].sum())
    lengths=counts[layer].long()
    view=bytesource[base:base+int(lengths.sum())]
    # No padding or regrouping. One bmm per KV head, per layer.
    rows=view.split(lengths.tolist())
    kv=[]
    for i,p in enumerate(rows):
        key=torch.cat([p[:,0],k[i]],0).contiguous()
        value=torch.cat([p[:,1],v[i]],0).contiguous()
        kv.append((key[None],value[None]))
    return kv


def replay_layer(queries,kv):
    return torch.cat([dense_qkv(queries[i:i+1],pair) for i,pair in enumerate(kv)],0)


def microbench(image,records,rows,counts,full,repeats=35):
    # Entire continuation, including the last token, is fixed in each timing.
    # All three reads are CPU FP32. K/V concatenation, prefill, and model weights excluded.
    timers=[]
    for layer,(q,k,v,one) in sorted(records.items()):
        agnostic=dense_heads(layer,counts,rows,k,v)
        kv=(torch.cat((full[layer,:,:,0].float(),k),dim=1).contiguous(),
            torch.cat((full[layer,:,:,1].float(),v),dim=1).contiguous())
        def stream():return read(image,layer,q,k,v,k.shape[1]-1)
        def expanded():return replay_layer(q,agnostic)
        def reference():return dense_qkv(q,kv)
        def stacked():
            z=[]
            for i,(a,b) in enumerate(agnostic):
                z.append(F.scaled_dot_product_attention(q[i:i+1],a[:,None],b[:,None],is_causal=False))
            return torch.cat(z)
        def fullsdpa():
            return F.scaled_dot_product_attention(q,kv[0][:,None],kv[1][:,None],is_causal=False)
        fns=[stream,expanded,stacked,reference,fullsdpa]
        y,z,za,w,wa=[fn() for fn in fns]
        err=float((y-z).abs().max())
        scale=max(float(z.abs().max()),1.)
        if not (err/scale<2e-4 and float((y-one).abs().max())/scale<2e-4 and
                float((za-z).abs().max())/scale<2e-4 and
                float((w-wa).abs().max())/max(float(w.abs().max()),1.)<2e-4):
            raise ArithmeticError(("read",layer,err,scale))
        times=[[] for _ in fns]
        for i in range(repeats+5):
            for j in range(len(fns)):
                index=(i+j)%len(fns)
                t=time.perf_counter_ns()
                fns[index]()
                ns=time.perf_counter_ns()-t
                if i>=5:times[index].append(ns/1000.)
        timers.append(dict(layer=layer,times_us=times,max_error=err/scale,
                  medians_us=dict(zip(("stream","expanded","selected_sdpa","full","full_sdpa"),
                                map(median,times))),lengths=counts[layer].tolist(),tail=k.size(1)))
    return timers


@torch.inference_mode()
def validate(name,task,tok,model):
    enough()
    row=next(r for r in cases() if r["task"]==task)
    spec,imgs=open_images(name,task)
    original=output(name,task,"direct")
    stored=json.loads(original.read_text())
    pr,su=template(tok)
    doc=pack_context(row["context"],tok,pr)
    x,meta=bank.read(name,row,pr,doc)
    q=pack_ids(row["question"],tok)+su+pack_ids(row["answer_prefix"],tok)
    if not (meta["digest"]==spec["source"]==stored["context"] and spec["prompt"]==q and
            [r["sha"] for r in stored["answers"]]==[u["sha"] for u in spec["images"]]):
        raise ValueError("invalid signature")
    if stored["compiler"]!=build()[1].parent.name:raise ValueError("different reader")
    n=spec["n"];l=spec["l"];h=spec["h"]
    if (stored["historical"]!=sum(im.size for im in imgs) or stored["query"]!=len(q) or
         stored["continuation"]!=len(imgs)*l*h*(len(q)+spec["limit"])*1024):
        raise ValueError("accounting")
    answers=stored["answers"]
    if any(t["pred"]!=tok.decode(t["tokens"],skip_special_tokens=True,clean_up_tokenization_spaces=False) or
           not 1<=len(t["tokens"])<=row["max_new"] for t in answers):raise ValueError("token output")
    length=stored["steps"]
    if length!=max(len(t["tokens"]) for t in answers):raise ValueError("length")
    nquery=len(q)+length-1
    prompts=torch.tensor([q+r["tokens"][:-1]+[0]*(length-len(r["tokens"])) for r in answers])
    direct=DirectDecode(imgs,nquery)
    records={}
    for i,z in enumerate(direct.layers):
        z[0]=Record(z[0],i,records,len(q)+len(answers[0]["tokens"])-2)
    print(now(),name,task,"checking",length,flush=True)
    observed=direct.forward(model,prompts,last_states=length)
    del direct
    data=[Store(*im.rows(torch.float32),im.n+im.fields.tail) for im in imgs]
    expanded=CPUDecode(data,nquery)
    y=expanded.forward(model,prompts,last_states=length)
    del expanded
    summaries=[]
    for i,a in enumerate(answers):
        steps=len(a["tokens"])
        z=torch.tensor(a["tokens"])
        idx=0
        err=0.
        kl=0.
        base_disagree=0
        stream_disagree=0
        mismatch=[]
        for j in range(0,steps,8):
            u=slice(j,min(j+8,steps))
            left=model.lm_head(observed[i,u]).float()
            right=model.lm_head(y[i,u]).float()
            err=max(err,float((left-right).abs().max()))
            kl+=float((left.softmax(-1)*(left.log_softmax(-1)-right.log_softmax(-1))).sum())
            idx+=int((left.argmax(1)!=right.argmax(1)).sum())
            base_disagree+=int((right.argmax(1)!=z[u]).sum())
            stream_disagree+=int((left.argmax(1)!=z[u]).sum())
            for p in (left.argmax(1)!=right.argmax(1)).nonzero(as_tuple=True)[0].tolist():
                mismatch.append([j+p,int(left[p].argmax()),int(right[p].argmax()),float(left[p].topk(2).values.diff().abs())])
        if not np.isfinite(err+kl) or err>=.02 or not -.00001<=kl/steps<.0001:
            raise ArithmeticError(("model drift",err,kl/steps))
        summaries.append(dict(factor=FACTORS[i],task=task,model=name,count=steps,max_logit=err,mean_kl=kl/steps,
                   from_expanded=base_disagree,from_stream=stream_disagree,greedy=idx,mismatch=mismatch,
                   score=grade.score(row,a["pred"]),size=imgs[i].size,original=spec["original"],
                   current=(steps+len(q)-1)*l*h*1024,capacity=stored["continuation"]//len(imgs),
                   dense_history=len(data[i].rows)*1024,shared=stored["shared"],position=stored["position"]//len(imgs)))
    # Microbenchmark only the 64x branch (the first image). Use real, unchanged attention arguments.
    prev=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        samples=microbench(imgs[0],records,data[0].rows,data[0].counts,x["rows"][:,:,:n])
    finally:torch.set_num_threads(prev)
    put(output(name,task,"check"),json.dumps(dict(data=summaries,micro=samples,
                 artifact=sha256(original.read_bytes()).hexdigest()),allow_nan=False,indent=2)+"\n")
    print(now(),name,task,[(s["count"],round(s["max_logit"],6),s["greedy"],s["score"]) for s in summaries],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=MODELS)
    args=ap.parse_args()
    name=args.model
    jobs=[t for t in TASKS if output(name,t,"direct").exists() and not output(name,t,"check").exists()]
    if not jobs:return
    model,tok=bank.load(name)
    for t in jobs:
        if (ROOT/"PAUSE_CPU").exists():return
        validate(name,t,tok,model)


if __name__=="__main__":main()
