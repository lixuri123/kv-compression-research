"""Paired greedy generation with the compact cache resident. No source fallback."""
import json
import argparse
from hashlib import sha256
import time
import numpy as np
import torch
from direct_packets import MODELS,TASKS,FACTORS,manifest,output
from cpu_replay_bank import load
from pilot_report import put
from direct_read import build,DirectDecode
from anchor_codec import Image
from cpu_decode import generate
from packed import ROOT
from cpu_prefix import enough,now


def open_images(name,task):
    path=manifest(name,task)
    spec=json.loads(path.read_text())
    if (spec["model"]!=name or spec["id"]!=task+"-327" or spec["split"]!="dev" or
        [x["factor"] for x in spec["images"]]!=list(FACTORS)):
        raise ValueError("inputs")
    images=[]
    for obj in spec["images"]:
        file=path.with_suffix(f".{obj['factor']}.dat")
        buf=bytearray(obj["payload"])
        with file.open("rb") as f:
            if f.readinto(buf)!=len(buf) or f.read(1):raise ValueError("stream length")
        if sha256(buf).hexdigest()!=obj["sha"]:raise ValueError("checksum")
        im=Image.parse(buf)
        if (im.n!=spec["n"] or im.lengths.shape!=(spec["l"],spec["h"])
            or im.size!=obj["payload"] or im.size>obj["limit"]
            or int(im.lengths.sum())+im.lengths.numel()*(4+im.fields.tail)!=obj["slots"]):
            raise ValueError("inconsistent metadata")
        images.append(im)
    return spec,images


@torch.inference_mode()
def direct(name,task,model,tok):
    enough()
    start=time.monotonic()
    spec,images=open_images(name,task)
    q=spec["prompt"]
    state=DirectDecode(images,len(q)+spec["limit"])
    prepared=time.monotonic()
    print(now(),name,task,"direct",state.historical_bytes,state.live_bytes,flush=True)
    answer,_=generate(model,tok,state,q,spec["limit"])
    wall=time.monotonic()-prepared
    n=max(len(r[1]) for r in answer)
    values=[]
    for obs,(pred,ids,stop) in zip(spec["images"],answer,strict=True):
        values.append(dict(sha=obs["sha"],pred=pred,tokens=ids,stopped=stop,factor=obs["factor"]))
    put(output(name,task,"direct"),json.dumps(dict(answers=values,context=spec["source"],
        historical=state.historical_bytes,continuation=state.live_bytes,shared=state.shared_bytes,
        position=state.starts.nbytes,query=len(q),steps=n,read=prepared-start,batch_time=wall,
        compiler=build()[1].parent.name,threads=torch.get_num_threads()),indent=2)+"\n")
    print(now(),name,task,"direct done",n,round(wall,2),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    cli.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    args=cli.parse_args()
    def forbidden(*args,**kwargs):raise RuntimeError("called dense expansion during serving")
    Image.rows=forbidden
    build()
    name=args.model
    jobs=[s for s in args.tasks if not output(name,s,"direct").exists()]
    if not jobs:return
    model,tok=load(name)
    for t in jobs:
        if (ROOT/"PAUSE_CPU").is_file():return
        direct(name,t,model,tok)


if __name__=="__main__":main()
