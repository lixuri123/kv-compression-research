"""Execute the sealed relay experiment with the FP32 layer-streaming CPU loader."""
from pathlib import Path
import hashlib
import argparse
import time
import resource
import json
import torch
from transformers import AutoTokenizer
from packed import local_model
from cpu_prefix import now,enough
import relay_trial as t
import stream_layers


def pin():
    init=t.freeze()
    items={k:hashlib.sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()
             for k in ("stream_relay","stream_layers","relay_report")}
    items.update(protocol=init["sha"],variant="FP32 CPU from original safetensors, one layer at a time")
    payload=json.dumps(items,sort_keys=True,indent=2)+"\n"
    p=t.OUT/"stream.json"
    if not p.exists():
        with p.open("x") as fp:fp.write(payload)
    if p.read_text()!=payload:raise ValueError("changed runtime")
    return init


def available():
    return next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
                 if x.startswith("MemAvailable:"))/2**20


@torch.inference_mode()
def main(args):
    torch.set_num_interop_threads(1)
    init=pin()
    enough()
    name=args.model
    root=local_model(name)
    todo=[]
    for row in t.subjects(args.blocks):
        if not t.dest(name,row).exists() and t.origin(name,row).is_file():todo.append(row)
    if not todo:return
    if available()<110:raise RuntimeError("not enough headroom for diagnostic")
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    model=stream_layers.load(root)
    print(now(),name,"streamed FP32",len(todo),len(model.model.layers),round(available(),1),flush=True)
    done=0
    for row in todo[:args.limit]:
        if (t.ROOT/"PAUSE_CPU").exists() or available()<110:break
        if pin()!=init:raise ValueError("program changed")
        t.run(model,tok,name,row,init)
        print(now(),"maxrss GiB",round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,2),
               "available",round(available(),1),flush=True)
        done+=1
    print(now(),name,"added",done,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=t.MODELS)
    ap.add_argument("--blocks",nargs="+",type=int,choices=t.PANELS,default=list(t.PANELS))
    ap.add_argument("--limit",type=int,default=16)
    main(ap.parse_args())

