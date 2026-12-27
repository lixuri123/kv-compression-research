"""Build a strictly separated serving input from pre-query compression archives."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
from transformers import AutoTokenizer
import cpu_replay_bank as bank
from cpu_prefix import cases,enough
from packed import ROOT,local_model,pack_ids,pack_context,template
from anchor_codec import Layout,encode
from precision_stress import cap
from pilot_report import put

OUT=ROOT/"results"/"direct"
CACHE=ROOT/".cache"/"packets"
FACTORS=(64,128)
TASKS=("qa_1","fwe","cwe")
MODELS=bank.MODELS


def manifest(model,task):
    return CACHE/model/(task+"-327.json")


def output(model,task,operation):
    return OUT/(operation+"-"+model+"-"+task+".json")


def build(name,row,tok):
    enough()
    prefix,suffix=template(tok)
    doc=pack_context(row["context"],tok,prefix)
    x,info=bank.read(name,row,prefix,doc)
    n=int(info["n"]);l,h,_=x["kvzip"].shape
    path=manifest(name,row["task"])
    path.parent.mkdir(exist_ok=True,parents=True)
    images=[]
    for f in FACTORS:
        lim=cap(n,l*h,f)
        image,mask=encode(x["rows"],x["kvzip"],Layout(),lim)
        data=image.serialize()
        file=path.with_suffix(f".{f}.dat")
        digest=sha256(data).hexdigest()
        if file.exists():
            if sha256(file.read_bytes()).hexdigest()!=digest:raise ValueError("different packet")
        else:
            file.with_suffix(".partial").write_bytes(data)
            file.with_suffix(".partial").replace(file)
        images.append(dict(factor=f,sha=digest,file=file.name,slots=int(mask.sum())+l*h*8,
                           payload=image.size,limit=lim))
    # Only now append the question. No document text, score, evidence or answer transmitted.
    prompt=pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    packet=dict(model=name,id=row["id"],split="dev",prompt=prompt,images=images,original=n*l*h*512,
                source=info["digest"],limit=row["max_new"],n=n,l=l,h=h)
    text=json.dumps(packet,sort_keys=True,indent=2)+"\n"
    if path.exists() and path.read_text()!=text:raise ValueError("changed packet")
    put(path,text)
    print(name,row["id"],n,len(prompt),[x["payload"] for x in images],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",choices=MODELS,nargs="+",default=MODELS)
    args=parser.parse_args()
    for name in args.models:
        tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
        for row in cases():
            if row["task"] in TASKS:build(name,row,tok)


if __name__=="__main__":main()
