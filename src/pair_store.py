"""Reuse model-specific tokenized diagnostic documents on short GPU windows."""
import hashlib
import json
import os
from itertools import groupby
from pathlib import Path

import transformers
import tokenizers
import pairs

ROOT=Path(__file__).resolve().parents[1]


def source(tok):
    data=groupby(pairs.rows(tok),lambda r:(r['group'],r['density'],r['swap']))
    groups=[list(batch) for _,batch in data]
    return sorted(groups,key=lambda g:(g[0]['group']%16,g[0]['group']//16,
                    [128,16,1,64,4,32].index(g[0]['density']),g[0]['swap']))


def key(tok):
    h=hashlib.sha256()
    for p in (Path(__file__),Path(pairs.__file__)):
        h.update(p.read_bytes())
    for s in (tok.name_or_path,transformers.__version__,tokenizers.__version__):
        h.update(s.encode())
    for name in ("tokenizer.json","tokenizer_config.json","special_tokens_map.json","added_tokens.json"):
        p=Path(tok.name_or_path)/name
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()


def read(path):
    blob=path.read_bytes()
    checksum,body=blob.split(b"\n",1)
    if hashlib.sha256(body).hexdigest().encode()!=checksum:
        raise ValueError("pair cache checksum")
    records=json.loads(body)
    if len(records)!=352 or sum(len(g) for g in records)!=672:
        raise ValueError("incomplete diagnostic set")
    return records


def pairset(tok):
    root=ROOT/".cache"/"pairset"
    root.mkdir(exist_ok=True,parents=True)
    file=root/(key(tok)+".rows")
    if file.is_file(): return read(file)
    groups=source(tok)
    body=json.dumps(groups,ensure_ascii=False,separators=(",",":")).encode()
    tmp=file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(hashlib.sha256(body).hexdigest().encode()+b"\n"+body)
    records=read(tmp)
    if records!=groups: raise ValueError("serialization changed pair data")
    tmp.replace(file)
    return records


if __name__=="__main__":
    import time
    from packed import QWEN,LLAMA,local_model
    for model in (QWEN,LLAMA):
        tok=transformers.AutoTokenizer.from_pretrained(local_model(model),local_files_only=True)
        t=time.monotonic()
        original=pairset(tok)
        latency=time.monotonic()-t
        t=time.monotonic()
        cached=pairset(tok)
        print(model,len(cached),sum(map(len,cached)),round(latency,3),round(time.monotonic()-t,3),cached==original)

