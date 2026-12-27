"""Original RestoreKV checkpoints, separate from the already installed Plus weights.

First prove the conversion on the paired author-supplied Plus checkpoints.
The data-only conversion uses weights_only and checks all keys and tensors.
"""
import json
from hashlib import sha256
from pathlib import Path
from functools import lru_cache

import torch
from safetensors.torch import save_file,load_file
from packed import ROOT,QWEN,LLAMA
from pilot_report import put
import restore

CACHE=ROOT/".cache"/"restore_original"
OUT=ROOT/"results"/"replay_fit"
PLAIN="restorekv_original"
SHORT={QWEN:"qwen3-8b",LLAMA:"llama3.1-8b"}
WEIGHTS=ROOT/"third_party"/"restore_weights"


def checkpoint(name,plus):
    tag=SHORT[name]+"_restorekv"+("_plus" if plus else "")+".pt"
    return ROOT/"third_party"/"RestoreKV"/"checkpoints"/tag


def filehash(f):return sha256(f.read_bytes()).hexdigest()


def translate(name,plus):
    path=checkpoint(name,plus)
    source=torch.load(path,map_location="cpu",weights_only=True)
    config=source["restore"]["restore_config"]
    if source["model"]!=SHORT[name] or any(config[k]!=v for k,v in
               dict(mode="opt1",lora_rank=8,lora_alpha=16,lora_dropout=0.,num_restore_tokens=8,
                    use_ratio_conditioning=False).items()):
        raise ValueError("restore preset")
    embeddings=source["restore"]["state_dict"]
    if list(embeddings)!=["embeddings"] or embeddings["embeddings"].shape!=(8,4096):
        raise ValueError("embedding geometry")
    weights={}
    for k,v in source["trainable_model_state"].items():
        if not k.startswith("model.layers.") or not k.endswith((".lora_a",".lora_b")):
            raise ValueError("unexpected low-rank parameter")
        key="base_model.model."+k[:-1]+k[-1].upper()+".weight"
        if key in weights:raise ValueError("duplicate")
        weights[key]=v.contiguous().clone()
    if not all(t.dtype==torch.bfloat16 and t.isfinite().all() for t in [*weights.values(),embeddings["embeddings"]]):
        raise ValueError("weights")
    return weights,embeddings["embeddings"].clone(),int(source["step"])


def convert(name):
    f=WEIGHTS/name.removeprefix("Meta-")
    cfg=json.loads((f/"adapter_config.json").read_text())
    if not (cfg["peft_type"]=="LORA" and cfg["r"]==8 and cfg["lora_alpha"]==16 and
            cfg["lora_dropout"]==0 and not cfg.get("use_dora") and not cfg.get("use_rslora")):
        raise ValueError("incompatible LoRA")
    plus,plus_emb,plus_step=translate(name,True)
    ref=load_file(f/"adapter_model.safetensors")
    if set(plus)!=set(ref) or not all(torch.equal(v,ref[k]) for k,v in plus.items()):
        raise ValueError("LoRA conversion control failed")
    if not torch.equal(plus_emb,load_file(f/"restore_embeddings.safetensors")["restore_embeddings"]):
        raise ValueError("embedding conversion failed")
    vals,emb,step=translate(name,False)
    if (set(vals)!=set(ref) or torch.equal(emb,plus_emb) or
            not all(v.shape==ref[k].shape for k,v in vals.items())):raise ValueError("unmatched adapters")
    directory=CACHE/name
    directory.mkdir(parents=True,exist_ok=True)
    for filename,state in (("adapter_model",vals),("restore_embeddings",{"restore_embeddings":emb})):
        dest=directory/(filename+".safetensors")
        if not dest.exists():
            tmp=dest.with_suffix(".tmp")
            save_file(state,str(tmp))
            tmp.replace(dest)
        v=load_file(dest)
        if set(v)!=set(state) or not all(torch.equal(a,v[k]) for k,a in state.items()):
            raise ValueError("changed binary")
    config=directory/"adapter_config.json"
    if not config.exists():put(config,(f/"adapter_config.json").read_text())
    if json.loads(config.read_text())!=cfg:raise ValueError("adapter config changed")
    record=dict(model=name,weights=len(ref),all_plus_match=True,original_step=step,plus_step=plus_step,
                inputs={checkpoint(name,p).name:filehash(checkpoint(name,p)) for p in (True,False)},
                converted={q.name:filehash(q) for q in directory.iterdir() if q.is_file()})
    stored=OUT/"conversion"/(name+".json")
    if stored.exists() and record!=json.loads(stored.read_text()):raise ValueError("checkpoint digest")
    put(stored,json.dumps(record,sort_keys=True,indent=2)+"\n")
    return record


def prepare_two(model,name):
    convert(name)
    plus=restore.prepare(model,name)
    folder=CACHE/name
    model.load_adapter(str(folder),adapter_name=PLAIN,device_map={"":model.device},is_trainable=False)
    model.disable_adapters()
    model.eval().requires_grad_(False)
    if set(model.peft_config)!={PLAIN,restore._ADAPTER}:raise ValueError("adapter identity")
    original=load_file(folder/"restore_embeddings.safetensors")["restore_embeddings"].to(plus.embeddings)
    if torch.equal(original,plus.embeddings):raise ValueError("identical embeddings")
    for tag,source in [(PLAIN,folder),(restore._ADAPTER,WEIGHTS/name.removeprefix("Meta-"))]:
        base=load_file(source/"adapter_model.safetensors")
        for key,t in base.items():
            left=key.removeprefix("base_model.model.").removesuffix(".weight")
            p=model.get_parameter(left+"."+tag+".weight")
            if not torch.equal(p.detach().cpu(),t.float()):raise ValueError("wrong loaded weights")
    return plus,original


@torch.inference_mode()
def original_pass(model,cache,embedding):
    if embedding.shape!=(8,4096) or embedding.dtype!=model.dtype:raise ValueError("restore input")
    pre=cache.get_seq_length()
    positions=torch.arange(pre,pre+8,device=model.device)
    try:
        model.set_adapter(PLAIN)
        model.enable_adapters()
        model.model(inputs_embeds=embedding[None],past_key_values=cache,position_ids=positions[None],
                    cache_position=positions,use_cache=True)
    finally:model.disable_adapters()
    if cache.get_seq_length()!=pre+8:raise ValueError("incorrect cache")
    return cache


if __name__=="__main__":
    for model in SHORT:
        rec=convert(model)
        print(model,rec["weights"],rec["original_step"],rec["all_plus_match"])
