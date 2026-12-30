"""Post-hoc, answer-aware probe of one UUID character. Never score this as a compressor."""
import json
import argparse
from statistics import mean

import numpy as np
import torch
import copy_trial as trial
from fit_methods import one
from cpu_decode import CPUDecode, generate
from needle_audit import locate
from packed import template, pack_context, pack_ids
from pilot_report import put, csv_text


def exchange(base, gain, weights, at, span):
    """Pair every feasible restoration with one similar, non-record control in the same head."""
    target, control = gain.clone(), gain.clone()
    count = 0
    for l, h in (base[:, :, at] & ~gain[:, :, at]).nonzero().tolist():
        ranks = weights[l,h]
        orig, now = base[l,h], gain[l,h]
        eligible = torch.ones_like(orig)
        eligible[slice(*span)] = False
        eligible[:4] = False
        drop = (eligible & now & ~orig).nonzero().flatten()
        alt = (eligible & orig & ~now).nonzero().flatten()
        if not len(drop) or not len(alt):
            continue
        out = drop[ranks[drop].argmin()]
        other = alt[(ranks[alt]-ranks[at]).abs().argmin()]
        target[l,h,out] = control[l,h,out] = False
        target[l,h,at] = control[l,h,other] = True
        count += 1
    for mask in (target,control):
        if not torch.equal(mask.sum(-1),gain.sum(-1)) or int((mask & ~gain).sum()) != count:
            raise ValueError("unmatched swap")
    return target, control, count


@torch.inference_mode()
def run(model, tok, name, row, free=False):
    trial.enough()
    n, plen, _, found = locate(row, name)
    [(key, answer, spans)] = found
    if answer[14] != "4" or answer[13] != "-":
        raise ValueError("unexpected UUID")
    pre, suffix = template(tok)
    doc = pack_context(row["context"], tok, pre)
    if n != len(pre)+len(doc) or plen != len(pre):
        raise ValueError("prefix")
    offsets = tok(row["context"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    charpos = row["context"].index(answer)+14
    [at] = [i+plen for i, (a,b) in enumerate(offsets) if a<=charpos<b]
    if not (spans["value"][0] <= at < spans["value"][1] and tok.decode([doc[at-plen]]) == "4"):
        raise ValueError("token boundary")
    records = {r["arm"]:r for r in map(json.loads,trial.dest(name,row).read_text().splitlines())}
    if set(records) != set(trial.ARMS):
        raise ValueError("uncommitted prediction")
    tokens = records["full"]["tokens"]
    prefix = records["full"]["pred"].split(answer)[0]+answer[:14]
    [step] = [j for j in range(len(tokens)) if tok.decode(tokens[:j])==prefix]
    label = tokens[step]
    if label != doc[at-plen]:
        raise ValueError("different output token")
    x,_ = trial.bank.bank.read(name,row,pre,doc)
    z,_ = trial.bank.read(name,row,pre,doc)
    terms = trial.rules.weights(z["nll"],doc,len(pre))
    stores = []
    masks = {}
    payload = set()
    def create(weights):
        store, stat, mask = one(dict(plus=weights,rows=x["rows"],scale=z["scale"]),"128.code.peak")
        payload.add((stat["payload"],stat["slots"]))
        stores.append(store)
        return mask, stat
    for variant in ("base","gain","weak"):
        mask, stat = create(x["kvzip"]*terms[variant])
        if stat["sha"] != records["128.peak."+variant]["sha"]:
            raise ValueError("main branch failed reconstruction")
        masks[variant] = mask
    target, control, count = exchange(masks["base"],masks["gain"], x["kvzip"]*terms["gain"], at, spans["record"])
    for patched in (target,control):
        check,_ = create(patched.float())
        if not torch.equal(check,patched):
            raise ValueError("selection")
    if len(payload)!=1:
        raise ValueError("budget")
    question = pack_ids(row["question"],tok)+suffix+pack_ids(row["answer_prefix"],tok)
    if free:
        # Known answer guided the exchange, but no generated answer tokens are supplied.
        batch = CPUDecode(stores,len(question)+row["max_new"])
        replies,_ = generate(model,tok,batch,question,row["max_new"])
        item = dict(id=row["id"], swaps=count, payload=next(iter(payload))[0], gold=answer)
        for method,(pred,ids,_) in zip(("base","gain","weak","target","control"),replies,strict=True):
            if method in masks:
                item["reproduced_"+method] = ids == records["128.peak."+method]["tokens"]
            item["score_"+method] = trial.score(row,pred)
            item["pred_"+method] = pred
        print(row["id"],{k:v for k,v in item.items() if not k.startswith("pred_")},flush=True)
        return item
    context = question+tokens[:step]
    batch = CPUDecode(stores,len(context))
    logits = batch.forward(model,torch.tensor([context]).expand(len(stores),-1)).float()
    probs = logits.softmax(-1)
    if not probs.isfinite().all():
        raise ValueError("nonfinite")
    item = dict(id=row["id"], position=at, token=tok.decode([label]), swaps=count, payload=payload.pop()[0],
                first=float((-z["nll"][0,at]).exp()), replay=float((-z["nll"][1,at]).exp()))
    for method,mask in masks.items():
        item["copies_"+method] = int(mask[:,:,at].sum())
    for j,method in enumerate(("base","gain","weak","target","control")):
        item["p_"+method] = float(probs[j,label])
        item["top_"+method] = tok.decode([int(logits[j].argmax())])
    print(item,flush=True)
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    args = parser.parse_args()
    init = trial.freeze()
    name = trial.bank.bank.QWEN
    rows = [r for r in trial.bank.subjects([0,2]) if r["task"] in ("niah_single_3","niah_multikey_3")]
    if len(rows)!=4 or not all(trial.dest(m,r).is_file() for r in trial.bank.subjects([0,2]) for m in init["models"]):
        raise ValueError("wait for all screen outputs")
    model,tok = trial.bank.bank.load(name)
    values = [run(model,tok,name,r,args.generate) for r in rows]
    if args.generate:
        put(trial.OUT/"uuid_generation.csv",csv_text(values))
        raise SystemExit(0)
    put(trial.OUT/"uuid_probe.csv",csv_text(values))
    matched = [x for x in values if x["swaps"]]
    if matched:
        print("mean paired probability change",mean(x["p_target"]-x["p_control"] for x in matched))
