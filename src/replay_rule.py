"""Exploratory document-only rules. No token predictions, questions or labels at routing time."""
import json
import re
from collections import Counter

import numpy as np
from replay_public import (OUT, ROOT, TASKS, SEED, allowed, raw_rows, signatures, matrix, KEEP,
                           read_arms, fetch, save, workload)


def features(text):
    # Length and redundancy only. No benchmark or dataset-specific patterns.
    words = re.findall(r"\w+", text.lower())
    if not words:
        raise ValueError("empty document")
    counts = Counter(words)
    tri = list(zip(words,words[1:],words[2:]))
    return [np.log(len(text)), np.log(len(words)), len(counts)/len(words),
            sum(n==1 for n in counts.values())/len(words), max(counts.values())/len(words),
            len(set(tri))/max(1,len(tri)), sum(w.isdigit() for w in words)/len(words),
            text.count("\n")/len(text), len(text)/len(words)]


def nearest(x, y, z, k=25):
    # 25 neighbors. Uniform weight over exact ties at the boundary.
    if len(x)<k or k<1:
        raise ValueError("invalid k")
    scale = x.std(axis=0).clip(min=1e-6)
    gap = np.sum(((z[:,None,:]-x[None,:,:])/scale)**2, axis=2)
    threshold = np.partition(gap,k-1,axis=1)[:,k-1,None]
    w = gap <= threshold
    return (w@y)/w.sum(axis=1)


def allocation(score, fraction):
    k = int(len(score)*fraction)
    if not k:
        return np.zeros(len(score))
    threshold = np.sort(score)[-k]
    eq, above = score==threshold, score>threshold
    return above.astype(float) + eq*((k-above.sum())/eq.sum())


def bootstrap(values, samples):
    delta = values.reshape(len(TASKS),-1).mean(axis=0)
    lo,hi = np.quantile(delta[samples].mean(axis=1)*100,[.025,.975])
    return [float(lo),float(hi)]


def main():
    original = json.loads((OUT/"public.json").read_text())
    manifest = json.loads((OUT/"sources.json").read_text())
    source = signatures()
    matrix.DISCARD.update({k:1-v for k,v in KEEP.items()})
    frame = [json.loads(s) for s in (ROOT/"data/ruler.jsonl").read_text().splitlines()]
    dev = sorted(allowed(frame,"dev"))
    test = sorted(set(range(500))-set(dev)-allowed(frame,"test"))
    groups = raw_rows()
    texts = {f"{t}-{i:03d}":groups[t][i]["context"] for t in TASKS for i in dev+test}
    key = lambda ix: [f"{t}-{i:03d}" for t in TASKS for i in ix]
    train_keys, eval_keys = key(dev), key(test)
    if {texts[i] for i in train_keys} & {texts[i] for i in eval_keys}:
        raise ValueError("duplicate text across panels")
    x, z = [np.array([features(texts[i]) for i in ids]) for ids in (train_keys,eval_keys)]
    samples = np.random.default_rng(SEED).integers(0,len(test),size=(5000,len(test)))
    reports = []
    for case in original["reports"]:
        m,keep = case["model"],case["keep"]
        folder = next(k for k,v in KEEP.items() if v==keep)
        arms,_ = read_arms(m,folder,source,manifest,False)
        cheap,rich = arms[case["first"]],arms[case["second"]]
        y = np.array([rich[i]-cheap[i] for i in train_keys])
        a,b = [np.array([arm[i] for i in eval_keys]) for arm in (cheap,rich)]
        doc = nearest(x,y,z)
        task = np.repeat(y.reshape(len(TASKS),-1).mean(axis=1),len(test))
        within = np.concatenate([nearest(x[j*50:(j+1)*50],y[j*50:(j+1)*50],
                                z[j*400:(j+1)*400]) for j in range(len(TASKS))])
        study = []
        for frac in (.10,.25,.50):
            choice = workload(a,b,dict(doc=doc,task=task),frac)
            doc_w,task_w = allocation(doc,frac),allocation(task,frac)
            choice["doc_vs_task_ci"] = bootstrap((doc_w-task_w)*(b-a), samples)
            choice["doc_vs_replay_ci"] = bootstrap((doc_w-1)*(b-a), samples)
            weights = np.concatenate([allocation(v,frac) for v in within.reshape(len(TASKS),-1)])
            effect = (weights-frac)*(b-a)
            choice["within_gain"] = float(effect.mean()*100)
            choice["within_ci"] = bootstrap(effect,samples)
            choice["within_oracle"] = float(np.mean([workload(u,v,{},frac)["oracle"]
                         for u,v in zip(a.reshape(len(TASKS),-1),b.reshape(len(TASKS),-1),strict=True)]))
            choice["wins_selected"] = float(doc_w@(b>a))
            choice["wins_missed"] = float((1-doc_w)@(b>a))
            choice["losses_selected"] = float(doc_w@(b<a))
            study.append(choice)
        reports.append(dict(model=m,keep=keep,study=study))
        print(m,keep,study[1],flush=True)
    save(OUT/"rule.json",reports)


if __name__=="__main__":
    main()
