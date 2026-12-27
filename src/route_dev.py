"""Estimate headroom for cheap routing. Offline only, no held-out split used here."""
import json
import math
import re
import zlib
from collections import Counter
from statistics import mean

import numpy as np

from devpanel import sample, ROOT
from leaderboard import fetch_verified
from paired import paired


def distribution(items):
    c=Counter(items)
    n=sum(c.values())
    if not n: return [0.]*4
    return [len(c)/n, sum(v==1 for v in c.values())/n, max(c.values())/n,
            -sum((v/n)*math.log(v/n) for v in c.values())/max(1,math.log(n))]


def features(text):
    """Only the context string; ignore sample ID, question, task, references and candidate predictions."""
    lower=text.lower()
    x=re.findall(r"[a-z]+|[0-9]|[^a-z\d\s]", lower)
    n=max(1,len(text))
    lines=text.splitlines()
    f=[math.log(n), math.log(len(x)+1), len(zlib.compress(text.encode(),3))/len(text.encode()),
       len(lines)/n,len(set(lines))/max(1,len(lines)),sum(c.isdigit() for c in text)/n,
       sum(c.isalpha() for c in text)/n, sum(c.isupper() for c in text)/n, sum(c.isspace() for c in text)/n]
    for k in (1,2,4,8):
        f+=distribution(zip(*(x[j:] for j in range(k))))
    return f


def fit_predict(x,y,groups):
    """Fixed strong regularization. Standardization is learned within each train fold."""
    estimates=np.empty(len(y))
    for g in sorted(set(groups)):
        hold=np.asarray([h==g for h in groups])
        train=x[~hold]
        z=(x-train.mean(0))/np.maximum(train.std(0),1e-5)
        z=np.clip(z,-4,4)
        bias=y[~hold].mean()
        beta=np.linalg.solve(z[~hold].T@z[~hold]+50*np.eye(z.shape[1]),z[~hold].T@(y[~hold]-bias))
        estimates[hold]=bias+z[hold]@beta
    return estimates


def summarize(data,full,primary,partner):
    ids=sorted(data)
    tasks=[data[k]["task"] for k in ids]
    a=np.array([primary[k] for k in ids])
    b=np.array([partner[k] for k in ids])
    x=np.array([features(data[k]["context"]) for k in ids])
    target=b-a
    folds=[int(k.split("-")[-1])%5 for k in ids]
    corr={task:float(target[np.asarray(tasks)==task].mean()) for task in set(tasks)}
    t0=np.array([corr[t] for t in tasks])
    routes={"oracle_per_item":target,"oracle_per_task":t0,
            "index_cv":fit_predict(x,target,folds),"leave_task_out":fit_predict(x,target,tasks)}
    out={}
    for name,est in routes.items():
        vec=np.where(est>0,b,a)
        d=paired(full,dict(zip(ids,vec,strict=True)),dict(reference=primary,alternative=partner))
        out[name]=dict(n=len(ids),feature_dim=x.shape[1],selected_other=int((est>0).sum()),
                       valid_deployment=False,scores=d["scores"],paired=d["pairwise"]["reference"])
    return out


def main():
    subjects=sample(50)
    cache=fetch_verified()
    def read(f):
        return {k:cache[f][1][k] for k in subjects}
    out=summarize(subjects,read("no_press__0.00"),read("RestoreKV_plus__0.94"),read("kvgrad__0.94"))
    data={"split":"dev", "base":"public RestoreKV+ 1/16","other":"public KVgrad 1/16",
          "warning":"oracle routes see labels. CV intervals condition on estimated folds and are descriptive only.",
          "diagnostics":out}
    (ROOT/"results/route_dev.json").write_text(json.dumps(data,indent=2)+"\n")
    for k,r in out.items():
        p=r["paired"]
        print(k,r["selected_other"],round(r["scores"]["candidate"],3),round(p["gain_pp"],3),
              [round(a,2) for a in p["block_ci"]],p["positive"],p["negative"])


if __name__=="__main__":
    main()

