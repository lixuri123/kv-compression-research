"""Screen label-free retrieval of frequent-word rows from the existing compressed history."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from cpu_prefix import enough
from frequency_bank import OUT, cases, read, dump, sha, atomic, MODELS
from frequency_report import require, csv_text
from frequency_readout import ordinary, labels
from packed import local_model
import frequency_trial as trial

DEST=OUT/"attention"/"geometry"
METHODS=("gap","nearest")


def scores(v):
    """Each input is a single decoded head's ordinary V rows, with nothing else attached."""
    n=len(v)
    if n < 16:
        return {k:torch.zeros(n,dtype=torch.bool) for k in METHODS}
    a=v.float()
    a=F.normalize(a-a.mean(0),dim=-1)
    ranks=[]
    for start in range(0,n,128):
        batch=a[start:start+128]
        sims=batch@a.T
        sims.diagonal(offset=start).fill_(-torch.inf)
        ranks.append(sims.topk(math.ceil(.1*n),dim=1).values)
    ranks=torch.cat(ranks)
    k=max(1,round(n*.15))
    result={}
    for key,s in (("gap",ranks[:,0]-ranks[:,-1]),("nearest",ranks[:,0])):
        result[key]=torch.zeros(n,dtype=torch.bool).scatter_(0,s.topk(k).indices,True)
    return result


def judge(chosen, target, word):
    """Reference is the exact expectation under uniform selection conditioned on each head's quota."""
    selected=0
    hits=words=0
    exp_hits=exp_words=0.
    for sel,t,w in zip(chosen,target,word,strict=True):
        require(sel.shape==t.shape and t.shape==w.shape,"alignment")
        n=int(sel.sum())
        if not n:
            continue
        selected+=n
        hits+=int((t&sel).sum())
        words+=int((w&sel).sum())
        exp_hits+=n*int(t.sum())/len(t)
        exp_words+=n*int(w.sum())/len(t)
    return dict(selected=selected,hits=hits,words=words,expected_hits=exp_hits,expected_words=exp_words,
                enrichment=hits/exp_hits,selectivity=(hits/max(1,words))/(exp_hits/exp_words),
                purity=hits/selected, null=exp_hits/selected)


@torch.inference_mode()
def run(name,tok,row):
    doc=row["id"]
    saved=DEST/"raw"/(name+"_"+doc+".json")
    if saved.exists():
        snap=json.loads(saved.read_text())
        require(snap["source"]==sha(Path(__file__).read_bytes()),"different screen")
        return snap["metrics"]
    enough()
    ref=json.loads((trial.RAW/f"{name}_{doc}.json").read_text())
    x,_,seq,_=read(name,doc,row["context"],tok)
    stores,sizes,masks=trial.prepare(x)
    require(sizes==ref["sizes"],"different 128x cache")
    st=stores[trial.ARMS.index("128.peak")]
    del x,stores
    selections=[scores(v) for v in ordinary(st)]
    # Ground truth and original positions enter only below the prediction boundary.
    truth=labels(seq,masks["128"])
    target=torch.isin(truth,torch.tensor([trial.single(tok,w) for w in row["top"]]))
    word=torch.isin(truth,torch.tensor([trial.single(tok,w) for w in sorted(set(row["words"]))]))
    lengths=[len(m["gap"]) for m in selections]
    rows=[]
    for key in METHODS:
        metrics=judge([m[key] for m in selections],target.split(lengths),word.split(lengths))
        rows.append(dict(model=name,id=doc,layout=row["layout"],method=key,**metrics))
    atomic(saved,dump(dict(source=sha(Path(__file__).read_bytes()),metrics=rows)))
    print(name,doc,[(r["method"],round(r["enrichment"],2),round(r["selectivity"],2)) for r in rows],flush=True)
    return rows


def main():
    data=[]
    for name in MODELS:
        tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
        for row in cases():
            if (DEST.parent/"PAUSE").exists() or (OUT/"PAUSE").exists():
                return
            data.extend(run(name,tok,row))
    atomic(DEST/"screen.csv",csv_text(data))
    rows=[]
    for method in METHODS:
        for model in MODELS:
            for split,layouts in [("first",[0,1]),("rest",[2,3,4,5])]:
                z=[v for v in data if v["method"]==method and v["model"]==model and v["layout"] in layouts]
                passed=sum(r["enrichment"]>=1.2 and r["selectivity"]>=1.1 for r in z)
                rows.append(dict(model=model,split=split,method=method,n=len(z),passed=passed,
                                 **{k:mean(r[k] for r in z) for k in ("purity","null","enrichment","selectivity")}))
    atomic(DEST/"stats.json",dump(rows))
    print(dump(rows),flush=True)


if __name__=="__main__":
    main()
