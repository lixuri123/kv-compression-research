"""Paired RULER estimands. No missing-document imputation or test-set method choice."""
from collections import defaultdict

import numpy as np

NBOOT=5000


def interval(x):
    left,right=np.quantile(x,[.025,.975])
    return [float(left)*100,float(right)*100]


def paired(gold,candidate,baselines,*,seed=122727,replicates=NBOOT,require_tasks=13):
    """Each input maps task-index to a score, all maps cover the same documents.

    Index 0 is Full, 1 the pre-specified candidate, remaining columns are the
    competing selectors. Bootstrap draws are always paired across all methods.
    """
    if not candidate or not baselines or replicates<1:
        raise ValueError("empty experiment")
    names=list(baselines)
    panel=[gold,candidate,*baselines.values()]
    if any(set(scores)!=set(gold) for scores in panel):
        raise ValueError("unmatched documents")
    indices=defaultdict(dict)
    for item in sorted(gold):
        task,number=item.rsplit("-",1)
        k=int(number)
        if k in indices[task]:
            raise ValueError("duplicate task index")
        indices[task][k]=item
    tasks=sorted(indices)
    keys=sorted(indices[tasks[0]])
    if len(tasks)!=require_tasks or any(sorted(ids)!=keys for ids in indices.values()):
        raise ValueError("unbalanced tasks or unmatched index blocks")
    x=np.asarray([[[d[indices[t][k]] for d in panel] for k in keys] for t in tasks],dtype=np.float64)
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("invalid scores")
    means=x.mean((0,1))
    task_means=x.mean(1)
    rng=np.random.default_rng(seed)
    # Stream draws to bound memory even for a complete 13 x 500 public run.
    dist=np.zeros((replicates,len(panel)))
    block=np.zeros_like(dist)
    for at in range(0,replicates,128):
        batch=min(128,replicates-at)
        samples=rng.integers(0,len(keys),size=(batch,len(tasks),len(keys)))
        dist[at:at+batch]=x[np.arange(len(tasks))[None,:,None],samples].mean((1,2))
        draws=rng.integers(0,len(keys),size=(batch,len(keys)))
        block[at:at+batch]=x.mean(0)[draws].mean(1)
    full=x[:,:,0]==1
    def compare(i):
        if i is None:
            return dict(gain_pp=float(means[1]-means[2:].max())*100,
                        strata_ci=interval(dist[:,1]-dist[:,2:].max(1)),
                        block_ci=interval(block[:,1]-block[:,2:].max(1)))
        diff=x[:,:,1]-x[:,:,i]
        return dict(gain_pp=float(means[1]-means[i])*100,positive=int((diff>0).sum()),
                    negative=int((diff<0).sum()),unchanged=int((diff==0).sum()),
                    strata_ci=interval(dist[:,1]-dist[:,i]),block_ci=interval(block[:,1]-block[:,i]),
                    full_correct_recovered=int((full&(diff>0)).sum()),full_correct_lost=int((full&(diff<0)).sum()))
    labels=["full","candidate",*names]
    if len(set(labels))!=len(labels):
        raise ValueError("duplicate arm")
    return dict(tasks=tasks,per_task=len(keys),documents=len(gold),seed=seed,replicates=replicates,
                scores=dict(zip(labels,(means*100).tolist(),strict=True)),
                per_task_scores={t:dict(zip(labels,(task_means[i]*100).tolist(),strict=True)) for i,t in enumerate(tasks)},
                full_correct=int(full.sum()),errors_when_full_correct=int((full&(x[:,:,1]<1)).sum()),
                recovered_vs_full=int(((x[:,:,0]<1)&(x[:,:,1]==1)).sum()),
                pairwise={name:compare(i+2) for i,name in enumerate(names)},against_full=compare(0),
                against_best=compare(None),best=names[int(means[2:].argmax())])


def public_dev():
    """Only the registered development subjects enter exploratory public comparisons."""
    import json
    from devpanel import sample, ROOT
    from leaderboard import fetch_verified

    public=fetch_verified()
    ids=sample(50)
    def dev(tag):
        rows=public[tag][1]
        return {k:rows[k] for k in ids}
    full=dev("no_press__0.00")
    restored=dev("RestoreKV_plus__0.94")
    grad=dev("kvgrad__0.94")
    result=paired(full,restored,{"kvgrad":grad})
    result["arms"]={"candidate":"RestoreKV+ at 1/16","kvgrad":"KVgrad at 1/16","full":"uncompressed"}
    result["split"]="dev"
    path=ROOT / "results/leaderboard_dev.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result["scores"],result["pairwise"]["kvgrad"],"full-correct loss",result["errors_when_full_correct"])
    for task,scores in result["per_task_scores"].items():
        print(task,*[round(v,1) for v in scores.values()])


if __name__=="__main__":
    public_dev()

