"""Fixed-cache attention interventions on the paired frequency pilot."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import random
import time

import torch
from cpu_decode import CPUDecode
from cpu_prefix import now, enough
from cpu_replay_bank import load
from frequency_bank import OUT as PARENT, MODELS, atomic, dump, sha, read, cases
from frequency_calibration import get, VOUT
from frequency_readout import classify, count_words, dictionary, labels
from frequency_report import require
import frequency_trial as trial
from mass_ops import repeat_penalty
from packed import stop_tokens, pack_ids

OUT = PARENT / "attention"
RAW = OUT / "raw"
ARMS = ("base","pred4","shuffle4","pred_fixed4","shuffle_fixed4",
        "gold4","gold_shuffle4","gold_fixed4","gold_shuffle_fixed4",
        "global2","global4","global8","word4","pred2","repeat11")
FIXED = tuple("fixed" in key for key in ARMS)
FACTORS = tuple(1 if arm in ("base","repeat11") else int(arm[-1]) for arm in ARMS)
MAX_NEW = trial.MAX_NEW


def spec():
    cases_ = cases()
    require(dump(trial.policy())==(PARENT/"protocol.json").read_text(), "changed host")
    files = ["frequency_attention","frequency_calibration","frequency_readout","frequency_report"]
    return dict(models=list(MODELS), ids=[r["id"] for r in cases_], arms=list(ARMS),
                primary="pred4 minus shuffle4; also compare with base, by layout, separate models",
                task="128.peak greedy list, 40 tokens, bias all post-document queries",
                ties="lexicographic", fixed=list(FIXED), factors=list(FACTORS),
                permutation="one per-head seeded subset drawn inside predicted or true noun rows",
                teacher="seeded shuffled target order, conditional mass of remaining targets among 323 words",
                trial=sha((PARENT/"protocol.json").read_bytes()),
                readout=sha((VOUT/"protocol.json").read_bytes()),
                source={k:sha(Path(__file__).with_name(k+".py").read_bytes()) for k in files})


def freeze():
    RAW.mkdir(parents=True,exist_ok=True)
    p=OUT/"protocol.json"
    raw=dump(spec())
    if p.exists():
        require(raw==p.read_text(),"attention protocol changed")
    else:
        atomic(p,raw)
    print(now(),"frozen",sha(raw.encode()),flush=True)


def permuted(mask, support, lengths, seed):
    """Preserve the exact selected count in every layer/head, choosing from the same token class."""
    require(not (mask & ~support).any(), "invalid support")
    gen=torch.Generator().manual_seed(seed)
    result=torch.zeros_like(mask)
    pos=0
    for m,s,n in zip(mask.split(lengths),support.split(lengths),lengths,strict=True):
        idx=s.nonzero().flatten()
        result[pos+idx[torch.randperm(len(idx),generator=gen)[:int(m.sum())]]]=True
        pos+=n
    require(all(a.sum()==b.sum() for a,b in zip(mask.split(lengths),result.split(lengths),strict=True)),
            "head-wise mismatch")
    return result


def identify(ids, lib, vocab, lengths, seed):
    """This stage is blind to document text, original positions and labels."""
    choices=lib["word_ids"]
    votes=dictionary(count_words(ids,choices),vocab)
    best=sorted(votes, key=lambda w:(-votes[w],w))[:10]
    lookup=dict(zip(vocab,choices.tolist(),strict=True))
    support=torch.isin(ids,choices)
    mask=torch.isin(ids,torch.tensor([lookup[w] for w in best]))
    shuffled=permuted(mask,support,lengths,seed)
    return votes,best,support,mask,shuffled


def interventions(state, mask, seq, lib, vocab, row, model):
    lengths=(state.counts.flatten()-12).tolist()
    seed=int(sha(("att-v1/"+model+"/"+row["id"]).encode())[:14],16)
    ids=classify(state,lib)
    require(sum(lengths)==len(ids),"V count")
    votes,best,word,pred,neg=identify(ids,lib,vocab,lengths,seed)
    # Oracle for a separate label-using diagnostic. Never fed to the V classifier.
    gold_ids=labels(seq,mask)
    require(len(gold_ids)==len(ids), "label alignment")
    lookup=dict(zip(vocab,lib["word_ids"].tolist(),strict=True))
    truth=torch.isin(gold_ids,torch.tensor([lookup[w] for w in row["top"]]))
    truth_neg=permuted(truth,torch.isin(gold_ids,lib["word_ids"]),lengths,seed+1)
    allrows,none=torch.ones_like(pred),torch.zeros_like(pred)
    masks=torch.stack([none,pred,neg,pred,neg,truth,truth_neg,truth,truth_neg,
                       allrows,allrows,allrows,word,pred,none])
    keys={k:int(n) for k,n in zip(ARMS,masks.sum(1),strict=True)}
    info=dict(pred_top=best,n_selected=keys,mask_check=True,
              overlaps=dict(pred_shuffle=int((pred & neg).sum()),gold_shuffle=int((truth & truth_neg).sum()),
                            pred_gold=int((pred & truth).sum())),
              selection_sha=sha(masks.numpy().tobytes()))
    return masks.split(lengths,dim=1),info,votes


def change_probs(scores, weights, ordinary, fixed):
    """Weights are broadcast per KV head. Input scores already contain the causal mask."""
    original=scores.softmax(-1)
    scaled=original*weights
    biased=scaled/scaled.sum(-1,keepdim=True)
    # For fixed arms, put the unmodified mass back on the ordinary prefix.
    # Use raw probs outside it, also for all causal/padded zeros.
    before=(original*ordinary).sum(-1,keepdim=True)
    after=(scaled*ordinary).sum(-1,keepdim=True)
    ratio=before/torch.where(after>0,after,torch.ones_like(after))
    local=torch.where(ordinary,scaled*ratio,original)
    changed=torch.where(fixed,local,biased)
    # Keep unmodified arms exactly on the original path.
    changed=torch.where((weights==1).all(-1,keepdim=True),original,changed)
    gap=((local*ordinary).sum(-1,keepdim=True)-before).abs().masked_fill(~fixed,0).amax()
    return changed,gap


class BiasedBucket:
    def __init__(self, bucket, layer, heads, masks):
        self.b=bucket
        width=bucket.k.shape[1]
        indices=bucket.index.tolist()
        self.weights=torch.ones((len(indices),1,width))
        self.fixed=torch.tensor([FIXED[j//heads] for j in indices])[:,None,None]
        self.ordinary=((bucket.arange[None,:]>=4) & (bucket.arange[None,:]<bucket.base[:,None]-8))[:,None,:]
        self.gap=0.
        for j,idx in enumerate(indices):
            arm,h=divmod(idx,heads)
            selected=masks[layer*heads+h][arm]
            end=int(bucket.base[j])-8
            require(end-4==len(selected),"ordinary row index mismatch")
            self.weights[j,0,4:end]=1.+selected.float()*(FACTORS[arm]-1)
        require(not ((self.weights!=1) & ~self.ordinary).any(), "non-ordinary intervention")

    def apply(self,q,k,v,step,dest):
        b=self.b
        t=len(step)
        length=b.longest+int(step[-1])+1
        where=b.base[:,None]+step[None,:]
        b.k[b.offset,where]=k.index_select(0,b.index)
        b.v[b.offset,where]=v.index_select(0,b.index)
        query=q.index_select(0,b.index)
        scores=torch.bmm(query.flatten(1,2),b.k[:,:length].transpose(1,2))*(1/math.sqrt(q.size(-1)))
        allowed=b.arange[None,None,:length]<=where[:,:,None]
        scores.view(len(where),-1,t,length).masked_fill_(~allowed[:,None],-torch.inf)
        probs,gap=change_probs(scores,self.weights[:,:,:length],self.ordinary[:,:,:length],self.fixed)
        self.gap=max(self.gap,float(gap))
        out=torch.bmm(probs,b.v[:,:length])
        dest.index_copy_(0,b.index,out.view_as(query))


def biased_pack(state, masks, room):
    pk=CPUDecode([state]*len(ARMS),room)
    pk.layers=[[BiasedBucket(b,i,pk.h,masks) for b in layer] for i,layer in enumerate(pk.layers)]
    return pk


def trace(pk, first, model, tok, lib, vocab, row, cut):
    # A second, teacher-forced continuation. The original prompt KV is unchanged.
    # All other slots are overwritten before use and future positions are causally masked.
    targets=sorted(row["top"])
    random.Random("prefix-v1/"+str(row["layout"])).shuffle(targets)
    order=[vocab.index(w) for w in targets]
    word_ids=lib["word_ids"]
    tail=pack_ids("".join(" "+w+"," for w in targets[:-1]),tok)
    require(len(tail)==18 and tail[::2]==word_ids[order[:-1]].tolist(), "teacher alignment")
    pk.at=cut
    z=pk.forward(model,torch.tensor([tail]*len(ARMS)),last_states=len(tail))
    records={a:dict(remaining=[],all_words=[]) for a in ARMS}
    for j in range(10):
        logits=first if j==0 else model.lm_head(z[:,2*j-1]).float()
        require(bool(logits.isfinite().all()),"non-finite teacher")
        if j:
            seen=torch.tensor(tail[:2*j])[None].expand(len(ARMS),-1)
            logits=repeat_penalty(logits,seen,torch.tensor([1.]*(len(ARMS)-1)+[1.1])[:,None])
        w=logits.index_select(1,word_ids)
        p=w.softmax(-1)[:,order[j:]].sum(-1).clamp(max=1.)
        mass=logits.softmax(-1).index_select(1,word_ids).sum(-1).clamp(max=1.)
        for k,a in enumerate(ARMS):
            records[a]["remaining"].append(float(p[k]))
            records[a]["all_words"].append(float(mass[k]))
    return targets,records


def generate(model,tok,pk,q):
    stop=stop_tokens(model,tok)
    first=pk.forward(model,torch.tensor([q]*len(ARMS)))
    require(bool(first.isfinite().all()),"non-finite prompt")
    mult=torch.tensor([1.]*(len(ARMS)-1)+[1.1])[:,None]
    seq=first.argmax(1,keepdim=True)
    prior=[seq]
    done=(seq==torch.tensor(stop)).any(1)
    for _ in range(MAX_NEW-1):
        if done.all():
            break
        logits=pk.forward(model,seq)
        require(bool(logits.isfinite().all()),"non-finite free logits")
        logits=repeat_penalty(logits,torch.cat(prior,dim=1),mult)
        seq=logits.argmax(1,keepdim=True)
        prior.append(seq)
        done |= (seq==torch.tensor(stop)).any(1)
    out={}
    for a,ids in zip(ARMS,torch.cat(prior,dim=1).tolist(),strict=True):
        ids=ids[:next((i+1 for i,x in enumerate(ids) if x in stop),len(ids))]
        out[a]=dict(tokens=ids,stopped=ids[-1] in stop,
                    text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
    return out,first


@torch.inference_mode()
def run(name, model, tok, row, lib, vocab, version):
    start=time.monotonic()
    enough()
    doc=row["id"]
    print(now(),name,doc,"start",flush=True)
    orig=json.loads((trial.RAW/f"{name}_{doc}.json").read_text())
    probe=json.loads((VOUT/"raw"/f"{name}_{doc}.json").read_text())
    require(orig["version"]==sha((PARENT/"protocol.json").read_bytes()) and
            probe["version"]==sha((VOUT/"protocol.json").read_bytes()),"old versions")
    x,meta,seq,suffix=read(name,doc,row["context"],tok)
    states,sizes,chosen=trial.prepare(x)
    state=states[trial.ARMS.index("128.peak")]
    del states,x
    require(sizes==orig["sizes"]==probe["sizes"],"different compressed cache")
    masks,info,votes=interventions(state,chosen["128"],seq,lib,vocab,row,name)
    require(votes==probe["votes"]["128"]["peak"],"V vote mismatch")
    _,q=trial.prompts(tok,row,suffix)
    ref=CPUDecode([state],len(q)).forward(model,torch.tensor([q]))[0]
    pk=biased_pack(state,masks,len(q)+MAX_NEW)
    t=time.monotonic()
    print(now(),name,doc,"prepared",round(t-start,2),flush=True)
    lists,first=generate(model,tok,pk,q)
    replay_gap=float((first[0]-ref).abs().max())
    require(replay_gap<=.002 and ref.argmax()==first[0].argmax(),"unmodified attention mismatch")
    require(torch.allclose(first[0],first[-1],atol=.002,rtol=0.),"repeat arm mismatch")
    replay={a:lists[a]["tokens"]==orig["lists"]["128.peak"][m]["tokens"]
            for a,m in (("base","1.0"),("repeat11","1.1"))}
    tf=time.monotonic()
    print(now(),name,doc,"free",round(tf-t,2),replay,flush=True)
    targets,teacher=trace(pk,first,model,tok,lib,vocab,row,len(q))
    mass_gap=max(b.gap for layer in pk.layers for b in layer)
    require(mass_gap<=2e-6,"mass not conserved")
    obj=dict(model=name,id=doc,version=version,cache=sizes["128.peak"],lists=lists,
             replay_gap=replay_gap,replay=replay,mass_gap=mass_gap,seconds=time.monotonic()-start,
             teacher_order=targets,teacher=teacher,**info)
    atomic(RAW/f"{name}_{doc}.json",dump(obj))
    print(now(),name,doc,"saved",round(obj["seconds"],1),mass_gap,flush=True)


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("job",choices=["freeze",*MODELS])
    name=arg.parse_args().job
    if name=="freeze":
        freeze()
        return
    with (OUT/(name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=(OUT/"protocol.json").read_text()
        require(dump(spec())==protocol,"changed study")
        model=None
        for row in cases():
            if (OUT/"PAUSE").exists() or (PARENT/"PAUSE").exists():
                return
            if (RAW/f"{name}_{row['id']}.json").exists():
                continue
            if model is None:
                model,tok=load(name)
                lib,vocab=get(name)
            run(name,model,tok,row,lib,vocab,sha(protocol.encode()))


if __name__=="__main__":
    main()
