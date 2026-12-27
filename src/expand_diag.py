"""Question-time error diagnostics. Invoke only after teacher-free answers are fixed."""
import math
import torch
import numpy as np
from cpu_decode import CPUDecode,prefix_compare
import head_precision as hp
from expand_methods import MAX_STEPS,ARMS,SAME,references


def attention(x,states,masks,queries,arms=ARMS):
    """Same selected slots, excluding learned restoration rows. Keep V exact in the second column."""
    n=x["plus"].size(-1)
    stats={}
    for f in (64,128):
        labels=[f"{f}.code.{m}" for m in SAME if f"{f}.code.{m}" in arms]
        if not labels:continue
        block=masks[arms.index(labels[0])-1]
        if not all(np.array_equal(masks[arms.index(key)-1],block) for key in labels):
            raise ValueError("different support")
        mask=torch.from_numpy(np.unpackbits(block,axis=-1,bitorder="little",count=n)).bool()
        use=torch.nn.functional.pad(mask,(0,8),value=True)
        ref=x["rows"][use]
        lengths=use.sum(-1).flatten()
        if not all(torch.equal(states[arms.index(key)].counts.flatten(),lengths) for key in labels):
            raise ValueError("different row count")
        start=lengths.cumsum(0)-lengths
        result=torch.empty((len(labels),len(lengths),3))
        for ix in lengths.argsort().split(12):
            lens=lengths[ix]-8
            j=torch.arange(int(lens.max()))[None,:]
            valid=j<lens[:,None]
            at=start[ix,None]+j.clamp(max=lens[:,None]-1)
            q=queries[ix]
            def logits(keys):
                raw=torch.bmm(q,keys.transpose(1,2))/math.sqrt(128)
                return raw.masked_fill_(~valid[:,None],-torch.inf)
            data=ref[at].float()
            y=logits(data[:,:,0])
            p=y.softmax(-1)
            target=torch.bmm(p,data[:,:,1])
            norm=target.square().mean((1,2)).clamp_min(1e-12)
            for i,key in enumerate(labels):
                current=states[arms.index(key)].rows[at].float()
                zz=logits(current[:,:,0])
                probs=zz.softmax(-1)
                delta=(zz-y).masked_fill_(~valid[:,None],0)
                result[i,ix,0]=(delta.square()*p).sum(-1).mean(-1)
                for k,v in enumerate((data[:,:,1],current[:,:,1]),start=1):
                    z=torch.bmm(probs,v)
                    result[i,ix,k]=(target-z).square().mean((1,2))/norm
        if not result.isfinite().all():raise ValueError("invalid attention error")
        stats.update((tag,z.numpy()) for tag,z in zip(labels,result,strict=True))
    return stats


@torch.inference_mode()
def diagnostics(model,x,states,masks,prompt,full,arms=ARMS):
    if not full:raise ValueError("no full continuation")
    q=hp.future(model,x["rows"],prompt)
    head=attention(x,states,masks,q,arms)
    del q
    pts,refs,labels=references(x,states,masks,arms)
    ids=full[:MAX_STEPS]
    pk=CPUDecode(pts,len(prompt)+len(ids))
    # The oracle uses extra memory only in this offline diagnostic.
    observed=prefix_compare(model,pk,prompt,ids,refs,block=3)
    if observed.shape!=(len(labels),len(ids),4):raise ValueError("teacher shape")
    return dict(heads=np.stack(list(head.values())),head_names=np.asarray(list(head)),
                 trajectory=observed.numpy(),teacher_names=np.asarray(labels),
                 teacher_ids=np.asarray(ids),oracle=np.asarray(refs))
