import pytest
from types import SimpleNamespace
import torch
from mass_ops import adjust, Intervention, lse_view, repeat_penalty
from mass_plan import ARMS,BUDGETS,FREE,TRACE,subjects
from mass_run import unpack_retention,trace_stats
from public_errors import labels,answers,audit
from devpanel import sample


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_biased_softmax_matches_explicit_ragged(dtype):
    torch.manual_seed(7)
    n,h,g,d,qlen=5,2,4,128,5
    b=n*h
    lengths=torch.tensor([17,29,18,32,25,17,41,33,21,30])
    start=torch.cat([torch.zeros(1,dtype=torch.long),lengths.cumsum(0)])
    p=SimpleNamespace(n=n,h=h,starts=start,capacity=17,l=1,
                      base=(lengths-qlen-1)[None],offset=qlen,
                      next=(start[:-1]+lengths-qlen-1)[None],cu=start[None])
    a_scales=[1,.5,2.,.25,4.]
    q_scales=[1,1,.25,1,2.]
    intervene=Intervention(p,qlen,q_scales,a_scales)
    q=torch.randn((b,g,d),dtype=dtype)
    k,v=[torch.randn((int(start[-1]),1,d),dtype=dtype) for _ in range(2)]
    base,expected,stats,norm=[],[],[],[]
    for i in range(b):
        keys=k[start[i]:start[i+1],0].float()
        val=v[start[i]:start[i+1],0].float()
        logits=q[i].float()@keys.T/(d**.5)
        prob=logits.softmax(-1)
        base.append(prob@val)
        norm.append(logits.logsumexp(-1))
        stats.append(torch.stack([prob[:, -qlen-1:-1].sum(1),prob[:,-1]],-1))
        weights=torch.ones_like(logits)
        weights[:,-qlen-1:-1]=q_scales[i//h]
        weights[:,-1]=a_scales[i//h]
        expected.append((logits+weights.log()).softmax(-1)@val)
    out=torch.stack(base).to(dtype)
    lse=torch.stack(norm)
    response=intervene.layer(p,0,q,k,v,out,lse.unsqueeze(-1))
    assert torch.equal(response[:h],out[:h])
    assert torch.allclose(response.float(),torch.stack(expected),atol=1e-5 if dtype==torch.float32 else .009)
    assert torch.allclose(intervene.latest[0],torch.stack(stats).reshape(n,h,g,2).mean((1,2)),atol=.00001)
    assert torch.equal(lse,lse_view(lse.T,b,g))
    with pytest.raises(ArithmeticError):intervene.layer(p,0,q,k,v,out,lse+.2)


def test_traces_and_penalty():
    assert len(FREE)==16 and len(ARMS)==18
    logits=torch.tensor([[1.,-.4,1.2,2.]]).expand(18,-1).clone()
    seen=torch.tensor([[1,1,3]]).expand(18,-1)
    step=repeat_penalty(logits,seen,torch.tensor([2.]))
    assert torch.allclose(step[0],torch.tensor([1.,-.8,1.2,1.]))
    assert torch.equal(logits,repeat_penalty(logits,seen,torch.ones(18,1)))
    trace=trace_stats(logits,torch.full((18,),2),seen)
    assert trace.shape==(3,3)
    assert (trace[:,1]==0).all()
    assert torch.allclose(trace[:,2],logits.softmax(1)[TRACE][:,[1,3]].sum(1))


def test_frozen_masks():
    n=1000
    samples=[]
    for b in BUDGETS:
        src=n if b==1 else round(b*n)-8
        mask=(torch.arange(n)<src)[None,None,:].expand(4,2,-1)
        samples.append(("full" if b==1 else "restore",b,mask,None,n if b==1 else n+8,0.))
    matrix,pos=unpack_retention(samples,8)
    assert not matrix[0,...,n:].any() and matrix[1:,...,n:].all()
    assert list(pos.values())==[n,n+8,n+8]
    samples[2][2][0,0,1]=False
    with pytest.raises(ValueError):unpack_retention(samples,8)


def test_example_confounds_and_numbering():
    assert len(subjects())==5 and len(answers("1. one 2. two") or [])==0
    for row in sample(50).values():
        if row['task']!='cwe':continue
        targets,words,demo,prior=labels(row)
        assert targets<=words and not demo&words and prior<=demo
        x=row['answers'][0]
        gen=" ".join(f"{i}. **{x}**" for i in range(1,11))
        counts=audit(row,gen)
        assert counts["correct"]==1 and counts["repeat"]==counts["repeated_target"]==9
        assert audit(row,"no numbered response")["numbered"]==0
