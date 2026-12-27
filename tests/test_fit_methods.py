import numpy as np
import torch
import fit_methods as f


def sample():
    torch.manual_seed(27)
    l,h,n=2,2,2096
    src=torch.randn(l,h,n+8,2,128).bfloat16()
    pred=torch.rand(l,h,4,n)
    s=dict(plus=pred.max(2).values,plusgm=pred.mean(2),rows=src,
           original=torch.randn(l,h,8,2,128).bfloat16())
    raw=torch.rand_like(pred)
    s.update(gm=raw.mean(2),max=raw.amax(2))
    s.update(balance=(s["plus"]*s["plusgm"]).sqrt(),scale=.75+.6*torch.rand_like(s["plus"]),
             residual=torch.ones_like(s["plus"]),fitted=torch.zeros_like(s["plus"]))
    return s


@torch.inference_mode()
def test_fit_all():
    x=sample()
    stores,stats,bitmaps=f.prepare(x)
    assert len(stores)==len(f.ARMS)==len(stats)==37 and len(bitmaps)==36
    assert all(d["payload"]<=d["limit"] for d in stats)
    labels=f.ARMS
    for factor in (64,128):
        i=[labels.index(f"{factor}.code.{k}") for k in f.SAME]
        assert all(np.array_equal(bitmaps[k-1],bitmaps[i[0]-1]) for k in i)
        assert len(set(stats[k]["payload"] for k in i))==1
        assert len(set(stats[k]["sha"] for k in i))==len(i)
        for k in i[1:-2]:
            assert torch.equal(stores[k].rows[:,1],stores[i[0]].rows[:,1])
    for k in (1,2,3,4):
        tail=stores[k].rows.split(stores[k].counts.flatten().tolist())[0][-8:]
        ref=x["original"][0,0] if k<3 else x["rows"][0,0,-8:]
        assert torch.equal(tail,ref)
    data=f.measure_after(x,stores,bitmaps,torch.randn(4,10,128))
    assert len(data)==16 and all(a.shape==(4,3) and np.all(a>=0) for a in data.values())


def test_permuted_within_head():
    count=torch.tensor([4,11,0,1,3,7])
    x=torch.linspace(.78,1.34,int(count.sum()))
    y=f.factors(x,"permutation",count)
    z=f.factors(x,"headmean",count)
    assert not torch.equal(x,y)
    for a,b,c in zip(x.split(count.tolist()),y.split(count.tolist()),z.split(count.tolist())):
        assert torch.equal(a.sort().values,b.sort().values)
        assert (c==a.mean()).all()


def test_direction_replay_controls():
    x=sample()
    a=f.selector(x,"noise_a");b=f.selector(x,"noise_b")
    torch.testing.assert_close((a+b)/2,x["plus"])
    assert float(((a/x["plus"])-1).abs().max())<.0251
    assert torch.equal(f.selector(x,"peak"),x["plus"])
    assert torch.equal(f.selector(x,"balanced_peak"),x["balance"])
