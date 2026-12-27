import numpy as np
import torch
import pytest
import expand_methods as ex


def sample():
    torch.manual_seed(6112)
    l,h,n=2,2,2080
    s=torch.rand(l,h,n);s[0,0]=0
    z=dict(plus=s,plusgm=torch.rand_like(s),gm=torch.rand_like(s),
           rows=torch.randn(l,h,n+8,2,128).bfloat16(),original=torch.randn(l,h,8,2,128).bfloat16(),
           scale=torch.rand_like(s)*.38+.9,residual=torch.rand_like(s))
    z["fitted"]=z["residual"]*torch.rand_like(s)
    z["balance"]=(s*z["plusgm"]).sqrt()
    return z


def test_all():
    x=sample()
    pk,info,m=ex.prepare(x)
    assert len(pk)==len(ex.ARMS)==44 and len(m)==43
    assert all(r["payload"]<=r["limit"] for r in info)
    for f in (64,128):
        idx=[ex.ARMS.index(f"{f}.code.{k}") for k in ex.SAME]
        assert all(np.array_equal(m[i-1],m[idx[0]-1]) for i in idx)
        assert all(torch.equal(pk[i].rows[:,1],pk[idx[0]].rows[:,1]) for i in idx[:-1])
        assert len({info[i]["sha"] for i in idx})==len(idx)
    traces,which,names=ex.references(x,pk,m)
    assert len(traces)==len(which)==len(names)==21
    assert names[0]=="full" and which[0]==0
    for i,k in enumerate(names[1:],1):
        f=int(k.split(".")[0])
        assert names[which[i]]==f"{f}.oracle"
        assert torch.equal(traces[i].counts,traces[which[i]].counts)
        if k.endswith("oracle"):
            j=ex.ARMS.index(f"{f}.code.peak")
            take=torch.from_numpy(np.unpackbits(m[j-1],axis=-1,bitorder="little",count=x["plus"].size(-1))).bool()
            assert torch.equal(traces[i].rows,x["rows"][torch.nn.functional.pad(take,(0,8),value=True)])


def test_shuffle():
    a=torch.arange(10)
    s=torch.tensor([.1,.4,.3,.8,.2,.8,.1,.3,.7,.4])
    b=ex.neighbors(a,s,torch.tensor([[5,0],[4,1]]))
    assert b.tolist()==[0,3,4,1,2,8,7,6,5,9]


def test_blending():
    torch.manual_seed(312)
    # In the interior the alternative exactly solves the norm-centered scalar regression.
    b=torch.rand(20);a=b+.16;r=torch.rand(20)+1
    z=(a*b+r)/(b*b+r)
    norm=torch.rand(20)*.18+1
    fitted=ex.prior_multiplier(z,(a-b).square()/r,(a-b*z).square()/r,norm)
    torch.testing.assert_close(fitted,(a*b+r*norm)/(b*b+r))
    with pytest.raises(ValueError):ex.prior_multiplier(z,r,r*2,norm)


@torch.inference_mode()
def test_diagnostics():
    from transformers import LlamaForCausalLM,LlamaConfig
    import expand_diag as diag
    import fit_methods
    import head_precision
    x=sample()
    model=LlamaForCausalLM(LlamaConfig(vocab_size=71,hidden_size=256,num_attention_heads=4,head_dim=128,
            num_hidden_layers=2,num_key_value_heads=2,intermediate_size=256,attn_implementation="sdpa")).eval()
    states,_,masks=ex.prepare(x)
    q=[1,5,61]
    values=diag.diagnostics(model,x,states,masks,q,list(range(16)))
    assert values["trajectory"].shape==(21,12,4)
    for i,k in enumerate(values["oracle"]):
        if i==k:assert np.max(np.abs(values["trajectory"][i,:,1]))<1e-6
    future=head_precision.future(model,x["rows"],q)
    ref=fit_methods.measure_after(x,states,masks,future,ex.ARMS)
    assert len(ref)==14
    for key,expected in ref.items():
        idx=values["head_names"].tolist().index(key)
        np.testing.assert_allclose(values["heads"][idx],expected,atol=1e-6,rtol=1e-5)

