import math
import torch
import pytest

from cpu_decode import Store
from frequency_attention import (change_probs,permuted,biased_pack,ARMS,FACTORS,FIXED,identify)


def test_local_conservation():
    x=torch.tensor([[[-1.,3.,2.,0.,-torch.inf]],[[4.,1.,-2.,3.,-torch.inf]],[[2.,2.,2.,1.,1.]]])
    w=torch.tensor([[[1.,4.,1.,1.,1.]],[[1.,4.,1.,1.,1.]],[[1.,1.,1.,1.,1.]]])
    o=torch.tensor([[[False,True,True,False,False]],[[False,True,True,False,False]],[[False]*5]])
    fixed=torch.tensor([True,False,True])[:,None,None]
    p,g=change_probs(x,w,o,fixed)
    z=x+w.log()
    z[0,0,1:3]+=x[0,0,1:3].logsumexp(0)-z[0,0,1:3].logsumexp(0)
    assert float(g)<1e-6 and torch.allclose(z.softmax(-1),p,atol=2e-7,rtol=2e-6)
    assert torch.equal(p[-1],x[-1].softmax(-1))
    assert torch.equal(p[0,0,[0,3,4]],x[0,0].softmax(-1)[[0,3,4]])


def test_counts_and_ties():
    lib={"word_ids":torch.arange(11)}
    vocab=list('jihgfedcbak')
    ids=torch.tensor(list(range(11))+[12,12])
    votes,best,word,m,n=identify(ids,lib,vocab,[4,0,9],1)
    assert best==list('abcdefghij') and m.sum()==n.sum()==10
    assert not (n&~word).any() and torch.equal(n,permuted(m,word,[4,0,9],1))
    assert n[:4].sum()==4
    with pytest.raises(ValueError):
        permuted(torch.ones_like(m),word,[4,0,9],1)


def test_mixed_heads_against_dense():
    torch.manual_seed(15)
    h=3
    counts=torch.tensor([[12,15,21]])
    store=Store(torch.randn(int(counts.sum()),2,8),counts,21)
    masks=[torch.rand(len(ARMS),int(n)-12)>.5 for n in counts[0]]
    pack=biased_pack(store,masks,5)
    prefix=store.rows.split(counts.flatten().tolist())
    old=[(prefix[i%h][:,0],prefix[i%h][:,1]) for i in range(h*len(ARMS))]
    for t,begin in [(3,0),(1,3)]:
        q=torch.randn(len(old),2,t,8)
        k,v=torch.randn(2,len(old),t,8)
        dest=torch.empty_like(q)
        for b in pack.layers[0]:
            b.apply(q,k,v,torch.arange(t)+begin,dest)
        for i in range(len(old)):
            a,j=divmod(i,h)
            keys=torch.cat((old[i][0],k[i]))
            values=torch.cat((old[i][1],v[i]))
            end=int(counts[0,j])-8
            for u in range(t):
                length=len(keys)-t+u+1
                x=q[i,:,u]@keys[:length].T/math.sqrt(8)
                y=x.clone()
                y[:,4:end]+=masks[j][a]*math.log(FACTORS[a])
                if end>4 and FIXED[a]:
                    y[:,4:end]+=(x[:,4:end].logsumexp(-1)-y[:,4:end].logsumexp(-1))[:,None]
                assert torch.allclose(dest[i,:,u],y.softmax(-1)@values[:length],atol=6e-7,rtol=2e-6)
            old[i]=(keys,values)
