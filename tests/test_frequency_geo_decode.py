import math
import torch
import torch.nn.functional as F
from cpu_decode import Store
from frequency_geometry import scores, judge, METHODS
from frequency_geo_decode import prepare, select, mask_info


def test_block_knn_matches_dense():
    g=torch.Generator().manual_seed(82)
    for n in (16,132,261):
        v=torch.randn(n,128,generator=g).bfloat16()
        s=scores(v)
        a=F.normalize(v.float()-v.float().mean(0),dim=-1)
        dense=a@a.T
        dense.fill_diagonal_(-torch.inf)
        ranks=dense.sort(dim=1,descending=True).values
        for k,x in [("nearest",ranks[:,0]),("gap",ranks[:,0]-ranks[:,math.ceil(.1*n)-1])]:
            threshold=x.topk(round(n*.15)).values.min()
            assert torch.equal(s[k],x>=threshold)
    for n in (0,2,15):
        assert not any(z.any() for z in scores(torch.ones(n,4)).values())


def test_score_null():
    chosen=[torch.tensor([1,0,0,0],dtype=torch.bool)]
    m=judge(chosen,chosen,[torch.tensor([1,1,0,0],dtype=torch.bool)])
    assert m["enrichment"]==4 and m["selectivity"]==2 and m["purity"]==1


def test_decode_fixed_selection():
    torch.manual_seed(675)
    arms=["base","nearest4","gap4","random4","global2"]
    lengths=torch.tensor([[12,27,31,46]])
    store=Store(torch.randn(int(lengths.sum()),2,12),lengths,100)
    selections=select(store,METHODS,37)
    mask=mask_info(selections)
    assert len({mask["counts"][k] for k in (*METHODS,"random")})==1
    # Selection cannot use K.
    store.rows[:,0].normal_()
    assert mask_info(select(store,METHODS,37))==mask
    pk=prepare(store,arms,selections,5)
    n=len(arms)*4
    q=torch.randn(n,2,3,12)
    k,v=torch.randn(2,n,3,12)
    dst=torch.empty_like(q)
    for b in pk.layers[0]:
        b.apply(q,k,v,torch.arange(3),dst)
    old=store.rows.split(lengths.flatten().tolist())
    for h in range(n):
        j=h%4
        arm=arms[h//4]
        num=int(lengths[0,j])
        weights=torch.ones(num+3)
        if arm!="base":
            weights[4:num-8][selections[j][arm[:-1]]]=int(arm[-1])
        keys=torch.cat([old[j][:,0],k[h]])
        values=torch.cat([old[j][:,1],v[h]])
        for i in range(3):
            width=num+i+1
            x=q[h,:,i]@keys[:width].T/math.sqrt(12)
            p=x.softmax(-1)*weights[:width]
            expected=(p/p.sum(-1,keepdim=True))@values[:width]
            assert torch.allclose(dst[h,:,i],expected,atol=1.e-6,rtol=1.e-6)
