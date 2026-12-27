import math
import numpy as np
import pytest
import torch
import channel_codec as c


def draw():
    torch.manual_seed(3957)
    s=torch.rand(3,3,2201)
    s[0,0].zero_()
    src=(torch.randn(3,3,2209,2,128)+torch.randn(3,3,1,2,128)*.2).bfloat16()
    return s,src


def qmin(x,dim):
    lo=x.amin(dim,keepdim=True)
    step=((x.amax(dim,keepdim=True)-lo)/3).bfloat16().float()
    return (lo+step*torch.round((x-lo)/step.clamp_min(1e-30)).clamp(0,3)).bfloat16()


@pytest.mark.parametrize("factor",[32,64,128])
def test_ragged_tf(factor):
    s,src=draw()
    limit=s.numel()*512//factor
    packet,m=c.encode(src,s,limit)
    y,count,beg=c.decode(packet)
    assert beg==2209 and torch.equal(count,m.sum(-1)+8)
    assert m[...,:4].all()
    z=m.clone();z[...,:4]=False
    vals=s.clone()
    vals[...,:4]=-1.
    assert vals[z].min()>=vals[~z].max()
    nextid=int(vals.masked_fill(z,-1.).argmax())//2201
    extra=80+(512 if int(count.flatten()[nextid]-12)%32==0 else 0)
    assert 0<=limit-len(packet)<extra
    assert len(packet)==64+(4+132*12)*9+80*int(z.sum())+512*sum(
                    (int(k)-12+31)//32 for k in count.flatten())
    assert int(count[0,0])==12
    for i,row in enumerate(y.split(count.flatten().tolist())):
        if len(row)==12:continue
        h,j=divmod(i,3)
        data=src[h,j,:2201][z[h,j]].float()
        key=torch.cat([qmin(t,0) for t in data[:,0].split(32)])
        value=qmin(data[:,1].reshape(-1,4,32),2).flatten(1)
        assert torch.equal(key,row[4:-8,0])
        assert torch.equal(value,row[4:-8,1])
    for d in (packet[:61],packet[:-1],packet+b"X",bytes(64)+packet[64:],packet[:64]+b"\xff"*4+packet[68:]):
        with pytest.raises(ValueError):c.decode(d)


def test_extreme_groups():
    s,src=draw()
    src.fill_(1.0)
    s.zero_()
    lim=c.fixed(9)+512+80
    with pytest.raises(ValueError):c.encode(src,s,lim-1)
    p,m=c.encode(src,s,lim)
    y,count,n=c.decode(p)
    assert int(count.sum())==109 and len(p)==lim and (y[4]==1.).all()

