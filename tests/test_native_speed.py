import pytest
import torch
from native_speed import dense,schedule
from anchor_codec import Layout,encode
from direct_read import read


@pytest.mark.parametrize("precision",[torch.float32,torch.bfloat16])
@torch.inference_mode()
def test_native_reference(precision):
    torch.manual_seed(4180)
    lengths=torch.tensor([1,93,1023,11],dtype=torch.int32)
    rows=torch.randn(sum(lengths),2,128).to(precision)
    q=torch.randn(4,4,1,128)
    k=torch.randn(4,41,128)
    v=torch.randn_like(k)
    y=dense(rows,lengths,q,k,v)
    for i,x in enumerate(rows.float().split(lengths.tolist())):
        keys=torch.cat((x[:,0],k[i]))
        values=torch.cat((x[:,1],v[i]))
        ref=((q[i,:,0]@keys.T)/(128**.5)).softmax(-1)@values
        torch.testing.assert_close(y[i,:,0],ref,rtol=1e-5,atol=4e-6)
    with pytest.raises(ValueError):dense(rows,lengths+1,q,k,v)


def test_sweep():
    torch.manual_seed(480)
    policy=Layout()
    src=torch.randn(2,2,547,2,128).bfloat16()
    scores=torch.rand(2,2,539)
    x,_=encode(src,scores,policy,policy.overhead(4)+175*68)
    q=torch.randn(2,4,1,128)
    k=torch.randn(2,5,128)
    v=torch.randn_like(k)
    captures=[(q,k,v,read(x,j,q,k,v,4)) for j in range(2)]
    stats=schedule(x,captures,src[:,:,:539],5)
    assert stats["max_error"]<1e-5
    assert len(stats["samples_ms"])==5
    assert all(len(x)==5 for x in stats["samples_ms"].values())
