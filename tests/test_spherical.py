import torch,pytest
import spherical as s
from anchor_codec import encode,Layout,Image


def test_sphere():
    rot=s.orthogonal()
    torch.testing.assert_close(rot@rot.T,torch.eye(128),atol=1e-6,rtol=1e-6)
    torch.manual_seed(58)
    x=torch.randn(7200,128)
    x[0]=0.
    for bits,expected in [(1,.36),(2,.117),(3,.034),(4,.009)]:
        levels=s.centroids(bits)
        assert torch.equal(levels,-levels.flip([0]))
        ids=torch.bucketize(torch.nn.functional.normalize(x)@rot,.5*(levels[1:]+levels[:-1]))
        hat=(levels[ids]*x.norm(dim=1,keepdim=True))@rot.T
        ratio=float((hat-x).square().sum()/x.square().sum())
        assert abs(ratio-expected)<.006
        if bits>1:
            test=s.unpack(s.keydata(x,bits),bits)
            assert test[0].abs().max()==0
            torch.testing.assert_close(test,hat,atol=.00002,rtol=.0043)


@pytest.mark.parametrize("center",[True,False])
def test_sphere_round_trip(center):
    torch.manual_seed(11)
    src=torch.randn(2,2,611,2,128).bfloat16()
    score=torch.rand(2,2,603)
    score[0,0]=0
    cfg=Layout()
    src[:,:,4:-8]+=1.
    image,mask=encode(src,score,cfg,cfg.overhead(4)+cfg.price*601)
    buf=s.serialize(image,src,mask,center)
    with pytest.raises(ValueError):Image.parse(buf)
    with pytest.raises(ValueError):s.open_rows(image.serialize())
    assert len(buf)==image.size
    base,bl=image.rows()
    decoded,count=s.open_rows(buf)
    assert torch.equal(count,bl)
    known=src[torch.nn.functional.pad(mask,(0,8),value=True)]
    for u,v in zip(base.split(count.flatten().tolist()),decoded.split(count.flatten().tolist())):
        assert torch.equal(u[:4],v[:4])
        assert torch.equal(u[-8:],v[-8:])
    assert float((known.float()-decoded.float()).square().mean())<(.15 if center else .28)

