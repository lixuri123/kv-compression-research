import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
import anchor_codec as ac
from direct_read import read
import lanes
from cpu_decode import CPUDecode,Store

pytestmark=pytest.mark.skipif(not lanes.supported(),reason="AVX-512F,BW")


def image(seed):
    torch.manual_seed(seed)
    cfg=ac.Layout()
    n=809
    kv=torch.randn(2,3,n+8,2,128).bfloat16()
    kv[:,:,4:n]+=torch.randn(2,3,1,2,128).bfloat16()
    scores=torch.rand(2,3,n)
    scores[0,0]=0
    return ac.encode(kv,scores,cfg,cfg.overhead(6)+cfg.price*759)[0]


@pytest.mark.parametrize("mag",[.01,1.,8.,55.])
def test_lanes(mag):
    img=image(370)
    y,count=img.rows(torch.float32)
    assert int(count[0,0])==12
    groups=y.split(count.sum(-1).tolist())
    q=torch.randn(3,4,1,128)*mag
    k=torch.randn(3,98,128)
    v=torch.randn_like(k)
    for n in (1,80,98):
        for i in range(2):
            direct=lanes.packed(img,i,q,k,v,n)
            torch.testing.assert_close(direct,read(img,i,q,k,v,n-1),rtol=.0004,atol=.00023)
            buf=groups[i]
            dense=lanes.dense(buf,count[i],q,k,v,n)
            torch.testing.assert_close(direct,dense,rtol=.0004,atol=.00025)
            bf=buf.bfloat16()
            b=lanes.dense(bf,count[i],q,k,v,n)
            torch.testing.assert_close(b,lanes.dense(bf.float(),count[i],q,k,v,n),atol=0,rtol=0)
            for h,part in enumerate(bf.split(count[i].tolist())):
                keys=torch.cat([part[:,0].float(),k[h,:n]])
                vals=torch.cat([part[:,1].float(),v[h,:n]])
                expect=((q[h,:,0]@keys.T)/128**.5).softmax(-1)@vals
                torch.testing.assert_close(b[h,:,0],expect,rtol=.0004,atol=.00025)
    with pytest.raises(ValueError):lanes.packed(img,1,q,k,v,99)
    img.raw[0]=0
    with pytest.raises(ValueError):lanes.packed(img,1,q,k,v,98)


@pytest.mark.parametrize("model_type,config",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@torch.inference_mode()
def test_model(model_type,config,monkeypatch):
    imgs=[image(8),image(5)]
    stores=[Store(*img.rows(torch.float32),img.n+img.fields.tail) for img in imgs]
    model=model_type(config(vocab_size=335,hidden_size=384,intermediate_size=416,num_attention_heads=12,
                    num_key_value_heads=3,num_hidden_layers=2,head_dim=128,attn_implementation="sdpa")).eval()
    def no(*a,**k):raise ValueError("dense expansion")
    monkeypatch.setattr(ac.Image,"rows",no)
    pk=lanes.PackedSteps(imgs,9)
    ref=CPUDecode(stores,9)
    for n in (6,1,1,1):
        x=torch.randint(335,(2,n))
        torch.testing.assert_close(pk.forward(model,x),ref.forward(model,x),rtol=.00002,atol=.00002)

