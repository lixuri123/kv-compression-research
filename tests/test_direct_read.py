import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
from anchor_codec import Image,Layout,encode
from direct_read import read,DirectDecode
from cpu_decode import CPUDecode,Store


def draw(policy,seed=123):
    torch.manual_seed(seed)
    n=459
    x=torch.randn(2,2,n+8,2,128).bfloat16()
    scores=torch.rand(2,2,n)
    scores[0,0]=0
    cap=policy.overhead(4)+policy.price*300
    return encode(x,scores,policy,cap)[0]


@pytest.mark.parametrize("policy",[Layout(),Layout(16,16),Layout(16,4,3,2),
                         Layout(4,0,4,3),Layout(2,2),Layout(2,16,2,4)])
def test_direct_causal_read(policy):
    image=draw(policy)
    rows,lengths=image.rows(torch.float32)
    chunks=rows.split(lengths.flatten().tolist())
    q=torch.randn(2,4,5,128)
    k=torch.randn(2,8,128)
    v=torch.randn(2,8,128)
    for layer in range(2):
        for offset in (0,3):
            calculated=read(image,layer,q,k,v,offset)
            truth=torch.empty_like(q)
            for i in range(2):
                history=chunks[layer*2+i]
                for j in range(5):
                    s=offset+j+1
                    K=torch.cat((history[:,0],k[i,:s]))
                    V=torch.cat((history[:,1],v[i,:s]))
                    truth[i,:,j]=((q[i,:,j]@K.T)/(128**.5)).softmax(-1)@V
            torch.testing.assert_close(calculated,truth,rtol=2e-5,atol=5e-6)
    with pytest.raises(ValueError):read(image,0,q,k,v,4)
    with pytest.raises(ValueError):read(image,0,q,k.double(),v,0)
    image.raw[0]=0
    with pytest.raises(ValueError):read(image,1,q,k,v,0)


@pytest.mark.parametrize("cls,cfg",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@torch.inference_mode()
def test_no_dense_history(cls,cfg,monkeypatch):
    images=[draw(Layout()),draw(Layout(16,16,3,2)),draw(Layout(4,0))]
    states=[Store(*img.rows(torch.float32),img.n+img.fields.tail) for img in images]
    model=cls(cfg(vocab_size=251,hidden_size=256,intermediate_size=384,num_attention_heads=4,
               num_key_value_heads=2,num_hidden_layers=2,head_dim=128,attn_implementation="sdpa")).eval()
    def illegal(*args,**kw):raise AssertionError("unexpected expansion")
    monkeypatch.setattr(Image,"rows",illegal)
    direct=DirectDecode(images,10)
    assert direct.historical_bytes==sum(len(i.serialize()) for i in images)
    assert direct.live_bytes==3*2*2*10*128*8
    ref=CPUDecode(states,10)
    for part in (5,1,3,1):
        inp=torch.randint(0,250,(3,part))
        torch.testing.assert_close(direct.forward(model,inp),ref.forward(model,inp),atol=1e-5,rtol=1e-5)

