import torch
from transformers import LlamaConfig,LlamaForCausalLM,Qwen3Config,Qwen3ForCausalLM
import pytest
import stream_layers as stream
from cpu_decode import CPUDecode,Store


@torch.inference_mode()
@pytest.mark.parametrize("cfg,model",[(LlamaConfig,LlamaForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_streamed_same_logits(tmp_path,cfg,model,dtype):
    torch.manual_seed(451)
    cfg=cfg(hidden_size=64,head_dim=16,intermediate_size=178,num_attention_heads=4,num_key_value_heads=2,
          num_hidden_layers=2,vocab_size=87,tie_word_embeddings=False,attn_implementation="sdpa")
    src=model(cfg).eval().requires_grad_(False)
    # Cast only parameters. Finite precision rotation buffers are not checkpoint entries.
    for p in src.parameters():p.copy_(p.bfloat16().float())
    src.save_pretrained(tmp_path,max_shard_size="4KB",state_dict={k:w.to(dtype) for k,w in src.state_dict().items()})
    streamed=stream.load(tmp_path)
    contexts=[Store(torch.randn(4*n,2,16),torch.full((2,2),n),23) for n in [6,2,8,11]]
    ids=torch.randint(0,87,(4,7))
    ref=CPUDecode(contexts,11);mirror=CPUDecode(contexts,11)
    for x in [ids,ids[:,:2]]:
        target=ref.forward(src,x)
        actual=mirror.forward(streamed,x)
        torch.testing.assert_close(actual,target,rtol=0,atol=0)
    for i,b in enumerate(streamed.model.layers):
        for k,p in b.named_parameters():assert torch.equal(p,src.model.layers[i].state_dict()[k])

