"""CPU parity with a small random model of each architecture."""

import time
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
import fast_grad, scoring
from packed import as_tuple
class Tokenizer:
    def encode(self, text, **kw):
        return torch.tensor([[ord(c)%115+5 for c in text[:(5 if "starting" not in text else 13)]]])
tok=Tokenizer()
torch.manual_seed(5109)
torch.set_num_threads(3)
for cls, conf in [(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)]:
    for dtype in [torch.float32,torch.bfloat16]:
        cfg=conf(vocab_size=130,hidden_size=64,intermediate_size=128,num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=3,head_dim=16,attn_implementation="sdpa")
        model=cls(cfg).to(dtype=dtype).eval()
        for n,p,bs,inference in [(256*9 + 45,5,4,False),(256*9,3,8,True),(256,0,4,False),(257,5,4,True)]:
            with torch.inference_mode(inference), torch.no_grad():
                ids=torch.randint(1,125,(1,n+p))
                prefix = ids[0,:p].tolist()
                suffix = [4,1,5,9]
                kv=as_tuple(model.model(input_ids=ids,use_cache=True).past_key_values)
                saved=[(k.clone(),v.clone()) for k,v in kv]
                start=time.perf_counter()
                ref=scoring.kvscore(model,tok,ids,kv,prefix,suffix,True)
                mid=time.perf_counter()
                pred=fast_grad.kvgrad(model,tok,ids,kv,prefix,suffix,batch_size=bs)
                end=time.perf_counter()
                diff=(ref.float()-pred.float()).abs()
                print(cls.__name__,dtype,"n",n,"bs",bs,"inference",inference,"max",diff.max().item(),"mean",diff.mean().item(),"ratio",float((ref==pred).float().mean()),"time",round(mid-start,3),round(end-mid,3))
                assert pred.shape==(3,2,n+p)
                assert torch.isfinite(pred).all()
                assert all(torch.equal(a,k) and torch.equal(b,v) for (a,b),(k,v) in zip(saved,kv))
                assert all(x.requires_grad for x in model.parameters())
                assert not any(layer.self_attn._forward_hooks for layer in model.model.layers)
                torch.testing.assert_close(ref,pred,atol=5e-6 if dtype==torch.float32 else 2e-4,rtol=5e-5 if dtype==torch.float32 else 0.02)
print("PASS")
