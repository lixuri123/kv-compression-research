"""CPU-only parity with official NVIDIA using actual local models and adapters."""

from pathlib import Path
import restore
from transformers import AutoModelForCausalLM, DynamicCache
from safetensors.torch import load_file
from kvpress import RestoreKVPress
import torch, gc, time
torch.set_num_threads(6)
@torch.inference_mode()
def check(path):
    when=time.monotonic()
    name = Path(path).name
    print(name,"loading weights",flush=True)
    with torch.inference_mode(False):
        m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={"":"cpu"},local_files_only=True,attn_implementation="sdpa").eval()
    print(m.__class__.__name__, "ready, s",time.monotonic()-when)
    ids=torch.tensor([[123,1234,455,98,131,946,99,543]])
    def prefill():
        return m(input_ids=ids, past_key_values=DynamicCache(), use_cache=True)
    x=prefill()
    r=restore.prepare(m,path)
    r=restore.prepare(m,path)
    y=prefill()
    assert torch.equal(x.logits,y.logits), "disabled adapter changed prefill"
    print("identical disabled logits",len(m.peft_config),r.num_restore_tokens)
    raw=load_file(restore._ROOT/r.model_name/"adapter_model.safetensors")
    trained={k.replace(".restorekv_plus.","."):v for k,v in m.named_parameters() if "lora_" in k}
    assert len(trained)==len(raw)==14*m.config.num_hidden_layers,(len(trained),len(raw))
    assert all(torch.equal(trained[k.removeprefix("base_model.model.")],v.to(trained[k.removeprefix("base_model.model.")].dtype)) for k,v in raw.items())
    print("all LoRA tensors match",len(raw))
    a=x.past_key_values
    b=y.past_key_values
    assert restore.append(m,a,r) is a
    assert all(torch.equal(x.keys[:,:,:8,:],y.keys) and torch.equal(x.values[:,:,:8,:],y.values) for x,y in zip(a.layers,b.layers))
    print("unchanged prefix; length",a.get_seq_length())
    press = RestoreKVPress(kvzip_plus_normalization=True)
    press.restore_embeddings = r.embeddings
    press.context_length = ids.shape[1]
    press._cache = b
    press.append_restore_tokens(m)
    assert all(torch.equal(x.keys,y.keys) and torch.equal(x.values,y.values) for x,y in zip(a.layers,b.layers))
    assert all(mod.disable_adapters for mod in m.modules() if hasattr(mod,"lora_A"))
    assert all(torch.isfinite(x.keys).all() and torch.isfinite(x.values).all() for x in a.layers)
    z=m(input_ids=torch.tensor([[500]]), past_key_values=a,use_cache=True)
    assert torch.isfinite(z.logits).all() and a.get_seq_length()==17
    print(name, "PASS exact equality against NVIDIA RestoreKVPress; decode valid, s",round(time.monotonic()-when,1))

if __name__ == "__main__":
    from packed import QWEN, LLAMA, local_model
    for name in (QWEN, LLAMA):
        check(local_model(name))
        gc.collect()
