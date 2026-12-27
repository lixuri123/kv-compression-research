import torch
import pytest
import copy_signal as s
import replay_moments
import query_scores
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
from packed import as_cache,as_tuple
from test_replay_moments import Tokenizer


@pytest.mark.parametrize("cls,cfg",[(Qwen3ForCausalLM,Qwen3Config),(LlamaForCausalLM,LlamaConfig)])
@torch.inference_mode()
def test_exact_loss_and_replay(cls,cfg):
    torch.manual_seed(91)
    model=cls(cfg(vocab_size=161,hidden_size=256,intermediate_size=320,num_attention_heads=4,
             num_key_value_heads=2,num_hidden_layers=2,head_dim=128,attn_implementation="sdpa")).eval()
    prefix=[3,2,1,8,1];doc=torch.randint(1,146,(50,)).tolist();suffix=[42,7]
    ids=torch.tensor([prefix+doc])
    base=model(input_ids=ids,use_cache=True)
    past=as_tuple(base.past_key_values)
    rows=torch.stack([torch.stack([k[0],v[0]],dim=2) for k,v in past]).bfloat16()
    bank=tuple((u[None,:,:,0].float().contiguous(),u[None,:,:,1].float().contiguous()) for u in rows)
    plans=s.repeats(model.config,Tokenizer(),prefix,doc,suffix,chunk=17)
    losses,gap,ref,scale=s.score(model,rows,prefix,doc,plans)
    def loss(logits,w):
        return -logits[0,-len(w)-1:-1].log_softmax(-1).gather(1,torch.tensor(w)[:,None]).flatten()
    before=loss(base.logits,doc)
    after=[]
    for seg,z in plans:
        y=model(input_ids=torch.tensor([z]),past_key_values=as_cache(bank),use_cache=True)
        after.append(loss(y.logits,seg))
    torch.testing.assert_close(losses,torch.stack((before,torch.cat(after))),rtol=1.e-5,atol=5.e-6)
    assert gap.max()<.002
    fixture=replay_moments.compute(model,Tokenizer(),ids,prefix,suffix,bank,query_scores.base_grams(model),chunk=17)
    torch.testing.assert_close(scale,fixture["scale"],atol=5.e-5,rtol=1.e-5)
    torch.testing.assert_close(ref,fixture["plus"],atol=1.e-5,rtol=5.e-5)


def test_no_cross_chunk_label():
    p=[3,7];doc=[1,2,3];plans=[([1,2],[4,5,1,2]),([3],[7,3])]
    ids,pos,lengths,ix=s.join(p,doc,plans)
    assert lengths==[5,4,2]
    assert pos.tolist()==[[0,1,2,3,4,5,6,7,8,5,6]]
    assert ix.tolist()==[[1,2,3],[6,7,9]]
    assert ids[0,ix+1].tolist()==[doc,doc]
    with pytest.raises(ValueError):s.join(p,doc,plans[::-1])

