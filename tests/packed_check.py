"""Compare packed inference against uncompressed HF and a dense explicit KV mask."""
from packed import *
import sys, json
@torch.no_grad()
def run(name):
    model,tok=setup(name)
    torch.manual_seed(3241)
    ids=tensor(pack_ids('The following set contains details of orders.\n'+
            ''.join(f'Customer Bird-{i} has order number {i*83+95221}.\n' for i in range(27)),tok))[None]
    n=ids.size(1)
    c=model.model(ids,use_cache=True).past_key_values
    kv=as_tuple(c)
    h=model.config.num_key_value_heads
    l=len(kv)
    shape=(l,h,n)
    masks=torch.stack([torch.ones(shape,device='cuda',dtype=torch.bool),
            torch.rand(shape,device='cuda')<.10,torch.rand(shape,device='cuda')<.37])
    masks[:,:,:,:5]=True
    q=tensor(pack_ids('Which order number belongs to Customer Bird-3?\nAnswer:',tok))[None]
    p=Packed(kv,masks, q.size(1)+9,tensor([n]*3))
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    old=ALL_ATTENTION_FUNCTIONS["sdpa"]
    def masked(module,query,key,value,attention_mask,**kw):
        t=query.size(2)
        a=masks[:,module.layer_idx].repeat_interleave(module.num_key_value_groups,dim=1)
        suffix=torch.ones((t,key.size(2)-n),device='cuda',dtype=torch.bool).tril(key.size(2)-n-t)
        allow=torch.cat([a[:,:,None,:].expand(-1,-1,t,-1),suffix[None,None].expand(3,query.size(1),-1,-1)],dim=-1)
        return old(module,query,key,value,allow,**kw)
    ALL_ATTENTION_FUNCTIONS.register("check_dense",masked)
    cache=as_cache(tuple(tuple(x.expand(3,-1,-1,-1) for x in pair) for pair in kv))
    deltas=[]
    for j in range(5):
        model.config._attn_implementation="sdpa"
        std=model(input_ids=q[:1],past_key_values=c,logits_to_keep=1).logits[0,-1].float()
        model.config._attn_implementation="check_dense"
        ref=model(input_ids=q.expand(3,-1),past_key_values=cache,logits_to_keep=1).logits[:,-1].float()
        got=p.forward(model,q.expand(3,-1))
        model.config._attn_implementation='sdpa'
        print('step',j,'max delta', (got-ref).abs().max().item(),(got[0]-std).abs().max().item(),
              'argmax',got.argmax(1).tolist(),ref.argmax(1).tolist(),int(std.argmax()))
        assert torch.isfinite(got).all()
        assert int(got[0].argmax())==int(std.argmax())
        dif=torch.nn.functional.cosine_similarity(got,ref)
        assert dif.min()>.997,dif
        deltas.append(dif.tolist())
        q=got.argmax(1,keepdim=True)
    print(json.dumps(dict(model=name,check="ok",cosines=deltas)))
run(sys.argv[1])

