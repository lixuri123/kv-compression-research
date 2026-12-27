import sys,json
from packed import *
from scoring import *
import restore
@torch.no_grad()
def run():
    name=sys.argv[1]
    row=json.loads((ROOT/'data/ruler.jsonl').read_text().splitlines()[0])
    model,tok=setup(name)
    prefix,suffix=template(tok)
    obj=restore.prepare(model,name)
    model.requires_grad_(False)
    doc=pack_ids(row['context'],tok)
    ids=tensor([prefix+doc])
    question=pack_ids(row['question'],tok)+suffix+pack_ids(row['answer_prefix'],tok)
    n=ids.size(1)
    print(name,n,len(question),row['answers'])
    for j in range(2):
        t=clock()
        kv,saved=prefill(model,ids,True)
        print('prefill',clock()-t)
        t=clock()
        snap=snap_score(kv,saved)
        print('snap',clock()-t)
        t=clock()
        z=kvscore(model,tok,ids,kv,prefix,suffix)
        print('zip',clock()-t)
        t=clock()
        grad=kvscore(model,tok,ids,kv,prefix,suffix,True)
        print('grad',clock()-t)
        t=clock()
        extended=as_tuple(restore.append(model,as_cache(kv),obj))
        print('append',clock()-t)
        masks=[]; pos=[]
        for method,r,score in [('full',1.,z)]+[(m,r,s) for m,s in [('snap',snap),('kvzip',z),('kvgrad',grad),('restore',z)] for r in (.05,.03,.1,.2)]:
            rest=8 if method=='restore' else 0
            mask=selection(score,method,n,r,rest)
            masks.append(F.pad(mask,(0,8),value=bool(rest)))
            pos.append(n+rest)
        t=clock()
        pk=Packed(extended,torch.stack(masks),len(question)+128,tensor(pos))
        print('pack',clock()-t,pk.stored_bytes)
        out,ttft,tpot=generate(model,tok,pk,question,128)
        print('out',ttft,tpot,out,'peak',torch.cuda.max_memory_allocated()/2**30)
run()

