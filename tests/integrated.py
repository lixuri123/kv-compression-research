"""Compare exact batch replay and graph vs standard inference and validate secondary arms."""
import os,sys
from experiment import *
from fast_grad import kvgrad
from worker import pairset,ruler

@torch.no_grad()
def main():
    name=sys.argv[1]
    engine=Engine(name)
    model,tok=engine.model,engine.tok
    for batch in (1,7,2,7):
        row=ruler('dev')[batch-1][0]
        doc=pack_ids(row['context'],tok)
        x=tensor([engine.prefix+doc])
        n=x.size(1)
        kv,saved=prefill(model,x,False)
        mask=torch.rand((batch,len(kv),engine.nheads,n),device='cuda')<.05
        mask[:,:,:,:4]=True
        mask[0]=True
        if batch==1 and '--verify-optional-grad' in sys.argv:
            s,t=once(lambda:kvscore(model,tok,x,kv,engine.prefix,engine.suffix,True))
            u,t2=once(lambda:kvgrad(model,tok,x,kv,engine.prefix,engine.suffix))
            diff=(s.float()-u.float()).abs()
            a=selection(s,'kvgrad',n,.05)
            b=selection(u,'kvgrad',n,.05)
            overlap=(a & b).sum()/a.sum()
            print('grad',diff.max().item(),diff.mean().item(),overlap.item(),t,t2,'peak',torch.cuda.max_memory_allocated()/2**20)
            assert overlap>.99
        q=pack_ids(row['question'],tok)+engine.suffix+pack_ids(row['answer_prefix'],tok)
        refs=[]
        for flag in ['0','1','1']:
            os.environ['USE_GRAPHS']=flag
            p=Packed(kv,mask,len(q)+32,tensor([n]*batch))
            text,ttft,tpot=generate(model,tok,p,q,32)
            refs.append(text)
            print('graph',batch,flag,ttft,tpot,refs[-1]==refs[0],text[0])
            assert text==refs[0]
    print('graph PASS')
    os.environ['FAST_GRAD']='0'
    for key,rs,methods,ratios in [
        ('pair',pairset(tok)[0],CORE,[.05]),
        ('attic',ruler('dev')[0],EXTRA,[.05,.03,.1,.2]),
        ('core',ruler('dev')[0],CORE,BUDGETS)]:
        t=clock()
        items=engine.run(rs,methods,ratios,ROOT/'results/checks'/(key+'.npz'),key=='pair',key=='core')
        print('group',key,len(items),clock()-t,items[0]['peak_mb'])
        for i in items:
            print(i['method'],i['arm'],i['id'],i['keep'],i['score'],i['pred'][:35].replace('\n',' '))
        assert len({i['kv_bytes'] for i in items if i['keep']==.05})==1
    print('passed')
main()

