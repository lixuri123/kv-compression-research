"""One full prefill per context. Selection never receives the question or gold answer."""
import json, os, time, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import attic, grade, pairs, restore
from packed import (Packed,as_cache,as_tuple,template,generate,pack_ids,pack_context,tensor,clock,ROOT,
                    QWEN,LLAMA,setup,stop_tokens)
from scoring import prefill,snap_score,kvscore,attic_scores,selection,force,encode_mask

CORE=['full','random','stream','snap','kvzip','kvgrad','restore']
EXTRA=['attic','restore_attic']
BUDGETS=[.05,.03,.1,.2]


def partitions(methods, mask_path, extra_path):
    if extra_path is None:
        return [(mask_path, list(range(len(methods))))]
    if mask_path == extra_path or set(methods) != set(CORE+EXTRA):
        raise ValueError("Expected joint RULER branches with distinct output files")
    return [(path,[i for i,m in enumerate(methods) if m in names])
            for path,names in ((mask_path,CORE),(extra_path,EXTRA))]


def archive_masks(parts, packed, tags, n, positions, qa):
    """Independent, locally indexed mask files even when the prefill is shared."""
    outputs = {}
    for path, indices in parts:
        path.parent.mkdir(parents=True, exist_ok=True)
        use_qa = any(tags[i].split(":")[1] in EXTRA for i in indices)
        with path.with_suffix(".tmp").open("wb") as fp:
            np.savez(fp,masks=packed[indices],fields=np.asarray(tags)[indices],n=np.int32(n),
                     continued=positions[indices],qa=np.asarray((qa or []) if use_qa else [],dtype=np.int32))
        path.with_suffix(".tmp").replace(path)
        for local_i, i in enumerate(indices):
            outputs[i] = (str(path.relative_to(ROOT)), local_i)
    assert len(outputs) == len(tags)
    return outputs


def once(fn):
    t=clock()
    out=fn()
    return out,(clock()-t)*1000


class Engine:
    def __init__(self,name):
        self.name=name
        self.model,self.tok=setup(name)
        self.adapter=restore.prepare(self.model,name)
        self.model.requires_grad_(False)
        self.prefix,self.suffix=template(self.tok)
        self.gpu=torch.cuda.get_device_name()+' #'+os.environ['CUDA_VISIBLE_DEVICES']
        self.nrest=self.adapter.num_restore_tokens
        self.nheads=self.model.config.num_key_value_heads
        self.nlayers=self.model.config.num_hidden_layers
        self.nbytes=2*self.model.config.head_dim*2

    def ask_self(self,kv):
        import graph
        tok=self.tok
        n=kv[0][0].size(2)
        prompt=attic.qa_prompt(tok,self.suffix)
        state=Packed(kv,torch.ones(1,len(kv),self.nheads,n,dtype=torch.bool,device='cuda'),
                     len(prompt)+attic.QA_LIMIT,tensor([n]))
        stop=set(stop_tokens(self.model,tok))
        ids=tensor([prompt])
        qa=[]
        runner=None
        for j in range(attic.QA_LIMIT):
            ids=state.forward(self.model,ids).argmax(-1,keepdim=True) if runner is None else runner.step(ids)
            v=ids.item()
            if v in stop: break
            qa.append(v)
            if j==0: runner=graph.start(self.model,state,ids)
        return qa

    def rank(self,doc_ids,methods,ratios,group=None):
        prefix,suffix=self.prefix,self.suffix
        model,tok=self.model,self.tok
        ids=tensor([prefix+doc_ids])
        n=ids.size(1)
        (kv,saved),pre=once(lambda: prefill(model,ids,'snap' in methods))
        cost={'full':0.0}
        scores={}
        def put(m,fn):
            scores[m],cost[m]=once(fn)
        shape=(self.nlayers,self.nheads,n)
        if 'snap' in methods:
            put('snap',lambda:snap_score(kv,saved))
        del saved
        if 'stream' in methods:
            def tail():
                s=torch.arange(n,device=ids.device,dtype=torch.float)
                s[:4]+=n
                return s.expand(shape)
            put('stream',tail)
        if 'random' in methods:
            seed=int.from_bytes(hashlib.sha256(np.asarray(doc_ids,'<i4').tobytes()).digest()[:4],'big')
            if group is not None:
                seed=124047+group
            def rnd():
                v=torch.rand(shape,device=ids.device,generator=torch.Generator(device='cuda').manual_seed(seed))
                v[:,:,:4]=2.
                return v
            put('random',rnd)
        if 'kvzip' in methods or 'restore' in methods:
            put('kvzip',lambda:kvscore(model,tok,ids,kv,prefix,suffix))
        if 'kvgrad' in methods:
            if os.getenv('FAST_GRAD')=='1':
                from fast_grad import kvgrad
                put('kvgrad',lambda:kvgrad(model,tok,ids,kv,prefix,suffix))
            else:
                put('kvgrad',lambda:kvscore(model,tok,ids,kv,prefix,suffix,True))
        qa=None
        if any(m in EXTRA for m in methods):
            qa,tqa=once(lambda:self.ask_self(kv))
            if len(ratios)==1:
                r=ratios[0]
                put(('attic',r),lambda:attic_scores(model,tok,doc_ids,kv,prefix,suffix,[r],qa)[r])
                cost['attic',r]+=tqa
            else:
                # The QA input, full KV, hook and chunk boundaries do not depend on r.
                times={}
                batch=attic_scores(model,tok,doc_ids,kv,prefix,suffix,ratios,qa,timing=times)
                for r in ratios:
                    scores['attic',r]=batch[r]
                    cost['attic',r]=tqa+times[r]
        needs='restore' in methods or 'restore_attic' in methods
        if needs:
            kv,tr=once(lambda:as_tuple(restore.append(model,as_cache(kv),self.adapter)))
        else: tr=0
        ret=[]
        for m in methods:
            if m=='full':
                mask=torch.ones(shape,device='cuda',dtype=torch.bool)
                ret.append((m,1.,mask,None,n,0.))
                continue
            restored=m in ('restore','restore_attic')
            extra=self.nrest if restored else 0
            for r in ratios:
                if m in EXTRA: key=('attic',r)
                elif restored: key='kvzip'
                else: key=m
                score=scores[key]
                mask,tm=once(lambda:selection(score,m,n,r,extra))
                ret.append((m,r,mask,score,n+extra,cost[key]+tm+(tr if restored else 0)))
        if any(not s.isfinite().all().item() for s in scores.values()):
            raise ArithmeticError("Nonfinite score")
        return kv,ret,pre,n,qa

    @torch.no_grad()
    def run(self,rows,methods,ratios,mask_path,intervene=False,identity=False,extra_path=None):
        torch.cuda.reset_peak_memory_stats()
        if extra_path is not None:
            assert len(rows)==1 and not intervene and methods==CORE+EXTRA
        row=rows[0]
        doc=row.get('doc_ids') or pack_context(row['context'],self.tok,self.prefix)
        assert all(r['context']==row['context'] for r in rows)
        kv,ranked,pre,n,qa=self.rank(doc,methods,ratios,row.get('group'))
        if mask_path.parent==ROOT/'results'/'masks' and not intervene:
            # Offline research only. Never include diagnostic files in the online cache.
            from rank_store import save_scores
            for name, ix in partitions([e[0] for e in ranked], mask_path, extra_path):
                save_scores(name, self.name, self.prefix, doc, [ranked[i] for i in ix])
        # Ground-truth spans are used here only by labelled diagnostic interventions.
        specs=[]
        for r in rows:
            question=pack_ids(r['question'],self.tok)+self.suffix+pack_ids(r.get('answer_prefix',''),self.tok)
            spans={k:(a+len(self.prefix),b+len(self.prefix)) for k,(a,b) in r.get('spans',{}).items()}
            for m,b,mask,score,pos,cost in ranked:
                controls=(intervene and b==.05 and m in ('kvzip','kvgrad','restore'))
                for arm in (['base','key','value','record','sham'] if controls else ['base']):
                    if arm=='base': alt,tm=mask,0.
                    else: alt,tm=once(lambda:force(mask,score,spans[arm]))
                    budget=round(b*n)*self.nlayers*self.nheads
                    take=F.pad(alt,(0,kv[0][0].shape[2]-n),value=pos>n)
                    specs.append((r,question,m,b,arm,take,pos,cost+tm,spans,budget))
        questions=tensor([s[1] for s in specs])
        masks=torch.stack([s[5] for s in specs])
        pos=tensor([s[6] for s in specs])
        sizes=masks.sum((1,2,3))
        assert sizes.tolist()==[s[-1] for s in specs]
        limit=row['max_new']
        pk,packing=once(lambda:Packed(kv,masks,questions.size(1)+limit,pos))
        assert pk.stored_bytes==sum(s[-1] for s in specs)*self.nbytes
        if identity:
            # Same implementation over 100% selected keys must agree with Full on each step.
            a=specs[0]
            ident=selection(torch.ones_like(ranked[0][2],dtype=torch.float),'snap',n,1.)
            test=Packed(kv,F.pad(ident[None],(0,kv[0][0].shape[2]-n)),len(a[1])+limit,tensor([n]))
            check=generate(self.model,self.tok,test,a[1],limit)[0][0]
            del test
        jobs=[]
        if (not intervene and mask_path.parent==ROOT/'results'/'masks'
                and row.get("split")=="dev" and os.getenv('DEV_PANEL','1')=='1'):
            import pilot
            for archive in (mask_path, extra_path):
                if archive is None: continue
                kind=pilot.suitable(self,row,archive)
                if kind:
                    chosen=next(entry for entry in ranked if entry[0]==pilot.HOSTS[kind] and entry[1]==.05)
                    jobs.append((kind,chosen[2],chosen[3],kv,archive))
        del ranked,kv
        texts,tfirst,tgen=generate(self.model,self.tok,pk,questions,limit)
        if identity:
            print('identity',check==texts[0],str(check)[:100],str(texts[0])[:100],flush=True)
            assert check==texts[0]
        peak=round(torch.cuda.max_memory_allocated()/2**20,2)
        tags=[f"{r['id']}:{m}:{b}:{arm}" for r,_,m,b,arm,*_ in specs]
        parts=partitions([e[2] for e in specs],mask_path,extra_path)
        locations=archive_masks(parts,encode_mask(masks),tags,n,pos.cpu().numpy(),qa)
        records=[]
        for i,(r,q,m,b,arm,mask,p,cost,spans,budget) in enumerate(specs):
            pred,ng,ended=texts[i]
            item={key:r[key] for key in ('task','split','id','answers','group','swap','density','query','opposite') if key in r}
            if spans:
                score,err=pairs.judge(r,pred)
                item['wrong_source']=err
                for k,j in [('key','key'),('value','val'),('record','record')]:
                    item[j+'_cov']=mask[:,:,slice(*spans[k])].float().mean().item()
                item['spans']=spans
            else: score=grade.score(r,pred)
            records.append(dict(**item,model=self.name,gpu=self.gpu,suite=r.get('suite','ruler'),
                       method=m,keep=b,arm=arm,score=score,pred=pred,n_ctx=n,n_gen=ng,stopped=ended,
                       kv_bytes=budget*self.nbytes,actual_keep=budget/(self.nlayers*self.nheads*n),
                       peak_mb=peak,prefill_ms=pre,compress_ms=cost,pack_batch_ms=packing,
                       ttft_ms=pre+cost+packing+tfirst,tpot_ms=tgen,first_batch_ms=tfirst,
                       batch=len(specs),timing='shared',mask_file=locations[i][0],
                       mask_index=locations[i][1],restore_n=p-n,grad_impl=os.getenv('FAST_GRAD','0'),
                       implementation='joint_v1' if extra_path else 'shared_qa_v1',graph_enabled=os.getenv('USE_GRAPHS','0'),
                       cache_capacity_bytes=pk.reserved_bytes,cache_meta_bytes=pk.meta_bytes))
        if jobs:
            # Baseline text, timing and masks are finalized before the extra batch.
            del pk, specs, masks
        for kind,base_mask,source_score,source_kv,archive in jobs:
            ref_pred=next(r['pred'] for r in records if r['method']==pilot.HOSTS[kind] and r['keep']==.05)
            try:
                pilot.run(self,row,source_kv,source_score,base_mask,kind,ref_pred)
            except Exception:
                import traceback
                trace=traceback.format_exc()
                print(trace,flush=True)
                error=pilot.PANEL/'error'/(archive.stem+'.txt')
                error.parent.mkdir(parents=True,exist_ok=True)
                error.write_text(trace)
        return records

