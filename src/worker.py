"""Restartable workers. One complete document per atomic commit; no stale resume flags."""
import argparse
from contextlib import ExitStack
import joint
import study_plan
import itertools
from collections import defaultdict
import fcntl, os, json, time, subprocess, traceback, gc
from pair_store import pairset
from pathlib import Path
from experiment import *
from gpu_watch import yield_if_shared, exclusive_load
import torch


def ruler(split):
    groups=defaultdict(list)
    for line in (ROOT/'data/ruler.jsonl').open():
        row=json.loads(line)
        if row['split']==split: groups[row['task']].append([row])
    return [r for batch in zip(*groups.values(),strict=True) for r in batch]


def temp():
    idx=os.environ['CUDA_VISIBLE_DEVICES']
    return int(subprocess.check_output(['nvidia-smi','-i',idx,'--query-gpu=temperature.gpu',
                   '--format=csv,noheader,nounits'],text=True,timeout=30).strip())


def checkpoint():
    if (ROOT/'PAUSE').exists(): raise SystemExit(0)
    yield_if_shared()
    heat=temp()
    if heat>=82:
        print(time.ctime(),'cool-down',heat,flush=True)
        # Avoid a new 16 GB model transfer when the card is already cooling.
        # Give up promptly if temperatures plateau or a second process appears.
        started=time.monotonic()
        while time.monotonic()-started<20:
            time.sleep(3)
            if (ROOT/'PAUSE').exists(): raise SystemExit(0)
            yield_if_shared()
            heat=temp()
            elapsed=time.monotonic()-started
            if heat<=80 or (heat==81 and elapsed>=10): break
            if heat>=83 and elapsed>=8: break
        if heat>=82:
            print(time.ctime(),'release for cooling',heat,flush=True)
            raise SystemExit(75)
        print(time.ctime(),'cooled',heat,round(time.monotonic()-started,1),flush=True)
    return heat


def acquire(locks,out,tag):
    fh=locks.enter_context((out/'locks'/tag).open('a'))
    try: fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: return False
    return True


def backfill(engine,out,limit=2):
    import pilot
    from devpanel import original
    done=0
    for row in study_plan.docs("screen").values():
        for kind in ("kvzip","attic"):
            source=original(kind,row)
            target=pilot.dest(engine.name,kind,row)
            if target.exists() or not source.exists(): continue
            with ExitStack() as locks:
                if not acquire(locks,out,source.stem) or target.exists(): continue
                checkpoint()
                pilot.backfill(engine,row,kind)
                issue=pilot.PANEL/'error'/(source.stem+'.txt')
                if target.exists() and issue.exists(): issue.replace(issue.with_suffix('.resolved'))
                done+=1
                if limit and done>=limit: return


def companion(engine,args,out,rows,stage,locks):
    alt=stage.replace('core-','attic-')
    if not (stage.startswith('core-') and alt in args.stages and os.getenv('JOINT','1')=='1'):
        return
    tag=f"{engine.name}_{alt}_{rows[0]['id']}"
    path=out/'raw'/(tag+'.jsonl')
    if path.exists() or not acquire(locks,out,tag) or path.exists(): return
    if joint.check_once(engine,out):
        return tag


def tasks(engine,stage,reverse):
    if stage=='pair':
        documents=pairset(engine.tok)
        methods=CORE
        ratios=[.05]
    else:
        documents=ruler('test' if 'test' in stage else 'dev')
        methods=CORE if stage.startswith('core') else EXTRA
        ratios=BUDGETS if stage.endswith('dev') else [.05]
    if reverse: documents=documents[::-1]
    for group in documents:
        yield group,methods,ratios


def queue(engine,args):
    # Early coverage across experiments. All source methods see the same prompt.
    def one(st):
        for task in tasks(engine,st,args.reverse):
            yield st,task
    if args.mix:
        batches=[one(st) for st in args.stages]
        for slots in itertools.zip_longest(*batches):
            for slot in slots:
                if slot is not None: yield slot
    else:
        for stage in args.stages:
            yield from one(stage)


def entry():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=[QWEN,LLAMA])
    p.add_argument('stages',nargs='*')
    p.add_argument('--study-only')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--mix',action='store_true')
    p.add_argument('--panel-only',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--out',default='results')
    args=p.parse_args()
    if not set(args.stages)<={'pair','core-dev','core-test','attic-dev','attic-test'}:
        p.error("unknown main stage")
    if bool(args.study_only)==bool(args.stages):p.error("supply stages or one sealed study")
    if args.study_only:
        manifest=study_plan.load(args.study_only)
        if args.model not in manifest["models"]:p.error("not registered for this model")
        if next(study_plan.pending(manifest,args.model),None) is None:return
    if args.panel_only:
        if args.model!=QWEN or not set(args.stages)<={'core-dev','attic-dev'}:
            p.error('Initial panel requires Qwen development stages')
        from devpanel import sample
        subset=set(sample())
    out=ROOT/args.out
    for f in ['raw','locks','masks','error']:
        (out/f).mkdir(exist_ok=True,parents=True)
    yield_if_shared()
    free=torch.cuda.mem_get_info()[0]/2**30
    print(time.ctime(),'start',os.environ.get('CUDA_VISIBLE_DEVICES'),args,free)
    if free<43: raise SystemExit(75)
    with exclusive_load():
        engine=Engine(args.model)
    if args.study_only:
        import study_run
        study_run.backfill(engine,out,limit=args.limit,only=args.study_only)
        return
    def trials(limit):
        if out==ROOT/"results" and study_plan.OUT.exists():
            import study_run
            study_run.backfill(engine,out,limit=limit)
    initial_panel=(out==ROOT/'results' and args.model==QWEN and 'core-dev' in args.stages
                   and os.getenv('DEV_PANEL','1')=='1')
    compact=initial_panel and os.getenv('COMPACT_PANEL','1')=='1'
    factor=initial_panel and os.getenv('FACTOR_PANEL','1')=='1'
    if compact:
        import compact_run
    if factor:
        import factor_run
    if initial_panel:
        import local_probe
        local_probe.run_once(engine,out)
        import local_parts
        local_parts.run_once(engine,out)
        local_parts.run_once(engine,out,fine=True)
        # Rotate the first assignment: even short uptime windows advance every panel.
        with (out/'locks'/'startup').open('a+') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX)
            fd.seek(0)
            startup=len(fd.readlines())
            fd.write(f"{time.time()}\n")
        if startup%4==1: backfill(engine,out,limit=2)
        if compact and startup%4==0: compact_run.backfill(engine,out)
        if factor and startup%4==2: factor_run.backfill(engine,out)
    ok=fails=0
    start=time.monotonic()
    check_path=out/'checks'/f"identity_{args.model}_{os.environ['CUDA_VISIBLE_DEVICES']}.json"
    for stage,(rows,methods,ratios) in queue(engine,args):
        if (ROOT/'PAUSE').exists(): return
        if args.panel_only and rows[0]['id'] not in subset: continue
        tag=f"{args.model}_{stage}_{rows[0]['id']}"
        final=out/'raw'/(tag+'.jsonl')
        if final.exists(): continue
        with ExitStack() as locks:
            if not acquire(locks,out,tag) or final.exists(): continue
            heat=checkpoint()
            now=time.monotonic()
            audit=methods==CORE and not check_path.exists()
            try:
                second=companion(engine,args,out,rows,stage,locks)
                if time.monotonic()-now>3:
                    heat=checkpoint()
                    now=time.monotonic()
                lines=engine.run(rows,methods+EXTRA if second else methods,ratios,out/'masks'/(tag+'.npz'),
                                 stage=='pair',audit,extra_path=out/'masks'/(second+'.npz') if second else None)
                if audit:
                    check_path.parent.mkdir(exist_ok=True)
                    check_path.write_text(json.dumps({"id":rows[0]["id"],"time":time.ctime(),
                           "check":"packed100_vs_full","pass":True})+"\n")
                if second:
                    joint.commit(out,second,[r for r in lines if r['method'] in EXTRA])
                joint.commit(out,tag,[r for r in lines if r['method'] in methods])
                ok+=1+int(bool(second))
                sample=[(a['method'],a['score']) for a in lines if a['keep'] in (1.,.05) and a['arm']=='base'
                        and a['id']==rows[0]['id']] if rows[0]['split']=='dev' else 'withheld'
                print(time.ctime(),tag,ok,'wall',round(time.monotonic()-now,2),'elapsed',round(time.monotonic()-start),
                      'peak',lines[0]['peak_mb'],'T',heat,sample,flush=True)
                fails=0
            except Exception as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):yield_if_shared()
                fails+=1
                traceback.print_exc()
                (out/'error'/(tag+'.txt')).write_text(traceback.format_exc())
                if 'CUDA error' in str(exc) or fails>=2 or audit: raise
                gc.collect()
                torch.cuda.empty_cache()
                continue
        if args.limit and ok>=args.limit: return
        if initial_panel and ok%10 in (0,1): backfill(engine,out,limit=2)
        if compact and (stage=='attic-dev' or second): compact_run.backfill(engine,out,limit=2)
        if factor and (stage=='attic-dev' or second): factor_run.backfill(engine,out,limit=2)
        if stage.startswith('attic-') or second: trials(2)
    if initial_panel: backfill(engine,out,limit=0)
    if compact: compact_run.backfill(engine,out,limit=0)
    if factor: factor_run.backfill(engine,out,limit=0)
    trials(0)
    print(time.ctime(),'worker finished',ok,flush=True)


if __name__=='__main__':entry()

