"""Persistent, bounded experiment queue. Restrict to named cards and skip occupied devices."""
import argparse,collections,fcntl,json,os,subprocess,sys,time
import itertools
import study_plan
import mass_plan
from pathlib import Path
from gpu_watch import available,foreign
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
Q="Qwen3-8B"
L="Meta-Llama-3.1-8B-Instruct"
OUT=ROOT/'results'
PLAN=[(Q,'core-dev',650,25),(Q,'pair',352,19),(Q,'attic-dev',650,8),
      (L,'pair',352,19),(Q,'core-test',650,7),(Q,'attic-test',650,2),
      (L,'core-test',650,7),(L,'attic-test',650,2)]
TOTAL=sum((672 if stage=='pair' else n)*count for _,stage,n,count in PLAN)
PROFILE=OUT/'profile'/Q/'records'


def progress():
    files=collections.Counter()
    for f in (OUT/'raw').glob('*.jsonl'):
        files[f.stem.split('_',2)[0],f.stem.split('_',2)[1]]+=1
    return {(m,s):files[m,s] for m,s,n,c in PLAN}


def log(*msg):
    print(datetime.now().isoformat(timespec='seconds'),*msg,flush=True)


def status():
    counts=progress()
    lines=[]
    errs=len(list((OUT/'error').glob('*.txt')))
    p=len(list(PROFILE.glob('*.json')))
    for model,stage,n,k in PLAN:
        lines.append(dict(model=model,stage=stage,done=counts[model,stage],expected=n))
    # Pair files contain two independent questions except at density 1.
    singles=sum(1 for _ in (OUT/'raw').glob('*_pair_assoc-*-001-*.jsonl'))
    done=sum(counts[m,s]*k*(2 if s=='pair' else 1) for m,s,n,k in PLAN)-19*singles
    return dict(time=datetime.now().isoformat(timespec='seconds'),stages=lines,
                committed_records=done,
                expected_records=TOTAL,profiles=p,expected_profiles=117,error_logs=errs)


def refresh(final=False):
    with (OUT/'report.lock').open('w') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX)
        for filename in ['report.py','needle_audit.py','pilot_report.py','compact_report.py','factor_report.py',
                         'boundary_report.py','mass_report.py','interim.py','shortlist.py','study_report.py','replay_disagreement.py',
                         'gate_transfer.py']:
            if not (ROOT/'src'/filename).exists(): continue
            if filename=='study_report.py' and not study_plan.OUT.exists(): continue
            cmd=[sys.executable,'src/'+filename]
            rc=subprocess.call(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
            log('report',filename,rc)
            if rc and final: raise RuntimeError(f'cannot finalize {filename}')


def available_studies():
    trials=[]
    for p in study_plan.sealed():
        for model in p['models']:
            left=len(list(itertools.islice(study_plan.pending(p,model),16)))
            if left: trials.append((p['label'],model,left))
    return trials


def choose(counts, busy, device, uuid, profile_card, n_profiles, allow_profile=True, studies=(), mass=()):
    pending=[(m,s) for m,s,n,_ in PLAN if counts[m,s]<n]
    for model in mass:
        tag='mass_'+model
        if tag not in busy:
            return tag,[sys.executable,'src/mass_run.py',model]
    pilot=counts[Q,'pair']>=11 and counts[Q,'attic-dev']>=13 and counts[Q,'core-dev']>=13
    if (n_profiles<117 and 'profile' not in busy and ((pilot and allow_profile) or not pending)
            and (not profile_card or profile_card==uuid)):
        return 'profile',[sys.executable,'src/profile_one.py','--model',Q,'--limit','9' if pending else '0']
    for tag,model,n in studies:
        label='trial_'+tag+'_'+model
        if label in busy: continue
        if n>=6 or not any(m==model for m,s in pending):
            return label,[sys.executable,'src/worker.py',model,'--study-only',tag,'--limit','24']
    if not pending:
        return None
    # Prioritize complete, matched 13-task blocks before spending the second GPU
    # on the independent confirmation set. Nonblocking per-document locks let
    # two processes work from the same end without duplicating any generation.
    left=sum(max(0,65-counts[Q,s]) for s in ('core-dev','attic-dev'))
    if pilot and left>(Q in busy):
        return Q,[sys.executable,'src/worker.py',Q,'core-dev','attic-dev',
                  '--mix','--panel-only']
    # Let the other card start a different model. With only one card, get early evidence on both.
    prefer=L if (Q in busy or (pilot and counts[L,'pair']<11)) else Q
    models=list(dict.fromkeys(m for m,_ in pending))
    m=min(models,key=lambda x:(x in busy,x!=prefer))
    stages=[s for mm,s in pending if mm==m]
    if m==Q and any(k in stages for k in ('core-dev','attic-dev','pair')):
        stages=[s for s in stages if s in ('core-dev','attic-dev','pair')]
    cmd=[sys.executable,'src/worker.py',m,*stages,'--mix']
    if m in busy:
        cmd+=['--reverse']
    if m==Q and not pilot:
        cmd+=['--limit','39']
    elif m==L and counts[L,'pair']<11:
        cmd+=['--limit','36']
    return m,cmd


def supervise(devices):
    with (OUT/'supervisor.lock').open('w') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        running={}
        last=-1
        errors=collections.Counter()
        retry={}
        profile_after=0.
        profile_retry={}
        profile_start=0
        graphs=True
        report_job=None
        while True:
            for g,(child,kind) in list(running.items()):
                rc=child.poll()
                if rc is None:continue
                del running[g]
                log('END',g,kind,rc)
                retry[g]=time.monotonic()+(6 if rc==75 else 45 if rc else 5)
                if kind=='profile':
                    gained=len(list(PROFILE.glob('*.json')))-profile_start
                    # A warm-up can heat up a marginal device before the
                    # first timed run. Try another idle card before pinning.
                    profile_after=time.monotonic()+(180. if gained else 25.)
                    if not gained: profile_retry[g]=time.monotonic()+900.
                    log('timing progress',g,gained)
                if rc not in (0,75):
                    errors[kind]+=1
                    if kind!='profile':graphs=False
                elif not rc:errors[kind]=0
            snap=status()
            snap['studies']=study_plan.counter()
            counts={(s['model'],s['stage']):s['done'] for s in snap['stages']}
            count=sum(counts.values())
            pause=(ROOT/'PAUSE').exists()
            ready=all(v['done']==v['expected'] for v in snap['stages']) and snap['profiles']==117
            ready=ready and all(k['records']==k['expected'] and not k['errors'] for k in snap['studies'].values())
            done_mass=sum(mass_plan.dest(m,r).exists() for m in (L,Q) for r in mass_plan.subjects())
            ready=ready and done_mass==10
            count+=done_mass*2
            count+=sum(k['records'] for k in snap['studies'].values())//8
            failed=[k for k,v in errors.items() if v>=4]
            free={}
            if not (ready or pause or failed) and len(running)<2:
                try:
                    free=available(devices)
                    file=next(PROFILE.glob('*.json'),None)
                    pin=json.loads(file.read_text())['gpu_uuid'] if file else None
                    for g in devices:
                        if len(running)>=2:break
                        if g not in free or g in running or time.monotonic()<retry.get(g,0):continue
                        delay=max(profile_after,profile_retry.get(g,0))
                        task=choose(counts,[v[1] for v in running.values()],g,free[g],pin,snap['profiles'],
                                    allow_profile=time.monotonic()>=delay,studies=available_studies(),
                                    mass=[m for m in (L,Q) if mass_plan.waiting(m)])
                        if task is None or foreign(g):continue
                        kind,cmd=task
                        if kind=='profile': profile_start=snap['profiles']
                        capture=graphs and kind!='profile' and not kind.startswith('mass_')
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),USE_GRAPHS=str(int(capture)),FAST_GRAD='0')
                        log('START',g,' '.join(cmd),'graphs',env['USE_GRAPHS'])
                        with (ROOT/'logs'/f'gpu{g}.log').open('a') as w:
                            running[g]=(subprocess.Popen(cmd,env=env,stdout=w,stderr=subprocess.STDOUT),kind)
                except (subprocess.SubprocessError,ValueError,OSError) as e:
                    log('GPU check or launch failed',repr(e))
            state='paused' if pause else 'error' if failed else 'running' if running else 'verifying' if ready else 'waiting_for_idle_gpu'
            snap.update(state=state,running={g:dict(pid=p.pid,task=k) for g,(p,k) in running.items()},
                        allowed=devices,failed=failed)
            snap['extra']={}
            for study,arms,n in [('round2',9,130),('compact',16,65),('factor',20,65),('boundary',21,65),
                                 ('repetition',16,10)]:
                sub=OUT/study
                snap['extra'][study]=dict(records=len(list((sub/'raw').glob('*.jsonl')))*arms,
                                          expected=n*arms,errors=len(list((sub/'error').glob('*.txt'))))
            tmp=OUT/'status.tmp'
            tmp.write_text(json.dumps(snap,indent=2)+'\n')
            tmp.replace(OUT/'status.json')
            if not running and (ready or pause or failed):
                break
            if (last<0 or count-last>=(15 if count<100 else 75)) and (not report_job or report_job.poll() is not None):
                log('progress',count,'records',snap['committed_records'],state)
                report_job=subprocess.Popen([sys.executable,'src/queue_run.py','--report'])
                last=count
            time.sleep(7 if running else 10)
        if report_job:report_job.wait()
        refresh(True)
        log('EXIT',state,status())
        if ready and not failed:
            audit=json.loads((OUT/'audit.json').read_text())
            if (all(k['audited'] for k in study_plan.counter().values())
                    and json.loads((mass_plan.OUT/'status.json').read_text())['complete']
                    and audit['records']==TOTAL==audit.get('verified_records') and not audit['issues']
                    and audit['verified_swaps']==2*672*12 and audit['verified_two_query_docs']==640):
                (OUT/'COMPLETE').write_text(datetime.now().isoformat()+'\n')
                snap.update(state='complete')
                (OUT/'status.json').write_text(json.dumps(snap,indent=2)+'\n')
                log('COMPLETE')
                return
        log('INCOMPLETE')
        raise SystemExit(1)


if __name__=='__main__':
    os.chdir(ROOT)
    cli=argparse.ArgumentParser()
    cli.add_argument('--status',action='store_true')
    cli.add_argument('--report',action='store_true')
    cli.add_argument('--devices',type=int,nargs='+',default=[4,3])
    args=cli.parse_args()
    if args.status:
        old=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
        print(json.dumps({**old,**status(),'last_scheduler_update':old.get('time')},indent=2))
    elif args.report:refresh(True)
    else:supervise(args.devices)
