"""A fixed diagnostic rather than a quality leaderboard. First five CWE dev cases only."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
from functools import lru_cache
from devpanel import MODEL, ROOT, sample
from study_plan import SECOND

OUT=ROOT/"results"/"repetition"
MODELS=(MODEL,SECOND)
BUDGETS=(1.,.0625,.05)


@dataclass(frozen=True)
class Arm:
    keep:float
    action:str
    question:float=1.
    answer:float=1.
    penalty:float=1.
    forced:bool=False


ARMS=[a for r in BUDGETS for a in (
    Arm(r,"base"),Arm(r,"down",answer=.5),Arm(r,"up",answer=2.),Arm(r,"penalty",penalty=1.1))]
ARMS+=[Arm(.0625,"down4",answer=.25),Arm(.0625,"up4",answer=4.),
       Arm(.0625,"question",question=.5),Arm(.0625,"tail",question=.5,answer=.5)]
ARMS+=[Arm(r,"teacher_trace",forced=True) for r in BUDGETS[1:]]
FREE=[i for i,a in enumerate(ARMS) if not a.forced]
TRACE=[0]+[i for i,a in enumerate(ARMS) if a.forced]


def identity():
    h=hashlib.sha256()
    for f in ("mass_plan","mass_ops","mass_run","mass_report","packed","scoring","restore","experiment"):
        h.update(Path(__file__).with_name(f+".py").read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def subjects():
    rows=[r for r in sample().values() if r["task"]=="cwe"]
    if len(rows)!=5 or not all(r["split"]=="dev" for r in rows):raise ValueError("wrong subjects")
    return rows


def label(model,row):return model+"_"+row["id"]


def dest(model,row):return OUT/"raw"/(label(model,row)+".jsonl")


def waiting(model):
    if (OUT/"PAUSE").exists():return []
    return [r for r in subjects() if not dest(model,r).exists()]
