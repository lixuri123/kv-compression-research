"""Fixed pressure levels. Analyze gains from coverage separately from the source of ranking."""
from dataclasses import dataclass
import torch

import codec
from candidates import normalized,select
from query_scores import keyonly


@dataclass(frozen=True)
class Arm:
    factor:int
    key:str
    schema:str
    tail:int=8

    @property
    def label(self):
        return f"{self.factor}x.{self.key}.{self.schema}"+("" if self.tail else ".bare")


# Hypothesis under test: can the read that constructs the restore cache select original slots too?
# Additional negative controls distinguish reconstruction, diagnostic token type and key distance.
ARMS=(
    Arm(20,"replay","bf16",0),Arm(20,"replay","bf16"),
    Arm(20,"replay","rot44",0),Arm(20,"replay","rot44"),
    Arm(20,"replay","plain44"),Arm(20,"replay","rot33"),
    Arm(20,"learned","rot44"),Arm(20,"plain","rot44"),Arm(20,"unique","rot44"),
    Arm(20,"read_unique","rot44"),Arm(20,"plain_unique","rot44"),
    Arm(20,"boost","rot44"),Arm(20,"discount","rot44"),
    Arm(20,"boost","bf16"),Arm(20,"discount","bf16"),
    Arm(32,"replay","bf16"),Arm(32,"replay","rot44",0),
    Arm(32,"replay","rot44"),Arm(32,"replay","rot33"),Arm(32,"read_unique","rot44"),
)
PRIMARY=("20x.replay.rot44","20x.replay.bf16")
COST_CONTROL=("20x.read_unique.rot44","20x.replay.rot44")
COEFFICIENTS={"plain44":codec.Spec(4,4,False,False,False),
              "rot44":codec.Spec(4,4,True,True,False),
              "rot33":codec.Spec(3,3,True,True,False)}


def capacity(arm,l,h,n):
    scalar=arm.factor
    if arm.tail not in (0,8) or arm.factor not in (20,32):raise ValueError("fixed ratio")
    # Serialize BF16 controls too. None may use the document length from an external source.
    limit=min(n*l*h*512//scalar,round(n/scalar)*l*h*512)
    if arm.schema=="bf16":
        slots=(limit-64-l*h*4)//512-l*h*arm.tail
    else:
        spec=COEFFICIENTS[arm.schema]
        slots=spec.slots(n,l,h,arm.tail,limit)+l*h*codec.SINKS
    if slots<l*h*(codec.SINKS+1) or slots>n*l*h:raise ValueError("budget impossible")
    return slots,limit


def rank_map(ranks,tail,n):
    """All computations here precede the real question. No task or label inputs."""
    result={"replay":ranks["kvzip"],"plain":ranks["plain"],"learned":ranks["learned"]}
    delta=keyonly(ranks["rows"],extra=tail)
    if delta.shape!=result["replay"].shape or delta.size(-1)!=n:raise ValueError("context shape")
    # Normalize distinctiveness within each head. Avoid division by near-zero distances.
    change=delta/delta[...,4:].mean(-1,keepdim=True).clamp_min(1e-6)
    weight=change.clamp(.25,4.)
    result["unique"]=change
    result["read_unique"]=result["learned"]*weight
    result["plain_unique"]=result["plain"]*weight
    return result


def choices(ranks,arms=ARMS):
    dense=ranks["rows"]
    l,h,n=dense.shape[:3]
    n-=8
    scores=rank_map(ranks,8,n)
    if not all(torch.isfinite(v).all() and (v>=0).all() for v in scores.values()):
        raise ValueError("bad input scores")
    cache={}
    for arm in arms:
        slots,limit=capacity(arm,l,h,n)
        tag=(arm.key,slots)
        if tag not in cache:
            if arm.key in ("boost","discount"):
                support=normalized(scores["learned"],slots).clamp(0,2)
                modifier=(.75+.25*support)
                score=scores["replay"]*modifier if arm.key=="boost" else scores["replay"]/modifier
            else:
                score=scores[arm.key]
            cache[tag]=select(score,slots)
        yield arm,cache[tag],limit


BF_MAGIC=0x3246424B


def bf_bytes(dense,mask,extra):
    l,h,n=mask.shape
    if dense.shape!=(l,h,n+extra,2,128) or dense.dtype!=torch.bfloat16:raise ValueError("bf16 source")
    use=torch.nn.functional.pad(mask,(0,extra),value=True)
    counts=use.sum(-1,dtype=torch.int32)
    rows=dense[use].contiguous()
    header=torch.tensor([BF_MAGIC,1,l,h,n,extra,len(rows),128]+[0]*8,dtype=torch.int32)
    return b"".join(a.contiguous().view(torch.uint8).cpu().numpy().tobytes() for a in [header,counts,rows])


def bf_read(data):
    buf=torch.frombuffer(bytearray(data),dtype=torch.uint8)
    magic,ver,l,h,n,tail,total,d,*rest=buf[:64].view(torch.int32).tolist()
    offset=64+4*l*h
    if magic!=BF_MAGIC or ver!=1 or min(l,h,n,total)<1 or tail not in (0,8) or d!=128 or any(rest):
        raise ValueError("invalid BF16 header")
    if len(buf)!=offset+total*512:raise ValueError("incorrect BF16 length")
    counts=buf[64:offset].view(torch.int32).view(l,h)
    if int(counts.sum())!=total or int(counts.min())<tail+4 or int(counts.max())>n+tail:
        raise ValueError("incorrect BF16 count")
    return buf[offset:].view(torch.bfloat16).view(total,2,128),counts,n+tail

