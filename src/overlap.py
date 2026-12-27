"""Question-blind binary choice between Attic and KVzip+ selections with the same budget.

Calibrated on two early Qwen development blocks only. Real questions, answers,
document ids, task names and generated predictions are not inputs to this gate.
"""
from dataclasses import dataclass

NUM=7
DEN=25


@dataclass(frozen=True)
class Decision:
    shared: int
    total: int

    def __post_init__(self):
        if not 0<=self.shared<=self.total or self.total==0: raise ValueError("invalid intersection or union")

    @property
    def iou(self):return self.shared/self.total

    @property
    def use_attic(self):return self.shared*DEN<self.total*NUM

    def host(self):
        return "attic" if self.use_attic else "kvzip"


def decide(kvzip,attic,prefix):
    """Supports bool torch and numpy arrays without materializing positions on CPU."""
    if kvzip.shape!=attic.shape or kvzip.ndim!=3 or not 0<=prefix<kvzip.shape[-1]:
        raise ValueError("expected [layer, KV head, source position] and a valid prefix")
    if str(kvzip.dtype) not in ("bool","torch.bool") or kvzip.dtype!=attic.dtype:
        raise ValueError("expected boolean masks")
    a,b=kvzip[...,prefix:],attic[...,prefix:]
    return Decision(int((a&b).sum()),int((a|b).sum()))
