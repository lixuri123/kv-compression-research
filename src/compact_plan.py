"""Fixed first-stage low-bit ablations; append-only registry, independent of targets."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from codec import Spec
from devpanel import ROOT

OUT=ROOT / "results/compact"
QUANTIZERS={
    "plain44":Spec(4,4,False,False,False),
    "center44":Spec(4,4,True,False,False),
    "rot44":Spec(4,4,True,True,False),
    "rot43":Spec(4,3,True,True,False),
    "rot33":Spec(3,3,True,True,False),
    "rot33both":Spec(3,3,True,True,True),
}
# The first 12 isolate the codec; the rest keep the same codec and change only selection.
PANEL=[(s,q) for s in ("kvzip","attic") for q in QUANTIZERS]
PANEL += [(s,"rot44") for s in ("joint", "joint_bridge", "joint_spread", "joint_consensus")]
VERSION=1


def method_name(rule,quantizer):
    return f"{rule}_{quantizer}"


def config():
    return dict(schema=VERSION, split="dev", n_per_task=5, ratio=.05,
                plans=PANEL, quantizers={k:asdict(v) for k,v in QUANTIZERS.items()})


def identifier():
    h=hashlib.sha256(json.dumps(config(), sort_keys=True).encode())
    for name in ("codec.py","compact_rules.py","candidates.py"):
        h.update((Path(__file__).parent/name).read_bytes())
    return h.hexdigest()[:16]

