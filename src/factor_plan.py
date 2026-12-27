"""Pre-specified BF16 recovery panel. Primary outcomes are all within-document."""
from devpanel import ROOT

OUT=ROOT/"results/factor"
SELECTORS=("kvzip","kvgrad","attic")
ARMS=("plain","thin","shift","ordinary","embed","restore")
JOINT=("kvzip_grad","attic_grad")
CASES=[(s,a) for s in SELECTORS for a in ARMS]+[(s,"restore") for s in JOINT]
TAILS=("ordinary","embed","restore")
MATCHES={("kvzip","plain"):("kvzip","kvzip"),
         ("kvzip","restore"):("kvzip","restore"),
         ("kvgrad","plain"):("kvzip","kvgrad"),
         ("attic","plain"):("attic","attic"),
         ("attic","restore"):("attic","restore_attic")}


def cost_offset(arm,extra):
    """Excess total storage vs reference in slots per head, and position shift."""
    if arm not in ARMS:
        raise KeyError(arm)
    return (-extra if arm in ("thin","shift") else 0, 0 if arm in ("plain","thin") else extra)

