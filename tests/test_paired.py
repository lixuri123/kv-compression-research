from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paired import paired


def test_exact_bound_and_wins():
    gold={f"T{t}-{i}":1 for t in range(13) for i in range(5)}
    mine={k:.75 for k in gold}
    out=paired(gold,mine,{"weak":{k:0 for k in gold},"high":{k:.5 for k in gold}},replicates=150)
    assert out["scores"]["candidate"]==75 and out["best"]=="high"
    assert out["against_best"]["gain_pp"]==25
    assert out["against_best"]["strata_ci"]==[25,25]
    assert out["against_best"]["block_ci"]==[25,25]
    assert out["errors_when_full_correct"]==65 and out["pairwise"]["high"]["positive"]==65


def test_blocks_and_missing():
    gold={f"T{t}-{i}":1 for t in range(13) for i in range(6)}
    mine={k:float(int(k[-1])%2) for k in gold}
    ctrl={k:1-v for k,v in mine.items()}
    out=paired(gold,mine,{"control":ctrl},replicates=2000)
    assert out["against_best"]["block_ci"][1]>out["against_best"]["strata_ci"][1]
    assert out["pairwise"]["control"]["negative"]==39
    missing=mine.copy()
    missing.pop(next(iter(mine)))
    with pytest.raises(ValueError,match="unmatched"):
        paired(gold,missing,{"control":ctrl})
    with pytest.raises(ValueError,match="unbalanced"):
        paired(missing,missing,{"control":missing})

