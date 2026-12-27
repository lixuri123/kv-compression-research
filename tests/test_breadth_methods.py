import torch
import numpy as np
import math
import pytest
import breadth_methods as b


def test_mask_tiers():
    torch.manual_seed(13)
    s=torch.rand(3,2,2180)
    s[0,0]=0.
    x={"rows":torch.randn(3,2,2188,2,128).bfloat16(),"plus":s}
    states,info,masks,high=b.prepare(x)
    assert len(states)==len(b.ARMS)==35
    assert not (high&~masks).any()
    assert all(r["bytes"]<=r["limit"] for r in info)
    for f in b.FACTORS:
        t=lambda k:b.ARMS.index(f"{f}.{k}")
        assert len(set(info[t(k)]["bytes"] for k in (*b.SPLIT,"more_key","more_value")))==1
        assert all(np.array_equal(masks[t(k)-1],masks[t("angular")-1]) for k in b.SAME)
        assert info[t("angular")]["proxy"]>=max(info[t(k)]["proxy"] for k in b.SPLIT)-1e-6
        counts=lambda k:np.unpackbits(high[t(k)-1],axis=-1).sum(-1)
        assert np.array_equal(counts("angular"),counts("angular_shuffle"))
        assert not (high[t("rank")-1]&high[t("reverse")-1]).any()
        assert info[t("ternary")]["slots"]>info[t("norm")]["slots"]
    diagnostics=b.measure(torch.randn(6,10,128),x,states,masks)
    assert len(diagnostics)==len(b.SAME)*len(b.FACTORS)
    assert all(z.shape==(6,) and np.isfinite(z).all() for z in diagnostics.values())


@pytest.mark.parametrize("power",[1,2])
def test_exact_budget_solver(power):
    torch.manual_seed(1242)
    values=torch.rand(95)
    x=values.double().sort(descending=True).values**power
    for limit in (36,67,68,108,208,521,733,1120,2439,3524):
        rows,high=b.optimum(values,limit,power)
        assert rows*36+high*32<=limit and 0<=high<=rows
        w=2/math.pi
        # The optimum is computed for known four-level Gaussian variance.
        def gain(m,h):return float(x[:m].sum())*w+float(x[:h].sum())*(.88251815-w)
        best=max(gain(m,h) for m in range(96) for h in range(m+1) if m*36+h*32<=limit)
        assert abs(best-gain(rows,high))<1e-6

