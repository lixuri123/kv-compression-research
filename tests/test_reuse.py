import pytest
import reuse


def timing(method,compress=0,initial=2,decode=2):
    return dict(id="a",gpu_uuid="b",n_ctx=440,model="x",timing="single",task="n",batch=1,
                method=method,keep=1. if method=="full" else .05,prefill_ms=11,compress_ms=compress,
                pack_batch_ms=1,first_batch_ms=initial,tpot_ms=decode,ttft_ms=12+compress+initial,
                thermal="no",telemetry_n=1)


def test_break_even_and_no_sustainable_speedup():
    full=timing("full")
    a=timing("kvzip",25,3,1)
    assert reuse.entry(full,a,1)["break_even"] is None
    x=reuse.entry(full,a,5)
    assert x["break_even"]==9 and x["deltas_ms"]["8"]==1
    assert reuse.entry(full,a,32)["break_even"]==1
    assert reuse.entry(full,{**a,"tpot_ms":None},32) is None


def test_unpaired_and_thermal_filters(tmp_path):
    full=timing("full")
    a=timing("kvzip",25,3,1)
    assert reuse.paired([a])==[]
    for k,v in (("gpu_uuid","x"),("batch",4),("n_ctx",999),("ttft_ms",-1.)):
        with pytest.raises(ValueError):
            reuse.entry(full,{**a,k:v},1)
    assert not reuse.entry(full,{**a,"thermal":"yes"},32)["thermal_clear"]
    assert not reuse.entry(full,{**a,"telemetry_n":0},1)["thermal_clear"]
    reuse.report(tmp_path,[full,a])
    assert "1 / 1" in (tmp_path/"reuse.md").read_text()
