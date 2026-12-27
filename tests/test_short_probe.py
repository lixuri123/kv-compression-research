import torch
import pytest
import short_probe
from cpu_replay_eval import construct,ALL


def data():
    torch.set_num_threads(2)
    torch.manual_seed(559)
    s=2,2,619
    return dict(rows=torch.randn(2,2,627,2,128,dtype=torch.bfloat16),
                **{k:torch.rand(s) for k in ("kvzip","plain","learned")})


def test_byte_comparison_and_probes():
    x=data()
    states,audit,masks=construct(x)
    assert [r["arm"] for r in audit]==ALL and len(ALL)==21
    assert len(states)==21 and len(masks)==20
    for state,r in zip(states,audit,strict=True):
        assert state.rows.shape[0]==r["slots"] and state.start==619+r["tail"]
        assert r["payload"]<=r["cap"]<=states[0].rows.nbytes//r["factor"]
        assert state.counts.min()>=4+r["tail"]
    other=data()
    other["kvzip"].neg_().add_(1.)
    second={a.label:m for a,m,c in short_probe.choices(other)}
    for a,m,c in short_probe.choices(x):
        if a.key in ("plain","plain_unique","learned","unique","read_unique"):
            assert torch.equal(m,second[a.label])


def test_bf16_nonuniform_lengths():
    x=data()
    arm=short_probe.Arm(20,"learned","bf16")
    _,mask,_=next(short_probe.choices(x,[arm]))
    raw=short_probe.bf_bytes(x["rows"],mask,8)
    rows,counts,at=short_probe.bf_read(raw)
    assert torch.equal(mask.sum(-1)+8,counts)
    assert len(rows)==int(counts.sum()) and at==627
    with pytest.raises(ValueError): short_probe.bf_read(raw+b"abcd")
    with pytest.raises(ValueError): short_probe.bf_read(raw[:-5])
    with pytest.raises(ValueError): short_probe.bf_read(b"0000"+raw[4:])
