import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from anchor_codec import Layout, Image, encode
from cpu_prefix import cases
import lanes
from usage_serve import DenseSteps, questions, verify, normalized
from usage_report import crossover, disk_costs


def test_cost():
    assert crossover(100, 2.0) == 50
    assert crossover(100.01, 2.0) == 51
    assert crossover(55, -0.5) is None
    assert crossover(55, 0.0) is None
    with pytest.raises(ValueError):
        crossover(1., float('nan'))


def test_reload_medians_and_digest(tmp_path, monkeypatch):
    import json
    import usage_report
    monkeypatch.setattr(usage_report, "OUT", tmp_path)
    report = {"full_sha":"full", "arms":{a:{"sha":a} for a in ("32","64")}}
    rows = [dict(arm=a, sha=a, model="unit", rep=i, read_s=v)
            for a in usage_report.ARMS for i,v in enumerate((1., 3., 2.))]
    (tmp_path/"reload.json").write_text(json.dumps(rows))
    assert disk_costs("unit", report) == {"full":2., "32":2., "64":2.}
    report["full_sha"] = "other"
    with pytest.raises(ValueError):
        disk_costs("unit", report)


def test_questions():
    row = next(r for r in cases() if r["id"] == "qa_1-327")
    qa = questions(row)
    assert len({q for i,q,_ in qa}) == len({i for i,_,_ in qa}) == 6
    assert qa[0][1:] == (row["question"], row["answers"])
    assert normalized("10,000.") == normalized("10000")
    assert normalized("100,000") != normalized("10,000")


@pytest.mark.skipif(not lanes.supported(), reason="matched single-token kernels require AVX512")
@pytest.mark.parametrize("model_type,config", [(LlamaForCausalLM,LlamaConfig), (Qwen3ForCausalLM,Qwen3Config)])
@torch.inference_mode()
def test_repeated_readout_matches_dense_and_overwrites_suffix(model_type,config):
    torch.manual_seed(21)
    net = model_type(config(vocab_size=335,hidden_size=384,intermediate_size=416,num_attention_heads=12,
                    num_key_value_heads=3,num_hidden_layers=2,head_dim=128,attn_implementation="sdpa")).eval()
    n = 275
    raw = torch.randn(2,3,n+8,2,128).bfloat16()
    score = torch.rand(2,3,n)
    layout = Layout()
    im, _ = encode(raw, score, layout, layout.overhead(6) + 220*layout.price)
    image = Image.parse(im.serialize())
    full = raw[:,:,:n].contiguous()
    room = 32
    states = {"full":DenseSteps(full, room),"64":lanes.PackedSteps([image], room)}
    images = {"64":image}
    for suffix in (16, 5, 12):
        prompt = torch.randint(335,(1,suffix))
        for state in states.values():
            state.at = 0
        gaps = verify(net,full,images,states,prompt,room)
        assert max(max(g) for g in gaps.values()) < 0.0001
        assert states["full"].at == states["64"].at == suffix+1
        assert states["full"].live_bytes == states["64"].live_bytes == room*6*1024
