"""CPU-only checks of Attic's probes against both local tokenizers and NVIDIA KeyDiff."""

import torch
from kvpress.presses.keydiff_press import KeyDiffPress
from transformers import AutoTokenizer

import attic
from packed import LLAMA, QWEN, local_model, template


def check(model_name):
    tok = AutoTokenizer.from_pretrained(local_model(model_name), local_files_only=True)
    prefix, suffix = template(tok)
    instruction = attic.qa_prompt(tok, suffix)
    assert instruction[-len(suffix):] == suffix
    assert tok.decode(instruction[:-len(suffix)]).startswith("\n\n")
    assert tok.decode(attic.qa_replay(tok, [42, 65])) == attic.QA_HEADER + tok.decode([42, 65])
    doc = list(range(100, 100 + 4099))
    offset = len(prefix)
    torch.manual_seed(13)
    kv = tuple((torch.randn(1, 2, offset + len(doc), 16), None) for _ in range(3))
    ref = KeyDiffPress()
    layer_scores = [ref.score(None, None, k[:, :, offset:], None, None, {}).mean((0, 1)) for k, _ in kv]
    score = attic._keydiff(kv, offset, len(doc))
    torch.testing.assert_close(score, torch.stack(layer_scores).mean(dim=0))
    out = attic.rehearsals(tok, doc, kv, offset, [0.0, 0.03, 0.05, 1.0])
    assert out[1.0] == [(offset, offset + 4096, doc[:4096]), (offset + 4096, offset + 4099, doc[4096:])]
    assert out[0.0][0][2] == out[0.03][1][2] == out[0.05][1][2] == []
    for r in (0.03, 0.05):
        probe = out[r][0][2]
        assert len(probe) >= int(4096 * r)
        assert probe == sorted(doc[i] for i in score[:4096].topk(len(probe)).indices.tolist())
    one = lambda text: tok.encode(text, add_special_tokens=False)[0]
    doc = [one(t) for t in ("A", "B", ".", "C", "?", "D", "!", "E", "\n", "F")]
    assert attic._sizes(tok, doc)[1] == [3, 2, 2, 2, 1]
    # Force the first position to be farthest from the mean, and choose the
    # remaining two high scores outside the anchor sentence.
    keys = torch.tensor([[-1.,0.],[1.,0.],[1.,0.],[0.,1.],[1.,0.],[0.,-1.]]+[[1.,0.]]*4)
    result = attic.rehearsals(tok, doc, ((keys[None,None],None),), 0, [0.1])
    assert result[0.1][0][2] == [doc[0], doc[3], doc[5]]
    print(model_name, "PASS: header, template, KeyDiff, chunk offsets, empty tail, top-m")


if __name__ == "__main__":
    for name in (QWEN, LLAMA):
        check(name)
