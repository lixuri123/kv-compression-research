"""Small deterministic checks with no model, network, or benchmark IO."""
import pytest

import frequency_geo_report as report


def test_mirror_counts_only_first_ten():
    row = {"layout":2,"mirror":0,"top":list("abcdefghij"),"words":list("abcdefghijklmnopqrst")}
    twin = {"layout":2,"mirror":1,"top":list("abklmnopqr")}
    m = report.metrics("a, a, c, d, e, f, g, h, k, x, i",row,twin)
    assert (m["strict10"],m["strict"],m["duplicate"],m["outside"],m["distractor"]) == (7,8,1,1,1)
    assert m["opposite"] == 2 and m["mirror_gap"] == 5


def test_dev_split_and_scores():
    row = dict(id=report.transfer.DOCS[0],split="dev",task="cwe",
               answers=["rain","blue-eyed","last"]+[f"other{i}" for i in range(7)])
    m = report.metrics("rainy, blue-eyed, say, say, say, say, say, say, say, say, last",row)
    assert (m["score"],m["strict"],m["strict10"]) == (30,2,1)
    assert m["mirror_gap"] is None
    with pytest.raises(ValueError):
        report.metrics("",{**row,"split":"confirmation"})


def test_paired_layout_differences():
    rows = [dict(id=str(i),unit=i//2,arm=tag,strict10=values[i])
            for tag,values in [("gap4",[5,3,5,6]),("random4",[3,2,8,7])] for i in range(4)]
    contrast = report.paired(rows,"gap4","random4","strict10",2)
    assert contrast == dict(delta=-.25,units={"0":1.5,"1":-2},wins=1,ties=0,losses=1)
    with pytest.raises(ValueError,match="unpaired"):
        report.paired(rows[:-1],"gap4","random4","strict10",2)
    with pytest.raises(ValueError,match="partial"):
        report.paired([x for x in rows if x["id"]!="0"],"gap4","random4","strict10",2)


class Tokenizer:
    def __len__(self):
        return 4

    def decode(self, ids, **kwargs):
        return "abc"


def test_generated_tokens():
    item = dict(tokens=[0,1,3],stopped=True,text="abc")
    report.verify_generation(item,Tokenizer(),{3},4)
    for patch in [dict(tokens=[1,3,3]),dict(stopped=False),dict(text="x"),dict(tokens=[1,4,3])]:
        with pytest.raises(ValueError):
            report.verify_generation({**item,**patch},Tokenizer(),{3},4)


def test_summary_keeps_fixed_primary_and_time_units():
    plan = dict(arms=["base","gap4","random4","global4","gap8"],methods=["gap"])
    group = []
    for n in range(2):
        for a,h in zip(plan["arms"],[4,6,5,7,10]):
            group.append(dict(arm=a,id=str(n),unit=str(n),strict10=h,strict=h,score=h*10,
                              duplicate=0,missing=0,tokens=11,stopped=True,selected=2,gap=.00002,
                              replay_equal=(True if n==0 else None),seconds=15+n,select_s=.1,
                              ordinary=40,quota=6,payload=300))
    s = report.summarize(group,plan,False)
    assert s["primary"] == "gap4" and s["seconds"] == 15.5
    assert s["replays"] == s["matched"] == 1
    assert s["contrasts"]["global4"]["score"]["delta"] == -10
    assert s["contrasts"]["base"]["strict10"]["units"] == {"0":2,"1":2}
    page = report.report(dict(primary="gap4",rebuilt_masks=True,models={"model":{"dev":s}}))
    assert "gap8" in page and "缺少旧回答 1 份" in page

