"""Count newly correct terms already suggested by the external V reader."""
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]/"results"/"frequency"
ATT=ROOT/"attention"


def combine():
    plan=json.loads((ATT/"protocol.json").read_text())
    rows=json.loads((ROOT/"inputs.json").read_text())["cases"]
    records=[]
    for model in plan["models"]:
        for row in rows:
            data=json.loads((ATT/"raw"/(model+"_"+row["id"]+".json")).read_text())
            def words(a):
                return set(re.findall(r"[a-z]+(?:['-][a-z]+)*", data["lists"][a]["text"].lower())[:10])
            pred=set(data["pred_top"])
            truth=set(row["top"])
            base=words("base")
            for key in ("pred4","pred_fixed4","pred2"):
                selected=words(key)
                gained=(selected-base)&truth
                lost=(base-selected)&truth
                records.append(dict(model=model, id=row["id"], arm=key, readout=len(pred & truth),
                  base=len(base & truth), actual=len(selected & truth),
                  new_on_list=len(gained & pred), new_elsewhere=len(gained-pred), lost=len(lost),
                  new_elsewhere_terms=" ".join(sorted(gained-pred)),
                  wrong_on_list=len((pred-truth)&selected), wrong_elsewhere=len(selected-truth-pred)))
    return records


if __name__=="__main__":
    rows=combine()
    with (ATT/"coverage.csv").open("w") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for model in sorted({r["model"] for r in rows}):
        for arm in ("pred4","pred_fixed4","pred2"):
            subset=[r for r in rows if r["model"]==model and r["arm"]==arm]
            assert len(subset)==12
            result={k:sum(r[k] for r in subset) for k in
                    ("readout","base","actual","new_on_list","new_elsewhere","lost","wrong_on_list","wrong_elsewhere")}
            assert result["actual"]==result["base"]+result["new_on_list"]+result["new_elsewhere"]-result["lost"]
            print(model,arm,result)
