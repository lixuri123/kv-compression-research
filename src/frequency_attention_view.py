"""Offline viewer for audited attention readout outputs. No browser dependencies."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

from frequency_transfer import DOCS, _development_row

ROOT=Path(__file__).resolve().parents[1]
F=ROOT/"results/frequency"
A=F/"attention"
G=A/"geometry/decode"
LABEL={"base":"未干预","pred4":"按预测词 ×4","shuffle4":"打乱预测行 ×4","pred_fixed4":"按预测词 ×4，固定总量",
       "shuffle_fixed4":"打乱预测行 ×4，固定总量","gold4":"真实行 ×4","gold_shuffle4":"真实行的随机对照",
       "gold_fixed4":"真实行 ×4，固定总量","gold_shuffle_fixed4":"真实行的随机对照，固定总量",
       "pred2":"按预测词 ×2","word4":"全部预测词行 ×4","repeat11":"重复惩罚 1.1"}
for n in [2,4,8]:
    for k,v in [("global","所有普通行"),("gap","近邻差"),("nearest","最近邻"),("random","随机等量")]:
        LABEL[k+str(n)]=f"{v} ×{n}"

CSS="""
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;color:#1b3345;background:#f4f6f7;margin:0}
main{max-width:1180px;margin:30px auto;padding:0 20px 60px}
h1{font-size:clamp(23px,4vw,32px);line-height:1.3}h2{font-size:18px;margin:7px 0}
p,small{color:#4c6471}nav{display:flex;flex-wrap:wrap;gap:8px}
button{background:white;border:1px solid #c3d3dc;border-radius:8px;padding:10px 14px;color:#1b3345;cursor:pointer}
button[aria-pressed=true]{background:#114461;color:white}td,th{padding:8px 9px;border-bottom:1px solid #e5e9eb;text-align:right}
td:first-child,th:first-child{text-align:left;min-width:145px}table{width:100%;border-collapse:collapse;font-size:14px}
article,details{background:white;border-radius:10px;border:1px solid #dde5e7;padding:14px;margin:10px 0}
article{overflow:auto}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.bar{display:flex;gap:8px;align-items:center;justify-content:flex-end;font-variant-numeric:tabular-nums}
.bar span{width:102px;background:#edf2f2;border-radius:6px;overflow:hidden}.bar b{display:block;background:#258071;height:10px}
td:nth-child(3) .bar b{background:#936641}summary{cursor:pointer;overflow-wrap:anywhere}details details{border:0;padding:0}
pre{font:14px/1.6 ui-monospace,monospace;background:#f3f6f7;white-space:pre-wrap;overflow-wrap:anywhere;padding:10px}
tr.main{background:#e4f1f0}.different{color:#9d4424}.note{padding:12px;border-left:4px solid #218475;background:#eaf4f3}
[hidden]{display:none!important}@media(max-width:950px){.grid{grid-template-columns:1fr;gap:0}main{padding:0 10px 36px}}
"""


def bar(v,cap=10):
    return f'<div class="bar"><span><b style="width:{100*v/cap:.3f}%"></b></span>{v:.2f}</div>'


def render():
    models=json.loads((A/"protocol.json").read_text())["models"]
    gold={r["id"]:r["top"] for r in json.loads((F/"inputs.json").read_text())["cases"]}
    gold.update({doc:_development_row(doc)["answers"] for doc in DOCS})
    result=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>同一份 KV 缓存，注意力干预能找回哪些词</title><style>'+CSS+'</style><main>',
        '<small>128× 历史存储压缩　/　两款 8B 模型　/　2026-12-29</small><h1>同一份 KV 缓存，注意力干预能找回哪些词？</h1>',
        '<p>命中按前十个英文词中出现过的不同目标个数计算。重复计第二次及之后的同词，均为每篇平均值。粗体行标出预先确定的主要比较。</p>',
        '<nav>']
    panels=[("词典引导","pred4",A,"correct","合成词表，共六组镜像。词典引导额外使用已知词汇，真实行条件使用答案和原位置，仅作诊断。"),
            ("无词典 · 合成词表","gap4",G,"strict10","同一批合成数据。只依据 V 向量之间的相似性选行，用等量随机和全部普通行作比较。"),
            ("无词典 · 原始 CWE","gap4",G,"strict10","五道原始开发题。原分使用项目整段子串计分，满分 100。不要直接与前十词命中作差。")]
    for i,(label,*_) in enumerate(panels):
        result.append(f'<button type="button" aria-pressed="{str(i==0).lower()}" onclick="show({i})">{label}</button>')
    result.append('</nav>')
    for i,(label,primary,path,metric,note) in enumerate(panels):
        result.append(f'<section id="panel{i}"'+(' hidden' if i else '')+'><p class="note">'+note+'</p>')
        with (path/"lists.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if (r["id"] in DOCS)==(i==2)]
        arms=json.loads((path/"protocol.json").read_text())["arms"]
        docs=sorted({r["id"] for r in rows})
        assert len(docs)==(5 if i==2 else 12)
        assert len(rows)==len(arms)*len(models)*len(docs)
        result.append('<div class="grid">')
        for m in models:
            result.append(f'<article><h2>{escape(m)}</h2><table><tr><th>条件</th><th>命中 / 10</th><th>重复 / 10</th>'
                          +('<th>原分</th>' if i==2 else '')+'</tr>')
            for a in arms:
                group=[r for r in rows if r["model"]==m and r["arm"]==a]
                avg=lambda k:mean(float(r[k]) for r in group)
                chosen=a in (primary,"shuffle4" if i==0 else "random4")
                title=LABEL[a] if not chosen else "<strong>"+LABEL[a]+"</strong>"
                result.append(f'<tr class="{"main" if chosen else ""}"><td>{title}</td><td>{bar(avg(metric))}</td>'
                              f'<td>{bar(avg("duplicate"))}</td>'+ (f'<td>{avg("score"):.1f}</td>' if i==2 else '')+'</tr>')
            result.append('</table></article>')
        result.append('</div><h2>逐篇查看原始回答</h2><p>先展开题目，再展开条件。显示全部已生成内容，部分输出超过十词。</p>')
        for doc in docs:
            result.append(f'<details><summary>{doc}　{escape(", ".join(gold[doc]))}</summary><div class="grid">')
            for m in models:
                data={r["arm"]:r for r in rows if r["model"]==m and r["id"]==doc}
                result.append(f'<article><h2>{escape(m)}</h2>')
                if not i:
                    shortlist=json.loads((A/"raw"/f"{m}_{doc}.json").read_text())["pred_top"]
                    result.append('<p>词典预测　'+escape(", ".join(shortlist))+'</p>')
                for a in arms:
                    r=data[a]
                    result.append(f'<details><summary>{LABEL[a]}　{r[metric]}/10　重复 {r["duplicate"]}</summary>'
                                  f'<pre>{escape(r["text"])}</pre></details>')
                result.append('</article>')
            result.append('</div></details>')
        result.append('</section>')
    result.append("""</main><script>
function show(k){
 document.querySelectorAll("section").forEach((p,i)=>p.hidden=i!==k);
 document.querySelectorAll("button").forEach((b,i)=>b.setAttribute("aria-pressed",String(k===i)));
}
</script></html>""")
    return "\n".join(result)


if __name__=="__main__":
    (ROOT/"docs/frequency_attention_view.html").write_text(render())
