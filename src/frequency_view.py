"""Produce an offline evidence view. Scores come from audited CSVs, not rescoring."""
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
import re
from statistics import mean

BASE = Path(__file__).resolve().parents[1]/"results"/"frequency"
V = BASE/"value_readout"
CSS = """
*{box-sizing:border-box}body{font-family:system-ui,sans-serif;color:#203848;background:#f5f6f4;margin:0}
main{max-width:1120px;margin:28px auto;padding:0 20px 40px}
small,p{line-height:1.7;color:#516575}h1{font-size:clamp(24px,4vw,32px);margin:.4em 0}
h2{font-size:20px;margin:.5em 0}h3{margin:22px 0 4px;font-size:16px}
.duo{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article,details{background:white;border:1px solid #d9e0de;border-radius:10px;padding:16px;margin:6px 0}
summary{cursor:pointer;font-weight:bold;line-height:1.7}summary:focus{outline:2px solid #2d8b8a}
.track{background:#eff1f2;border-radius:4px;height:12px;overflow:hidden}
.bar{display:grid;grid-template-columns:116px 1fr 42px;gap:12px;align-items:center;font-size:14px;margin:10px 0}
.bar span:last-child{text-align:right;font-variant-numeric:tabular-nums}.track i{display:block;height:100%}
b{font-weight:600}.chips{line-height:2.15}em{font-size:14px;padding:3px 6px;background:#edf1f5;border-radius:4px;font-style:normal}
.good{color:#045d4d;background:#d8f2ea}.dup{background:#fce3dc;color:#993320}.other{background:#fff1c9;color:#795415}
details details{border:0;padding:0}pre{max-width:100%;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6}
table{width:100%;font-size:14px;border-collapse:collapse}td,th{text-align:left;padding:6px 4px;border-bottom:1px solid #edf0f0}
@media(max-width:790px){.duo{grid-template-columns:1fr;gap:0}main{padding:0 10px 20px}.bar{gap:6px}}
"""
LABELS = (("full","完整缓存","#234761"),("64.peak","64×","#597997"),
          ("128.peak","128×","#ba4a32"),("penalty","128× 加惩罚","#c88c47"),
          ("exact","同选位 BF16","#80689e"),("vote","额外 V 读出","#147266"))


def read(path):
    return list(csv.DictReader(path.open()))


def chips(text, r):
    words = re.findall(r"[a-z]+(?:['-][a-z]+)*",text.casefold())[:10]
    seen, out = set(), []
    for w in words:
        kind = "dup" if w in seen else "good" if w in r["top"] else "other" if w in r["words"] else ""
        seen.add(w)
        out.append('<em class="'+kind+'">'+escape(w)+'</em>')
    return " ".join(out) if out else "未输出英文词"


def render():
    cases = json.loads((BASE/"inputs.json").read_text())["cases"]
    models = json.loads((BASE/"protocol.json").read_text())["models"]
    lists = read(BASE/"lists.csv")
    tests = read(BASE/"pairs.csv")
    votes = read(V/"metrics.csv")
    cross = read(V/"cross.csv")
    assert (len(cases),len(lists),len(tests),len(votes),len(cross))==(12,288,1152,192,384)
    body = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>压缩后还能读出哪些高频词</title><style>'+CSS+'</style><main>',
            '<small>KV 缓存研究　/　词频配对实验　/　2026-12-29</small>',
            '<h1>压缩后还能读出哪些高频词？</h1>',
            '<p>同一词表分别测给出两个候选时的选择、自由列举十词和带词典的额外读出。'
            '共六个布局，每个布局含两份镜像。所有条形均为每篇十词命中数的均值，满分 10。</p><div class="duo">']
    for model in models:
        body.append("<article><h2>"+escape(model)+"</h2>")
        for key,title,color in LABELS:
            if key=="vote":
                values=[float(d["hits"]) for d in votes if d["model"]==model and
                        d["budget"]=="128" and d["condition"]=="peak"]
            else:
                arm = {"penalty":"128.peak","exact":"128.exact"}.get(key,key)
                p = "1.1" if key=="penalty" else "1.0"
                values=[int(d["correct"]) for d in lists if d["model"]==model and d["arm"]==arm and d["penalty"]==p]
            assert len(values)==12
            v = mean(values)
            body.append(f'<div class="bar"><span>{title}</span><div class="track"><i style="width:{10*v:.2f}%;'
                        f'background:{color}"></i></div><span>{v:.2f}</span></div>')
        body.append('<table><tr><th>大频差二选一</th><th>判对</th><th>两份都对</th></tr>')
        summary=json.loads((BASE/"summary.json").read_text())["stats"][model]
        for k,title,_ in LABELS[:3]:
            d=summary[k]["wide"]
            body.append(f"<tr><td>{title}</td><td>{d['acc']*48:g} / 48</td><td>{d['both']*24:g} / 24</td></tr>")
        body.append("</table></article>")
    body += ['</div><p>同选位 BF16 超出预算，只检查恢复精度的影响。额外 V 读出使用独立的已知词汇词典，'
             '按识别票数排名，在第十名并列时取期望。它未改变原模型生成。大频差取 30 对 3 和 24 对 9 两档，'
             '每题交换候选顺序后对分差取平均。</p>',
             '<h2>展开查看同一布局的两份答案</h2><p class="chips"><em class="good">命中</em> '
             '<em class="dup">重复</em> <em class="other">表内干扰</em> <em>表外词</em>　只标记前十个英文词。</p>']
    for i in range(6):
        src = [r for r in cases if r["layout"]==i]
        assert len(src)==2
        body.append(f'<details class="layout"><summary>布局 {i+1}　{src[0]["id"]} 和 {src[1]["id"]}</summary><div class="duo">')
        for r in src:
            doc = r["id"]
            counts = Counter(r["words"])
            gold = "　".join(f"{w} × {counts[w]}" for w in sorted(r["top"],key=lambda w:-counts[w]))
            body.append(f'<section><h3>{doc}　真实前十词</h3><p>{escape(gold)}</p>')
            for model in models:
                body.append('<h3>'+escape(model)+'</h3>')
                for key,title,_ in LABELS:
                    if key=="vote":
                        d=next(x for x in cross if x["model"]==model and x["id"]==doc and x["budget"]=="128"
                               and x["method"]=="vote_peak")
                        body.append(f'<p>{title}本篇命中 {float(d["correct"]):.2f}，用镜像答案计分为 {float(d["opposite"]):.2f}。</p>')
                    else:
                        arm = {"penalty":"128.peak","exact":"128.exact"}.get(key,key)
                        p = "1.1" if key=="penalty" else "1.0"
                        d=next(x for x in lists if x["model"]==model and x["id"]==doc and
                               x["arm"]==arm and x["penalty"]==p)
                        body.append(f'<details><summary>{title}　{d["correct"]} / 10</summary><pre>{escape(d["text"])}</pre>'
                                    f'</details><div class="chips">{chips(d["text"],r)}</div>')
            body.append('</section>')
        body.append('</div></details>')
    body.append('<p>每个布局内两份词表词汇相同，同时交换八对词的频次。展开每个条件可看模型原始文本。'
                '高分可以由局部线索产生，不能单独说明模型精确计数。</p></main></html>')
    return "\n".join(body)


if __name__=="__main__":
    (BASE.parents[1]/"docs"/"frequency_view.html").write_text(render())
