"""Live, development-only readout. Only complete host sets enter the side-by-side report."""
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean
import json

from devpanel import ROOT, MODEL
from pilot_report import put, read

OUT=ROOT/"results"
NAMES={"full":"完整缓存","random":"随机","stream":"首尾","snap":"SnapKV","kvzip":"KVzip+",
       "kvgrad":"KVgrad","restore":"RestoreKV+","attic":"Attic","restore_attic":"RestoreKV+ 配 Attic"}
RATIOS=(.03,.05,.10,.20)
EXTRAS={"round2":("BF16 局部调整",9,130),"compact":("等字节量化",16,65),
        "factor":("恢复分解",20,65),"boundary":("分隔位置",21,65),
        "repetition":("生成重复干预",16,10)}


def main():
    snap=json.loads((OUT/"status.json").read_text())
    progress=[("原始计划生成",snap["committed_records"],58686),("独立计时",snap["profiles"],117)]
    for key,(title,size,n) in EXTRAS.items():
        count=len(list((OUT/key/"raw").glob("*.jsonl")))*size
        progress.append((title,count,size*n))
    local=0
    for name in ("audit","parts_audit","detail_audit"):
        path=OUT/"local"/(name+".json")
        if path.exists(): local+=json.loads(path.read_text())["verified"]
    progress.append(("单例定位",local,162))
    by=defaultdict(dict)
    for p in (OUT/"raw").glob(f"{MODEL}_*-dev_*.jsonl"):
        for r in read(p):
            if r["split"]!="dev" or r["arm"]!="base": continue
            key=(r["method"],r["keep"])
            if key in by[r["id"]]: raise ValueError("duplicate RULER dev subtrack")
            by[r["id"]][key]=r
    expected={(m,1. if m=="full" else k) for m in NAMES for k in RATIOS}
    complete={i:v for i,v in by.items() if set(v)==expected}
    ids=sorted(complete)
    task=Counter(i.rsplit("-",1)[0] for i in ids)
    time=datetime.now().isoformat(timespec="seconds")
    lines=["# 开发集同题进展","",f"汇总时间 {time}（北京时间）。[实时调度快照](status.json) · [原始审核](audit.json) · [研究日志](../docs/RESEARCH_LOG.md)",
           "","|项目|已提交|计划|","|---|---:|---:|"]
    for title,done,planned in progress:
        lines.append(f"|{title}|{done:,}|{planned:,}|")
    lines+=["","生成、重复对照、局部干预和独立计时是不同统计单位。单例定位共用一道题。"
            "所有新增面板均与第一轮开发集共用文档。","",
            "## Qwen3-8B 的 BF16 位置选择","",
            f"只纳入 33 个原始分支全部完成的 {len(ids)} 题，覆盖 {len(task)}/13 项。"
            "下表为已完成题目的平均分。覆盖不均时不等同于官方 13 项宏平均。","",
            "|方法|保留 3%|保留 5%|保留 10%|保留 20%|","|---|---:|---:|---:|---:|"]
    data={}
    if ids:
        for m,name in NAMES.items():
            data[m]=[mean(complete[i][m,1. if m=="full" else k]["score"] for i in ids)*100 for k in RATIOS]
            lines.append("|"+name+"|"+"|".join(f"{x:.2f}" for x in data[m])+"|")
        lines+=["","完整缓存始终使用 100%，各列重复列出作为参照。","",
                "### 5% 保留量下的分项得分","","|子任务|题数|完整缓存|KVzip+|KVgrad|RestoreKV+|Attic|RestoreKV+ 配 Attic|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t,n in sorted(task.items()):
            keys=[i for i in ids if i.rsplit("-",1)[0]==t]
            vals=[mean(complete[i][m,1. if m=="full" else .05]["score"] for i in keys)*100
                  for m in ("full","kvzip","kvgrad","restore","attic","restore_attic")]
            lines.append(f"|{t}|{n}|"+"|".join(f"{x:.2f}" for x in vals)+"|")
    lines+=["","## 独立面板","","[局部调整](round2/report.md) · [等字节量化](compact/report.md) · "
            "[恢复分解](factor/report.md) · [分隔位置](boundary/report.md) · [生成重复干预](repetition/report.md) · "
            "[公开基线逐题验证](../docs/public.md) · "
            "[单方法计时](profile/Qwen3-8B/report.md) · [复用时间估算](profile/Qwen3-8B/reuse.md)","",
            "当前只看开发集。5% 的 BF16 槽位实验与 5% 净字节量化实验不共用准确率排行榜。"
            "正式比较使用冻结候选、同题同预算、两种模型与配对区间。",""]
    put(OUT/"interim.md","\n".join(lines))
    put(OUT/"interim.json",json.dumps(dict(time=time,progress=progress,subjects=ids,tasks=task,means=data),
                                     ensure_ascii=False,indent=2)+"\n")
    print("Matched dev",len(ids),"tasks",len(task),"records",[x[1] for x in progress])


if __name__=="__main__":
    main()

