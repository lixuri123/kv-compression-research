"""Render the current counts from the independent audits. No raw answer imports."""
from pathlib import Path
from datetime import datetime
import csv
import json
from pilot_report import put

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
STAGES=[
  ("precision_cpu","重放分数档案与混合精度","records",234),
  ("cpu_replay","CPU 独立重放与短查询","records",546),
  ("stress","64 倍压力测试","records",468),
  ("replication","三组新开发题复核","records",1638),
  ("cpu_mass","固定缓存生成注意力干预","free",160),
  ("anchors","固定位置与极低预算","count",598),
  ("direct","压紧数据直接读取","verified",12),
  ("replay_fit","组均值与重放校正","count",962),
  ("anchor_repeat","固定位置复验与覆盖分解","records",2418),
  ("breadth","低于两位的精度与覆盖","count",910),
  ("expand_cpu","四组新开发题与校准验证","records",4576),
  ("copy_cpu","初读与重放概率差重排","records",1196)
]


def read_json(p):
    f=OUT/p
    return json.loads(f.read_text()) if f.exists() else {}


def main():
    stamp=datetime.now().strftime("%Y-%m-%d %H:%M")
    status=read_json("status.json")
    audit=read_json("audit.json")
    rows=[];verified=0;total=0
    for folder,title,key,count in STAGES:
        x=read_json(folder+("/status.json" if folder=="cpu_mass" else "/audit.json"))
        n=x.get(key,0)
        assert 0<=n<=count and (not x.get("complete") or n==count)
        verified+=n;total+=count
        result="完成" if x.get("complete") else "待核验" if n==count else "部分完成" if n else "尚无已审核记录"
        if x.get("issues"):result="需复核"
        rows.append(f"|[{title}]({folder}/report.md)|{n:,}|{count:,}|{result}|")
    panel=[f"# KV 压缩实验进度 · {stamp} 北京时间","",
           "以下为各脚本上次成功核验时的结果，执行中的输出可能多于表中数量。"
           "一个问题可对应几十个候选，因此生成数不能当作独立样本量。关闭的确认结果不出现在本文。","",
           "## GPU 队列","",
           f"调度器状态 `{status['state']}`，状态采样 {status['time']}。"
           f"已写入主实验 {status['committed_records']:,}/{status['expected_records']:,} 条，"
           f"核验 {audit.get('verified_records',0):,} 条。已记录计时 {status['profiles']}/{status['expected_profiles']} 项。"
           f"双问题文档核对 {audit.get('verified_two_query_docs',0)}/640，替换干预 {audit.get('verified_swaps',0):,}/16,128。"
           "当前主报告包含未完整覆盖的题型，暂不并入 CPU 均分。","",
           "|GPU 额外实验|已写入|计划|错误记录|","|---|---:|---:|---:|"]
    for k,v in status.get("extra",{}).items():
        panel.append(f"|[{k}]({k}/report.md)|{v['records']:,}|{v['expected']:,}|{v['errors']}|")
    relay=read_json("relay_cpu/audit.json")
    panel+=["","## 独立 CPU 面板","",
            f"表内核验的生成条目 {verified:,}/{total:,}。重复运行、诊断与复核不作为新增独立题目。"
            "表外另有公开预测复算、同前缀轨迹和单个词频问题的专门排查。","",
            "|面板|已核验|预登记|进度|","|---|---:|---:|---|",*rows,"",
            f"[已知目标位置的概率干预](relay_cpu/report.md)另有 {relay.get('records',0):,}/544 组条件，"
            "只衡量给定 Full 输出历史时的概率变化，不增加回答计数。","",
            "## 首个开发区组的可比结果","",
            "固定使用序号 327 的开发文档，13 个任务各 1 道。分数为百分制。"
            "只取各实验内预先指定的完整对照，分组 4 位和单尺度 2 位都使用 KVzip+ 选位、RestoreKV+ 恢复。"
            "每个倍率都计入文件头、计数和位置开销。完整缓存另作参照。","",
            "|模型|倍率|Full|BF16|分组 4 位|单尺度 2 位|","|---|---:|---:|---:|---:|---:|"]
    for model in ["Qwen3-8B","Meta-Llama-3.1-8B-Instruct"]:
        for f in (20,32,64):
            path="cpu_replay" if f!=64 else "stress"
            if not read_json(path+"/audit.json").get("complete"):continue
            with (OUT/path/"methods.csv").open() as fp:
                s={r["arm"]:float(r["score"]) for r in csv.DictReader(fp) if r["model"]==model}
            key=f"{f}x.replay." if f<64 else "64."
            extra=f"{s['64.v22']:.2f}" if f==64 else "—"
            panel.append(f"|{model}|{f}|{s['full']:.2f}|{s[key+'bf16']:.2f}|{s[key+'rot44']:.2f}|{extra}|")
    panel+=["","单题可以改变约 7.69 个百分点。Qwen 在 qa_2 上完整缓存没有命中，部分压缩结果命中，因此会出现首组分数高于 Full 的情况。"
            "这里的每个数字都是单组开发结果。尚不能据此判断通用领先、实际 GPU 显存、速度或榜单名次。","",
            "[项目与复现入口](../README.md) · [比较标准](../docs/comparison.md) · [研究过程](../docs/RESEARCH_LOG.md) · [公开预测复核](../docs/public_matrix.md)"]
    put(OUT/"PROGRESS.md","\n".join(panel)+"\n")
    print("audit summary",verified,total,status["state"])


if __name__=="__main__":main()
