"""Native one-step cost, with no Python loop over individual heads."""
from statistics import median
from hashlib import sha256
import json
import numpy as np
from native_speed import METHODS,TASKS,MODELS,output,compile_dense,build
from direct_packets import OUT
from pilot_report import put,csv_text
from audit_masks import require


def report():
    lines=["# 所有层的单步注意力读取","",
           "各模型各 3 篇，在其 64 倍真实生成的最后一个预测位置读取。"
           "每项计时遍历全部层。每种方法每层调用一次 CPU 原生函数，使用单线程。"
           "稠密输入提前整理为逐层逐头连续数组，不计解压和拷贝成本。"
           "不同文档的地址和工作集不同，此表只报告原始分项，不声称端到端加速。","",
           "[测量范围](../../docs/direct.md) · [明细](speed.csv) · [读取内核](../../src/read_compact.cpp) · [原生对照](../../src/dense_read.cpp)","",
           "|模型|任务|压缩流 ms|同位置 FP32 ms|同位置 BF16 ms|全部 FP32 ms|全部 BF16 ms|对全部 BF16 倍率|对同位置 BF16 倍率|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    table=[]
    for m in MODELS:
        g=[]
        for t in TASKS:
            p=output(m,t,"speed")
            if not p.exists():continue
            x=json.loads(p.read_text())
            ref=output(m,t,"direct")
            require(sha256(ref.read_bytes()).hexdigest()==x["signature"] and
                    x["compiler"]==[build()[1].parent.name,compile_dense()[1]],"input")
            require(x["launches"]==(36 if "Qwen" in m else 32) and x["threads"]==1 and
                    x["max_error"]<.0002 and x["task"]==t and x["model"]==m,"benchmark")
            require(x["persistent"][0]*64<=x["persistent"][-1],"physical bytes")
            times=[]
            for k in METHODS:
                v=x["samples_ms"][k]
                require(len(v)==15 and all(y>0 and np.isfinite(y) for y in v) and median(v)==x["median_ms"][k],"timing")
                times.append(median(v))
            full=times[4]/times[0];same=times[2]/times[0]
            table.append(dict(model=m,task=t,layers=x["launches"],tail=x["tail"],answer_end=x["answer_end"],
                             **x["median_ms"],error=x["max_error"],vs_full=full,vs_selected=same))
            g.append([*times,full,same])
            lines.append("|"+m+"|"+t+"|"+"|".join("%.2f"%p for p in g[-1])+"|")
        if len(g)==3:lines.append("|"+m+"|三题中位数|"+"|".join("%.2f"%v for v in np.median(g,axis=0))+"|")
    lines+=["","倍率是稠密读取耗时除以直接读取耗时。小于 1 表示直接读取在相应比较中更慢。"
            "每份文档的 15 次计时重复使用同一组输入，只反映该 CPU 和当前共享负载下的计时波动。"
            "原始时间按文档保存在同一目录的 speed-*.json。"]
    put(OUT/"speed.csv",csv_text(table));put(OUT/"speed.md","\n".join(lines)+"\n")
    print("native timing",len(table),sum(t["layers"] for t in table))


if __name__=="__main__":report()
