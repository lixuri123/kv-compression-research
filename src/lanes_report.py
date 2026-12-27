"""Validate paired timing samples, reconstruction and accounting."""
from collections import defaultdict
from statistics import median
from hashlib import sha256
import math
import json
from audit_masks import require
from pilot_report import put,csv_text
from lanes_speed import output,MODELS,TASKS,METHODS,version,lanes
from direct_packets import OUT


def report():
    status=dict(complete=False,issues=[],documents=0,layers=0,expected=6,revision=version())
    panel=["# 单位置四查询头并行读取","",
           "在历史 KV 采用 4 位固定位置、2 位普通位置的 64 倍分支，连续测量全部层。"
           "每种方法都用同一个真实查询和同一段新增 KV。通用读取和向量化读取使用完全相同的字节流。"
           "两种稠密 BF16 对照采用与新内核相同的向量指令、在线归一化和尾段处理。"
           "同位置稠密对照已事先展开。单位为毫秒，低者好。","","[设计](../../docs/direct.md) · [逐项](lanes.csv) · "
           "[程序](../../src/lanes_speed.py) · [单元测试](../../tests/test_lanes.py)","",
           "|模型|任务|原读取|新读取|同位置 BF16|完整 BF16|原 / 新|同位置 / 新|完整 / 新|最大相对误差¹|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows=[];summary={}
    for name in MODELS:
        group=[]
        for task in TASKS:
            p=output(name,task,"lanes")
            if not p.exists():continue
            obj=json.loads(p.read_text())
            try:
                require((name,task,status["revision"],1)==(obj["model"],obj["task"],obj["revision"],obj["threads"]),"protocol")
                require(obj["build"]==lanes.compile_code()[2] and obj["source"]==sha256(output(name,task,"direct").read_bytes()).hexdigest(),"compiler or history")
                require(obj["max_read"]<.0002 and obj["max_dense"]<.0002 and obj["layers"]==(36 if "Qwen" in name else 32),"numeric")
                sizes=obj["sizes"]
                require(sizes[0]==sizes[1] and sizes[1]*64<=sizes[-1] and sizes[1]<sizes[2]<sizes[3],"cost")
                med=obj["medians"]
                for k in METHODS:
                    vals=obj["timings"][k]
                    require(len(vals)==16 and all(math.isfinite(v) and v>0 for v in vals) and median(vals)==med[k],"timing")
                vec=[med[m] for m in METHODS]+[med[m]/med["simd"] for m in ("generic","selected","full")]
                panel.append(f"|{name}|{task}|"+"|".join(f"{v:.2f}" for v in vec)+f"|{obj['max_read']:.3g}|")
                group.append(vec)
                rows.append(dict(model=name,task=task,**med,vs_generic=vec[4],vs_selected=vec[5],vs_full=vec[6],
                   n=obj["context"],tail=obj["tail"],max_read=obj["max_read"],max_dense=obj["max_dense"],
                   answer_end=obj["answer_end"],packed=sizes[1],selected_bytes=sizes[2],full_bytes=sizes[3]))
                status["layers"]+=obj["layers"]
            except Exception as ex:status["issues"].append([name,task,repr(ex)])
        if len(group)==3:
            vector=[median(v) for v in zip(*group,strict=True)]
            panel.append(f"|{name}|三题中位数|"+"|".join(f"{v:.2f}" for v in vector)+"|—|")
            summary[name]=vector
    status["documents"]=len(rows)
    status["complete"]=len(rows)==6 and not status["issues"]
    panel+=["","¹ 每层先取两个输出张量的无穷范数差，再除以参照输出无穷范数与 1 的较大者。"
            "对通用实现、独立 FP32 展开及同位置前向记录取最大值。层数及数值检查见[核验记录](lanes_audit.json)。","",
            "每项先预热 4 次，四种顺序循环轮换，随后各 16 次取中位数。各题倍率分别计算，最后对 3 题取中位数。"
            "共享机器、单线程、每次一个新位置，未计预填、压缩、权重读取、投影和 MLP，不代表 GPU 或完整生成速度。"]
    put(OUT/"lanes.md","\n".join(panel)+"\n")
    put(OUT/"lanes.csv",csv_text(rows))
    put(OUT/"lanes_audit.json",json.dumps(status,ensure_ascii=False,indent=2)+"\n")
    print(status,summary)
    if status["issues"]:raise ValueError("SIMD audit")


if __name__=="__main__":report()
