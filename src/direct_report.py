"""Honest serving audit. Distinguish resident history, new states and compute."""
from statistics import median
import json
from hashlib import sha256
from direct_packets import OUT,MODELS,TASKS,FACTORS,output
from pilot_report import read,put,csv_text
from audit_masks import require


def main():
    rows=[];measure=[];errors=[]
    for name in MODELS:
        for task in TASKS:
            file=output(name,task,"check")
            if not file.exists():continue
            try:
                data=json.loads(file.read_text())
                source=output(name,task,"direct")
                require(data["artifact"]==sha256(source.read_bytes()).hexdigest(),"response changed")
                served=json.loads(source.read_text())
                require([r["factor"] for r in data["data"]]==list(FACTORS),"budgets")
                ref=OUT.parent/"anchors"/"raw"/(name+"_"+task+"-327.jsonl")
                test={r["label"]:r for r in read(ref)} if ref.is_file() else {}
                for j,v in enumerate(data["data"]):
                    require(v["max_logit"]<.02 and abs(v["mean_kl"])<.0001,"error")
                    a=served["answers"][j];f=a["factor"]
                    require(f==v["factor"] and v["size"]*f<=v["original"],"budget exceeded")
                    reference=test.get(str(f)+".both4")
                    if reference is not None:
                        require(a["sha"]==reference["sha"],"different serialized bytes")
                        same=int(a["tokens"]==reference["tokens"])
                        control=reference["score"]
                    else:
                        same=-1;control=-1
                    full_live=v["original"]+v["current"]
                    compact_live=v["size"]+v["current"]+v["shared"]+v["position"]
                    rows.append(dict(**v,bf16_match=same,bf16_grade=control,
                               live_ratio=full_live/compact_live,capacity_ratio=(v["original"]+v["capacity"])/
                                 (v["size"]+v["capacity"]+v["shared"]+v["position"])))
                for record in data["micro"]:
                    require(record["max_error"]<2e-4 and
                         all(len(t)==35 for t in record["times_us"]),"microbenchmark")
                    measure.append(dict(model=name,task=task,layer=record["layer"],context=sum(record["lengths"]),
                          tail=record["tail"],relative_error=record["max_error"],**record["medians_us"]))
            except Exception as e:errors.append([name,task,repr(e)])
    done=len(rows)==12 and len(measure)==18 and not errors and all(r["bf16_match"]>=0 for r in rows)
    status=dict(verified=len(rows),expected=12,layers=len(measure),issues=errors,complete=done)
    lines=["# 模型能否直接使用压紧的历史缓存","",f"已复核 {len(rows)}/12 份真实生成，"
          f"{len(measure)}/18 份真实层读取。两个模型各 3 个固定开发问题，不估计总体效果。"
          "存储倍率指原始 BF16 历史字节除以压缩文件实长。当前倍率在两边同时加入实际用到的 FP32 新 KV。"
          "预留倍率改为计入生成上限的整块空间。分母另含共享读表和起始位置标量。"
          "临时运算空间、模型权重、运行库与分配器未列入 KV 字节，不能等同于进程内存或显存。","",
          "[实验设计](../../docs/direct.md) · [复核记录](data.csv) · [逐层计时](layers.csv)",""]
    if rows:
        lines += ["|模型|任务|存储倍率|当前倍率|预留倍率|输出词元|最高 logit 误差|FP32 首选不同|与 BF16 逐 token 相同|得分|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
        for r in rows:
            name="Qwen" if "Qwen" in r["model"] else "Llama"
            same={-1:"待对照",1:"是",0:"否"}[r["bf16_match"]]
            lines.append(f"|{name}|{r['task']}|{r['original']/r['size']:.2f}|{r['live_ratio']:.2f}|"
                       f"{r['capacity_ratio']:.2f}|{r['count']}|{r['max_logit']:.3g}|{r['greedy']}|{same}|{100*r['score']:.2f}|")
        total=sum(r["count"] for r in rows)
        lines += ["",f"按直接生成的同一序列做前缀对照，共 {total} 个预测位置。"
                  f"直接读取与独立 FP32 展开在 {sum(r['greedy'] for r in rows)} 个位置选出的首选词元不同。"
                  f"二者和增量实际生成分别有 {sum(r['from_stream'] for r in rows)} 和 "
                  f"{sum(r['from_expanded'] for r in rows)} 个首选不同。首次问答核验与同前缀核验的目的不同。",""]
    if measure:
        lines+=["## 单层单步读取","",
                "只测 64 倍分支，在相同 GQA 查询上比较。每层每种方法预热 5 次，轮换顺序计时 35 次取中位数，再对测得的层取中位数。"
                "下列时间单位为微秒。共享服务器单 CPU 线程，包含 Python 调用。"
                "恢复到稠密 KV 的准备工作、模型权重和投影不纳入单步计时。","",
                "|模型|层样本|直接读取|同位置 BMM|同位置 SDPA|完整 BMM|完整 SDPA|",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for name in MODELS:
            group=[r for r in measure if r["model"]==name]
            if group:
                view="|".join(f"{median(v[k] for v in group):.1f}" for k in ("stream","expanded","selected_sdpa","full","full_sdpa"))
                lines.append(f"|{name}|{len(group)}|{view}|")
    if errors:lines.append(str(errors))
    put(OUT/"report.md","\n".join(lines)+"\n")
    put(OUT/"data.csv",csv_text(rows));put(OUT/"layers.csv",csv_text(measure))
    put(OUT/"audit.json",json.dumps(status,indent=2)+"\n")
    print(status)
    if errors:raise ValueError("serving audit")


if __name__=="__main__":main()
