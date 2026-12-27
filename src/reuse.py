"""Paired, single-GPU latency accounting. No task scores or future queries are used."""
from statistics import median
from math import ceil, isfinite
import json

from report import METHOD, ROOT

LENGTHS=(1,32)
REUSE_COUNTS=(1,8,32,128)


def entry(full,arm,tokens):
    if tokens<1 or full["method"]!="full" or arm["method"]=="full":
        raise ValueError("expected Full paired with a distinct method")
    for k in ("id","gpu_uuid","n_ctx","model","timing","task","batch"):
        if full[k]!=arm[k]: raise ValueError(f"no valid match on {k}")
    if full["batch"]!=1 or arm["timing"]!="single":
        raise ValueError("requires serial single-document observations")
    if full["keep"]!=1 or arm["keep"]!=.05:
        raise ValueError("budget mismatch")
    def build(x):
        return x["prefill_ms"]+x["compress_ms"]+x["pack_batch_ms"]
    def ask(x):
        return x["first_batch_ms"]+(tokens-1)*(x["tpot_ms"] or 0.)
    for r in [full,arm]:
        if abs(build(r)+r["first_batch_ms"]-r["ttft_ms"])>.12:
            raise ValueError("first-token time does not reconcile")
        if tokens>1 and not r["tpot_ms"]:return None
    cost=build(arm)-build(full)
    saved=ask(full)-ask(arm)
    # If later queries are slower, a favourable first run cannot imply
    # that more queries will always help. Keep these cases separate.
    crossover=max(1,ceil(cost/saved)) if saved>0 else (1 if saved==0 and cost<=0 else None)
    if not all(map(isfinite,(cost,saved))): raise ValueError("invalid times")
    return dict(id=arm["id"],method=arm["method"],tokens=tokens,
                thermal_clear=all(r["thermal"]=="no" and r["telemetry_n"]>0 for r in [full,arm]),
                extra_build_ms=cost,warm_saving_ms=saved,break_even=crossover,
                deltas_ms={str(n):cost-n*saved for n in REUSE_COUNTS})


def paired(rows):
    data={}
    for r in rows:
        k=(r["id"],r["method"])
        if k in data: raise ValueError("duplicate profile row")
        data[k]=r
    result=[]
    for (d,m),r in sorted(data.items()):
        if m=="full" or (d,"full") not in data: continue
        for tokens in LENGTHS:
            x=entry(data[d,"full"],r,tokens)
            if x is not None: result.append(x)
    return result


def report(out,rows):
    pairs=paired(rows)
    text=["# 同一文档多次提问的时间估算","",
        "每一行都与同一张卡、同一份正文的完整缓存配对。只有两次测量均有驱动采样、均未检出热降频时，才纳入下表。"
        "热降频和缺少遥测的记录留在 [配对明细](reuse.json)。","",
        "假设两种方法都复用正文。一次性成本为预填、压缩和打包之和。每问成本为首个回答 token 的前向和后续解码。"
        "每问固定生成 1 或 32 个 token。后者以该次实测 TPOT 线性外推，少于两个 token 的回答不参与该项估算。"
        "真机未重复发起这些请求，也未测并发、搬运、跨问复制和重置。该估算只用于判断构建成本的量级。","",
        "构建差、每问节省、总时间差均为同题配对毫秒中位数。总时间差小于零表示估算更快。"
        "持平列表示在某个提问次数后可持续不慢于完整缓存的文档数，分母是温度合格且计时可用的题数。"
        "次数是这些能持平样本各自最早持平次数的中位数。合格题数不同的行不可直接比较。",""]
    for length in LENGTHS:
        text+=[f"## 每问输出 {length} 个 token","",
               "|方法|合格 / 已配对|构建差|每问节省|持平|次数|1 问差|8 问差|32 问差|128 问差|",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHOD:
            sub=[r for r in pairs if r["tokens"]==length and r["method"]==m]
            if not sub: continue
            valid=[r for r in sub if r["thermal_clear"]]
            crossing=[r['break_even'] for r in valid if r['break_even'] is not None]
            def med(z):return f"{median(z):.2f}" if z else "—"
            nums=[med([r[k] for r in valid]) for k in ("extra_build_ms","warm_saving_ms")]
            vals=[med([r["deltas_ms"][str(n)] for r in valid]) for n in REUSE_COUNTS]
            text.append("|"+"|".join([METHOD[m],f"{len(valid)} / {len(sub)}",*nums,
                           f"{len(crossing)} / {len(valid)}" if valid else "—",med(crossing),*vals])+"|")
        text.append("")
    for filename,data in [("reuse.md","\n".join(text)),("reuse.json",json.dumps(pairs,indent=2,allow_nan=False)+"\n")]:
        temp=out/(filename+".partial")
        temp.write_text(data)
        temp.replace(out/filename)


if __name__=="__main__":
    out=ROOT/"results/profile/Qwen3-8B"
    report(out,[json.loads(p.read_text()) for p in sorted((out/"records").glob("*.json"))])
