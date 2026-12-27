"""Exploratory source cross on the one identified FWE divergence, with matched-prefix logits."""
import json
import numpy as np
import time
import torch
from transformers import AutoTokenizer
import cpu_prefix as cp
import cpu_replay_bank as bank
import cpu_replay_eval as ev
import precision_cpu as pc
import cpu_decode as cd
import codec
import grade
from candidates import select
from packed import ROOT,QWEN,template,pack_ids,local_model
from pilot_report import read,put

OUT=ROOT/"results"/"fwe_cross"
NAMES=("archive","cpu","rounded")


def inputs(tok):
    row=next(r for r in cp.cases() if r["id"]=="fwe-327")
    prefix,doc,_=cp.inputs(tok,row)
    x=cp.read(row,prefix,doc)
    fresh,_=bank.read(QWEN,row,prefix,doc)
    y=fresh["rows"]
    n=len(prefix)+len(doc)
    if not torch.equal(x[:,:,:n],y[:,:,:n]):raise ValueError("not a matched prefix")
    hosts=[next(v for v in read(pc.OUT/"raw"/"fwe-327.jsonl") if v["arm"]=="kvzip.flat"),
           next(v for v in read(ev.artifact(QWEN,row,"jsonl")) if v["arm"]=="20x.replay.rot44")]
    limit=hosts[0]["storage_cap"]
    if limit!=hosts[1]["cap"]:raise ValueError("budget")
    def unpack(z):return torch.from_numpy(np.unpackbits(z,count=n,axis=-1,bitorder="little")).bool()
    with np.load(pc.OUT/"traces"/"fwe-327.npz") as f:old=unpack(f["kvzip"])
    with np.load(ev.artifact(QWEN,row,"npz")) as f:
        new=unpack(f["masks"][f["arms"].tolist().index("20x.replay.rot44")])
    size=int(old.sum())
    if size!=int(new.sum()) or not torch.equal(new,select(fresh["kvzip"],size)):
        raise ValueError("inconsistent selection")
    masks=[old,new,select(fresh["kvzip"].bfloat16(),size)]
    full=cd.Store(x[:,:,:n].reshape(-1,2,128),torch.full(x.shape[:2],n),n)
    data=[full]
    tags=[]
    for i,mask in enumerate(masks):
        for j,src in enumerate((x,y)):
            compressed=codec.encode(src,mask,8,codec.Spec(),limit)
            storage,sha=pc.unpack(compressed,mask)
            if i==j and sha!=hosts[i].get("hash",hosts[i].get("serialization_sha256")):
                raise ValueError("failed endpoint hash")
            data.append(storage)
            tags.append(dict(mask=NAMES[i],restore=["native","rounded-prefix"][j],sha=sha))
    diff=x[:,:,n:].float()-y[:,:,n:].float()
    info=dict(n=n,ordinary=size-4*x.size(0)*x.size(1),payload=hosts[0]["payload"],
          swaps=int((old&~new).sum()),rounded_delta=int((new&~masks[2]).sum()),
          swap_jaccard=float((old&new).sum()/(old|new).sum()),
          rel_restore=float(diff.norm()/x[:,:,n:].float().norm()))
    return row,data,tags,hosts,info


@torch.inference_mode()
def main():
    start=time.monotonic()
    model,tok=bank.load(QWEN)
    row,stores,tags,hosts,info=inputs(tok)
    q=pack_ids(row["question"],tok)+template(tok)[1]+pack_ids(row["answer_prefix"],tok)
    pk=cd.CPUDecode(stores,len(q)+row["max_new"])
    responses,err=cd.generate(model,tok,pk,q,row["max_new"],verify=pc.check_full(model,stores[0],q))
    # Define the two alternatives AFTER free generation, without gold labels.
    lhs,rhs=[v["tokens"] for v in hosts]
    step=next(i for i,(x,y) in enumerate(zip(lhs,rhs)) if x!=y)
    pk.at=0
    logits=pk.forward(model,torch.tensor([q+lhs[:step]]).expand(len(stores),-1))
    margins=(logits[:,lhs[step]]-logits[:,rhs[step]]).tolist()
    info.update(step=step,old_piece=tok.decode(lhs[step]),new_piece=tok.decode(rhs[step]),first_gap=err,
                ref_margin=margins[0],source_matches=[responses[1+3*j][1]==v["tokens"] for j,v in enumerate(hosts)])
    for k,(p,ids,stop) in enumerate(responses[1:]):
        tags[k].update(score=grade.score(row,p),pred=p,tokens=ids,margin=margins[k+1],stopped=stop)
    out=dict(**info,entries=tags,duration=time.monotonic()-start)
    put(OUT/"result.json",json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(info)
    rows=["# 同一词频问题的交叉复核","",
          "Qwen3-8B 在 fwe-327 上的两次 20 倍分组 K4V4 实验出现了不同的第三个词。"
          "本次只交叉替换筛选掩码和八个恢复槽。正文 BF16 缓存完全相等，两个原始端点的文件 SHA-256 均与原先相符。"
          "archive 使用旧 GPU 档案的选位。cpu 使用新计算的 FP32 重放选位。rounded 只将后一份分数舍入到 BF16 再选位。"
          "native 直接基于 FP32 正文计算恢复位置。rounded-prefix 将正文舍入为 BF16 后再恢复。","",
          f"每份文件 {info['payload']:,} 字节。两套普通位置相差 {info['swaps']:,} 个替换，共 {info['ordinary']:,} 个。"
          f"只舍入分数会改变 {info['rounded_delta']:,} 个位置。两次恢复向量的相对范数差为 {info['rel_restore']:.3%}。"
          f"首 token 与原生模型的最大 logits 差为 {err:.3g}。","",
          f"两个原始端点在第 {step+1} 个 token 分歧。强制输入相同的前 {step} 个已生成 token，"
          f"用 {tok.decode(lhs[step])!r} 相对 {tok.decode(rhs[step])!r} 的 logit 差表示偏好。"
          f"完整上下文该值为 {margins[0]:.4f}。","",
          "|掩码|恢复输入|回答|分数 %|偏好|","|---|---|---|---:|---:|"]
    for v in tags:
        rows.append(f"|{v['mask']}|{v['restore']}|{v['pred'].strip()}|{100*v['score']:.2f}|{v['margin']:.4f}|")
        print(v["mask"],v["restore"],v["pred"],v["score"],v["margin"])
    if all(info["source_matches"]) and [round(v["score"]*3) for v in tags]==[3,3,2,2,2,2]:
        diff=sum(abs(tags[i]["margin"]-tags[i+1]["margin"]) for i in (0,2,4))/3
        rows+=["",f"对角的两次原始生成逐 token 复现。保持恢复方式时替换掩码会翻转这一题的结论。保持掩码时替换恢复方式，只有约 {diff:.3f} 的 logit 变化，答案不变。单把新分数舍入到 BF16 再选位，答案也没有恢复。选位差异包括不同的重放路径和浮点运算，不能归于单独一个硬件因素。这一题是观察到差异后专门选的，只能解释此处的敏感性。"]
    else:
        rows+=["",f"两个原始端点的完整生成序列匹配情况为 {info['source_matches']}。需要逐个比较上表。"]
    put(OUT/"report.md","\n".join(rows)+"\n")


if __name__=="__main__":main()
