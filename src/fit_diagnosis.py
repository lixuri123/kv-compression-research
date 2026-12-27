"""Mechanism diagnostics for the replay fit. Scores never affect calibration."""
from statistics import mean
import json
import numpy as np
from pilot_report import read,put,csv_text
from audit_masks import ARCH,require
from fit_trial import seal,MODELS,subjects,dest,OUT


def document(name,row,version):
    data=read(dest(name,row))
    require([q["arm"] for q in data]==list(version["arms"]) and
            all(q["version"]==version["revision"] and q["id"]==row["id"] and q["split"]=="dev" for q in data),"split")
    l,h=ARCH[name]
    with np.load(dest(name,row,"diagnostics"),allow_pickle=False) as archive:
        error=archive["stats"]
        labels=archive["observed"].tolist()
        masks=archive["masks"]
        keys=archive["tags"].tolist()
        require(error.shape==(len(labels),l*h,3) and np.isfinite(error).all() and error.min()>=0,"statistics")
    vals={d["arm"]:d for d in data}
    out={}
    for label,stats in zip(labels,error,strict=True):
        key=label.split(".")[0]+".code.peak"
        require(np.array_equal(masks[keys.index(label)],masks[keys.index(key)]) and
                vals[key]["payload"]==vals[label]["payload"],"controls")
        out[label]=dict(stats=stats.reshape(l,h,3).astype(np.float64),score=vals[label]["score"],
             same=vals[label]["tokens"]==vals[key]["tokens"],replay=vals[label]["replay"],fit=vals[label]["fitted"])
    return out


def report():
    version=seal()
    audit=json.loads((OUT/"audit.json").read_text())
    require(not audit["issues"] and audit["revision"]==version["revision"],"invalid primary audit")
    lines=["# 重放时一次校准能否迁移到未见问题","",
        "在 327 号开发组，给定相同的原始位置、相同的恢复位置和字节数。压缩时只用重放问题，"
        "真实任务的查询在所有回答锁定后提取。换 K 一列保持精确 V，联合列使用各自的 K、V。"
        "两者均比较同位置原始 KV 的注意力输出，排除恢复槽。相对下降为用对照作分母的误差变化。"
        "每篇先对所有层头和查询取均值，再对篇目等权，越低越好。这不能衡量删掉位置产生的误差。","",
        "[生成得分](report.md) · [逐层差](layers.csv) · [同题差](contrasts.csv) · [设计](../../docs/replay_fit.md)",""]
    layers=[];counts=[];included=0
    for name in MODELS:
        if not all(dest(name,row).exists() for row in subjects()):continue
        table=[document(name,r,version) for r in subjects()]
        included+=len(table)*len(version["arms"])
        lines+=[f"## {name}",""]
        for f in (64,128):
            lines += [f"### {f} 倍","",
              "|方法|加权 logit 误差|换 K|联合|相对该方法换 K 的误差下降|换 K 改善篇数|联合改善篇数|得分差 pp|升 / 降|输出 token 变化篇数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            def collect(branch):
                obs=[o[f"{f}.code.{branch}"] for o in table]
                return np.stack([z["stats"] for z in obs]),np.array([z["score"] for z in obs]),sum(not z["same"] for z in obs)
            peak,own,_=collect("peak")
            for control in ("peak","ls","norm","dual","headmean","permutation","sphere","sphere_raw"):
                alt,other,changed=collect(control)
                delta=peak-alt
                doc=delta.mean((1,2))
                avg=alt.mean((0,1,2))
                n=(doc<0).sum(0)
                diff=(own-other)*100.
                d=100*(1.-peak[...,1].mean()/avg[1])
                lines.append(f"|{control}|{avg[0]:.5f}|{avg[1]:.5f}|{avg[2]:.5f}|{d:+.2f}%|"
                       f"{n[1]}/13|{n[2]}/13|{diff.mean():+.2f}|{(diff>0).sum()} / {(diff<0).sum()}|{changed}|")
                for i,entry in enumerate(subjects()):
                    counts.append(dict(model=name,ratio=f,id=entry["id"],contrast=control,
                        d_logit=doc[i,0],d_k=doc[i,1],d_joint=doc[i,2],d_score_pp=diff[i]))
                for i,r in enumerate(delta.mean((0,2))):
                    layers.append(dict(model=name,ratio=f,layer=i,contrast=control,d_logit=r[0],d_k=r[1],d_joint=r[2],
                                       k_better=int((delta[:,i,:,1].mean(1)<0).sum())))
            lines+=[""]
    require(included<=audit["count"],"refresh fit_report first")
    lines+=["正的得分差表示 peak 较高。CSV 中的误差差值统一按 peak 减对照计算，负数表示误差较低。"
            "层与头不作为独立样本，改善篇数使用完整的 13 道题作为分母。"]
    put(OUT/"mechanism.md","\n".join(lines)+"\n")
    put(OUT/"layers.csv",csv_text(layers));put(OUT/"contrasts.csv",csv_text(counts))
    print("mechanism",included,"paired records")


if __name__=="__main__":report()
