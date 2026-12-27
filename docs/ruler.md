# RULER 4096 开发集和确认集

## 来源

使用 [NVIDIA KVPress 指定的 RULER 版本](https://github.com/NVIDIA/kvpress/tree/0c911702741198df6f5120efe9b4302b6969d849/evaluation/benchmarks/ruler)，取自 [simonjegou/ruler 的 4096 配置](https://huggingface.co/datasets/simonjegou/ruler/tree/24adceac8a0e6532936e8d721cd9e9084d2e4686/4096)。公开数据只有一个 test 分区。本文中的 dev 和 test 是在该分区上新建的两个不重叠子集，均不用于训练。完整来源有 13 项，每项 500 条。

| 文件 | SHA-256 |
|---|---|
| `third_party/ruler/4096.parquet` | `47951890333763a6eede43bc5dbdc9f4f028f312a312f7299db05f7485ad1444` |
| `data/ruler.jsonl` | `8bd6d1f9a6f795534e0a1f187018a2ba01113d8608ce50d4f75e7a910b1b8d0d` |

每项按原始 parquet 内顺序从 0 编号。Python 3.11 的 `random.Random(42).sample(range(500), 50)` 选择开发序号，剩余 450 个序号升序排列，再用种子 7 无放回抽 50 个确认序号。各任务采用相同索引划分，以免合成任务之间同序号的相关样本跨划分。ID 以任务名加三位原始序号组成。每个划分 650 条，合计 1300 条。已核实没有完全相同的正文。两套数据来自同一任务生成器，可能共享样例、底文或文档片段，不能据此检验跨领域迁移。

## 请求边界

保留上游提供的 `context`、`question`、`answer_prefix` 原文和空白。压缩阶段仅能接触对话模板开头与正文，之后再处理问题、模板的 assistant 起始片段和回答前缀。回答前缀用于续写，不参与评分。参考答案 `answers` 从不追加到提示中。

原版 CWE 和 VT 的正文中有已解的其他示例。CWE 的问题和回答起始词是固定文案，所以会出现在前一个示例中。构建代码检查当前列表与问题的分界，保留示例。聚合类任务的目标也可能由首句说明，实验这里控制的是压缩时能看到哪些字符串，不能保证每项任务的意图都完全未知。

| 任务 | 每个子任务生成上限 |
|---|---:|
| `niah_single_1/2/3`、`niah_multikey_1/2/3`、`niah_multivalue`、`niah_multiquery` | 128 |
| `vt` | 30 |
| `cwe` | 120 |
| `fwe` | 50 |
| `qa_1`、`qa_2` | 32 |

4096 是来源配置名。KVPress 使用 Llama 3.1 分词器生成该版本，评估时应保留每个样本的完整正文。下表为两个本地分词器在这 1300 条正文上的实测，不含对话模板、问题和新生成的 token。

| 模型 | 正文最短 / 中位 / 最长 | 超过 4096 的条数 | MK2 最短 / 中位 / 最长 |
|---|---:|---:|---:|
| Qwen3-8B | 1824 / 3808 / 5345 | 211 | 4374 / 4410.5 / 4445 |
| Meta-Llama-3.1-8B-Instruct | 1761 / 3744 / 4050 | 0 | 3570 / 3605 / 3641 |

## 评分

[src/grade.py](../src/grade.py) 对齐 [KVPress 的 RULER 指标](https://github.com/NVIDIA/kvpress/blob/0c911702741198df6f5120efe9b4302b6969d849/evaluation/benchmarks/ruler/calculate_metrics.py)。对生成续文去掉两端空白、删除 ASCII 0–31 的控制字符，再忽略大小写做子串匹配。两项 QA 只需命中一种有效别名。其余任务得分为命中参考项的比例，不要求全部正确或顺序一致。逐题返回 0–1，按子任务取均值后乘 100 即为上游百分制，按 13 项等权汇总。子串规则可能给列举多个猜测的回答记分，所以它不能直接替代配对实验的首个六位数评分。

## 复现与测试

在项目根目录运行下列命令。已有原始 parquet 时只校验本地文件，缺失时按固定修订号下载。重新构建后需核对文件摘要。

```bash
../Tool-Cognition-Action/data/repro-env/bin/python src/ruler_data.py
PYTHONPATH=src:third_party/kvpress/evaluation/benchmarks/ruler ../Tool-Cognition-Action/data/repro-env/bin/python - <<'PY'
import json
import pandas as pd
from calculate_metrics import calculate_metrics
from grade import score
from ruler_data import build, DEST, TASKS

rows = [json.loads(line) for line in DEST.open()]
assert rows == list(build())
assert len(rows) == len({x["id"] for x in rows}) == 1300
for task in TASKS:
    for split in ("dev", "test"):
        subset = [x for x in rows if x["task"] == task and x["split"] == split]
        assert len(subset) == 50
        checks = []
        for i, x in enumerate(subset):
            a = x["answers"]
            pred = ["", "\n".join(a).upper(), a[-1].swapcase(), "\t  " + " ".join(a) + "\n", "not in the answer"][i % 5]
            checks.append(dict(task=task, predicted_answer=pred, answer=a, ours=score(x, pred)))
            assert score(x, "") == 0 and score(x, " ".join(a)) == 1
            if task.startswith("niah"):
                assert all(s in x["context"] for s in a)
        assert calculate_metrics(pd.DataFrame(checks))[task]["string_match"] == round(sum(c["ours"] for c in checks) / 50 * 100, 2)
print("PASS")
PY
```

上述校验已通过。评分对照使用人工构造的续文，覆盖全部 26 个任务与划分组合，用于核验实现，不代表任何模型的实际表现。
