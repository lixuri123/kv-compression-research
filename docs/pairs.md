# 等长键值关联实验

本实验检验增加同类记录后，模型是否更容易把另一个实体的数值填到目标实体上。它是独立构造的机制对照集，分数与 RULER 分开统计。实现见 [src/pairs.py](../src/pairs.py)。

## 设计

每个基础区组有固定的实体、数值、文档布局和干扰项加入顺序。实体写成 K 加三位数字，数值从 100000 到 999999 无放回抽取。每组生成 128 个不同实体和 128 个不同数值。相同区组在 Qwen3-8B 和 Meta-Llama-3.1-8B-Instruct 上使用相同的映射、目标位置、干扰顺序和问题。组间独立抽样，允许不同组偶然使用相同实体或数值。

| 设置 | 取值 |
|---|---|
| 区组 | 0–15 开发，16–31 确认，每组的两套随机种子为 721003 + 组号和 818010 + 组号 |
| 记录总数 | 1、4、16、32、64、128，每档在上档基础上用记录替换等长中性句 |
| 条件 | 1 条时仅用第一个实体和原始映射，其余各档有原始与交换两个版本，每个版本分别询问两把键 |
| 规模 | 每组 1 + 5 × 2 × 2 = 21 条，每模型每个划分 336 条，共 672 条 |
| 生成 | 回答起始提示固定为 `The code is`，最多新增 12 个 token |

两个候选实体都在同一正文中。交换条件只在两个位置互换相应六位数。针对同一正文的两个问题从同一份未见问题的缓存独立分叉，第一个问题和回答不能进入第二次推理。分析时按区组配对，同一个区组内的多个问题、密度、数值交换不能算成独立样本。单记录档只作为低负载参考，单独比较 4–128 档才能保持双目标设计。

## 位置和分词

正文有 40 个 token 的导语和 169 个长度为 24 的槽位，总计 4096 个 token。正文自然分词，无填充 ID 或人工拼接。两个目标分布在正文两侧，一处从 12–72 号槽位均匀抽取，另一处放在其镜像位置。奇数组交换两处的实体顺序，平衡每个划分中首个目标靠前或靠后的频率。每个目标的前一槽位始终放中性句，该位置不会被换成干扰记录。

每个槽位的第一行是记录或完全等长的中性句，第二行始终是中性句。两种分词器的数字分词不同，对应的中性句长度也不同。每个模型内各条件正文长度、目标位置和问题长度一致。跨模型比较时应同时报告实际记录跨度。

| 模型 | 实体跨度 | 六位数跨度 | 完整记录与中性对照跨度 |
|---|---:|---:|---:|
| Qwen3-8B | 4 | 6 | 15 |
| Meta-Llama-3.1-8B-Instruct | 2 | 2 | 9 |

`spans` 使用正文 token 的左闭右开坐标。实体包含前导空格，数值跨度只含数字，记录包含末尾句号和换行。对话模板的前缀长度在实验端另加一次。等长中性对照 `sham` 取目标前一槽位第一行，和目标记录起点相隔 24 个 token。它不会直接读取后面的目标记录。每行都核对四种跨度的原文与 token。

## 评分与解释限制

`judge` 提取生成续文中首个未与其他数字相连的六位数，只给正确值 1 分。后续列举正确值不补分。

| 分类 | 含义 |
|---|---|
| `correct` | 目标值 |
| `other_target` | 同组另一个候选目标值。单记录档不存在这种错误 |
| `distractor` | 正文中的其他有效数值 |
| `novel` | 不在正文的六位数，或无法提取六位数。后者包含格式失败 |

随着记录数增加，干扰值数量也增加。比较时应同时看对侧目标与全部干扰错误，并检查交换后错误是否随值移动。若错误仅因缺失数字或格式变化产生，不能推断模型键值绑定失败。即使整条记录补回有效，也需核对各组实际补回的 token 数、被替换的 token 与不同头上的覆盖率。整记录和中性对照的候选跨度等长，实际换入数量可能因原有保留不同而不同。

## 已核对内容

两种本地分词器各 672 条均通过检查。检查包括正文解码还原、每档记录数、目标位置、交换条件仅数值变化、组内问题长度、跨模型映射一致、四种错误分类与超长数字拒绝。可从项目根目录复查生成和跨度。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../Tool-Cognition-Action/data/repro-env/bin/python - <<'PY'
from transformers import AutoTokenizer
from pairs import rows, judge

for path in ("../Tool-Cognition-Action/data/models/Qwen3-8B",
             "../kv-fact-relay/data/models/Meta-Llama-3.1-8B-Instruct"):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    examples = list(rows(tok))
    assert len(examples) == len({x["id"] for x in examples}) == 672
    for x in examples:
        assert len(x["doc_ids"]) == 4096
        assert tok.decode(x["doc_ids"], clean_up_tokenization_spaces=False) == x["context"]
        assert judge(x, x["answers"][0]) == (1.0, "correct")
        assert judge(x, "") == (0.0, "novel")
        if x["density"] > 1:
            assert judge(x, x["opposite"]) == (0.0, "other_target")
            assert judge(x, x["all_values"][2]) == (0.0, "distractor")
    print(path, len(examples))
PY
```
