# Attic-KV 的重构输入

实现参考 [Attic-KV v2 第 4.3 节与附录 A、B](https://arxiv.org/html/2610.12133v2)。这是按照论文方法独立实现的版本。自问答指令使用等义英文改写，保留六组原文摘录问答、两行 Q/A 格式和双换行。该差异可能影响生成内容和复现实验数值。

1. `src/attic.py` 中的 `qa_prompt(tok, suffix_ids)` 接在文档末尾，包含进入 assistant 的模板后缀。模型对每份文档只生成一次，贪心解码，最多 256 个新 token。真实问题和答案不可用。用 `qa_replay(tok, qa_ids)` 将附录 A 的单行标题接到生成结果之前，不重新编码生成结果。
2. `rehearsals(tok, doc, kv, prefix_len, ratios)` 的 `doc` 不含模板前缀，`kv` 为单文档预填得到的逐层 K/V 元组，包含模板前缀。K 取已经过 RoPE 的缓存。对每层每头将文档各位置的 K 单独归一化、求全篇均值，然后取每个位置与该均值的余弦相似度的负数，跨层和 KV 头平均。前缀不参与平均，计算用 FP32。
3. 文档按 4096 个 token 不重叠切块。每块取前 `floor(r*块长)` 个高分位置作为锚点。同分时优先较早位置。按单个 token 解码结果中的英文句号、叹号、问号或换行断句，分隔符计入当前句，块尾结束残句。多枚锚点在同一句时，该句长度只计一次。
4. 设所有命中句子的总长度为 m。取全块得分最高的 m 个位置，按原始顺序拼成探针。即使它们落在未命中的句子里也照取。返回 `{r: [(start, end, probe_ids), ...]}`。坐标从缓存开头算，包含前缀偏移，左闭右开。探针无额外前缀。尾块若无锚点，跳过空探针的模型前向，但仍对该块做 QA 重构。
5. 选择器对每块的上述探针和全篇共享 QA 分别计算 KVzip+ 得分，逐条取最大值。若与 RestoreKV+ 合用，保持锚点比例 r，最终预算扣除 8 个恢复位置。

## CPU 校验

在项目根目录执行下列命令。第一条校验两套真实 tokenizer、NVIDIA KeyDiff 分数、前缀偏移、尾块和句长决定 top-m。第二条校验独立的批量 KVgrad 评分模块。

```bash
for test in attic_check fast_grad_check; do
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH=src:third_party/kvpress:third_party/restore_pkgs \
    ../Tool-Cognition-Action/data/repro-env/bin/python "tests/${test}.py"
done
```

结果见 `logs/attic_cpu.log` 和 `logs/fast_grad_cpu.log`。CPU 随机小型 Qwen3、Llama 共 16 种组合均通过。批量 KVgrad 的 BF16 评分与原实现逐项一致，FP32 最大绝对差约 2.33e-10。这是评分单元检查，无法据此推断实际 8B 的 GPU 耗时、显存或排序差异。

## 批量 KVgrad

`src/fast_grad.py` 提供 `kvgrad(model, tok, ids, kv, prefix, suffix, batch_size=4)`，返回形状为 `[层数, KV头数, 上下文长度]` 的原位置得分。使用本地固定版本 KVPress 的内部接口，按 256 个文档 token 划分。只有连续、等长、前置保留位置数一致的探针可以并行。各行用相同文档的只读 KV，目标为各行独立损失之和。首块或短尾因提示词或块长不同会单独评分。批处理复用预填结果，反向传播仍要保存多行中间张量，峰值内存可能增加。实验记录中应区分普通与批量实现。
