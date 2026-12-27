# 官方公开结果复算与预算边界

固定 [NVIDIA KVPress 榜单版本 e81fc403a](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark)。只检查 RULER 4096，压缩时看不到实际问题，完整缓存和两个相邻预算。表中模型名称取自原始配置。每个目录逐题核对问题、金标准别名、最大生成长度、任务、回答前缀和顺序，检查逐行压缩比，重新评分并核对 13 个分项。逐文件用官网下载列表中的 Git 对象或 LFS 标识核验，另存 SHA-256。

|原始模型|方法及上游目录|保留|记录数|上游宏均分|本地复算|最大分项绝对差 pp|
|---|---|---:|---:|---:|---:|---:|
|Qwen/Qwen3-8B|[no_press](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__no_press__0.00)|100.000%|6500|95.316|95.316|0.00333|
|Qwen/Qwen3-8B|[RestoreKV_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__RestoreKV_plus__0.94)|6.250%|6500|86.377|86.377|0.00333|
|Qwen/Qwen3-8B|[RestoreKV](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__RestoreKV__0.94)|6.250%|6500|81.928|81.928|0.00333|
|Qwen/Qwen3-8B|[kvgrad](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvgrad__0.94)|6.250%|6500|78.417|78.417|0.00333|
|Qwen/Qwen3-8B|[kvzip_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip_plus__0.94)|6.250%|6500|75.972|75.972|0.00000|
|Qwen/Qwen3-8B|[kvzip](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip__0.94)|6.250%|6500|58.815|58.815|0.00333|
|Qwen/Qwen3-8B|[kvgrad](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvgrad__0.97)|3.125%|6500|54.636|54.636|0.00333|
|Qwen/Qwen3-8B|[kvzip_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip_plus__0.97)|3.125%|6500|31.787|31.787|0.00333|
|Qwen/Qwen3-8B|[kvzip](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip__0.97)|3.125%|6500|19.850|19.850|0.00333|
|meta-llama/Llama-3.1-8B-Instruct|[no_press](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Llama-3.1-8B-Instruct__no_press__0.00)|100.000%|6500|95.690|95.690|0.00333|
|meta-llama/Llama-3.1-8B-Instruct|[RestoreKV_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Llama-3.1-8B-Instruct__RestoreKV_plus__0.94)|6.250%|6500|88.211|88.211|0.00333|
|meta-llama/Llama-3.1-8B-Instruct|[RestoreKV](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Llama-3.1-8B-Instruct__RestoreKV__0.94)|6.250%|6500|85.777|85.777|0.00000|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvgrad](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvgrad__0.94)|6.250%|6500|84.348|84.348|0.00333|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvzip](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvzip__0.94)|6.250%|6500|74.374|74.374|0.00333|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvzip_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvzip_plus__0.94)|6.250%|6500|74.162|74.162|0.00000|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvgrad](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvgrad__0.97)|3.125%|6500|58.790|58.790|0.00333|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvzip_plus](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvzip_plus__0.97)|3.125%|6500|35.685|35.685|0.00333|
|meta-llama/Meta-Llama-3.1-8B-Instruct|[kvzip](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/e81fc403a50302632134b2a350f0da8ab5bfa6f5/benchmark/ruler__4096__meta-llama--Meta-Llama-3.1-8B-Instruct__kvzip__0.97)|3.125%|6500|28.656|28.656|0.00333|

这些是官方既有预测的 CPU 复算，同一批 6,500 道题有多个方法和模型的输出。表中 6.25% 对应压缩 16 倍，3.125% 对应 32 倍。没有将两者插值成 20 倍的成绩。原始配置未完整给出当时所有环境和权重散列。[Meta-Llama-3.1-8B-Instruct 旧地址](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)目前跳转至 [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)。两种写法按同一模型家族汇总，保留配置原名。

## 限定到实验开发集的同题对照

每项 50 题，保留 6.25% 时用 RestoreKV+ 和其他四种压缩基线比较。差值区间为 5,000 次配对重抽样，每次都重新选择最强对手。全量公开分数只作外部参考，本地确认集上的对照在候选冻结、验证与数据检查后再展开。

### Qwen3-8B

RestoreKV+ 86.32，最强其他基线 RestoreKV 82.24，分差 +4.08 个百分点。分任务 95% 区间 [+1.85, +6.29]，区组区间 [+1.97, +6.11]。

### Meta-Llama-3.1-8B-Instruct

RestoreKV+ 88.98，最强其他基线 RestoreKV 85.77，分差 +3.21 个百分点。分任务 95% 区间 [+1.64, +4.65]，区组区间 [+1.34, +5.03]。
