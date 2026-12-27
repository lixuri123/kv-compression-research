# NVIDIA KVPress 公开结果逐题核对

模型为 Qwen3-8B，RULER 4096 全量，13 项各 500 题，压缩阶段看不到最终问题。
表中保留比例根据配置文件读取。目录名末尾 0.94 是移除比例 0.9375 取两位小数。
逐题核对检查问题、答案别名、回答前缀、最大生成长度、任务及行顺序，重新计算字符串得分。全体 6,500 组标识唯一，分项误差不得超过报告保留两位小数的舍入误差。

|官方目录|保留比例|13 项均分|逐题复算|
|---|---:|---:|---:|
|[no_press__0.00](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__no_press__0.00)|100.00%|95.316|6500|
|[RestoreKV_plus__0.94](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__RestoreKV_plus__0.94)|6.25%|86.377|6500|
|[RestoreKV__0.94](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__RestoreKV__0.94)|6.25%|81.928|仅配置和指标|
|[kvgrad__0.94](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__kvgrad__0.94)|6.25%|78.417|6500|
|[kvzip_plus__0.94](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip_plus__0.94)|6.25%|75.972|仅配置和指标|
|[kvzip__0.94](https://huggingface.co/spaces/nvidia/kvpress-leaderboard/tree/main/benchmark/ruler__4096__Qwen--Qwen3-8B__kvzip__0.94)|6.25%|58.815|仅配置和指标|

原始配置、结果和文件散列存于 `third_party/leaderboard`。逐题结果不供压缩器或调参器访问。只有实际复算过的条目参加逐题配对。公开 6.25% 与文献 5% 及低比特字节预算分别报告。没有提交或改动公开榜单。
