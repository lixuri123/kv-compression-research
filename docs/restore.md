# RestoreKV+ 适配与核验

本项目使用 [RestoreKV 论文](https://arxiv.org/abs/2608.01247) 发布的 Plus 权重。基础选择器为 KVzip+，也可使用 Attic 做选择。只在完整文档缓存上执行一次带 LoRA 的恢复前向。生成问题答案、计算其他方法的分数或解码时均关闭 LoRA。

## 复现实验输入

| 项目 | 本地位置或版本 |
| --- | --- |
| [NVIDIA KVPress](https://github.com/NVIDIA/kvpress/tree/0c911702741198df6f5120efe9b4302b6969d849) | `third_party/kvpress`，0.5.5 |
| [作者原始代码](https://github.com/cvsp-lab/RestoreKV/tree/2dbcfa9bf6573014237baa5887cda9eff87653f2) | `third_party/RestoreKV`，仅供核查 |
| [Qwen3-8B Plus](https://huggingface.co/higokri/RestoreKV-Qwen3-8B_plus/tree/22261ed3b671b964e6a50c95fa0d46fe54779d17) | `third_party/restore_weights/Qwen3-8B` |
| [Llama-3.1-8B-Instruct Plus](https://huggingface.co/higokri/RestoreKV-Llama-3.1-8B-Instruct_plus/tree/2cf555ad7777e6a3e57382f4671f2a4f9c941f6a) | `third_party/restore_weights/Llama-3.1-8B-Instruct` |

下载使用直连 HF 镜像，关闭代理只作用于下载子进程。两组 safetensors 已对照同目录下仓库元数据的 SHA-256 和大小校验，配置及说明文件核验了 Git blob ID。下载后本地加载。权重卡片列出 CC BY-NC 4.0 许可。每套权重包括 8 个 4096 维恢复向量和秩为 8、缩放参数为 16 的 LoRA。原始代码目录自带的其他检查点不参与实验。

## 调用顺序

在本项目根目录把 `src` 放入 `PYTHONPATH`。模型由调用方先加载到目标设备，每个实例只执行一种基座的推理。下面的 `full_cache` 是包含聊天模板前缀和文档的 HF DynamicCache。应在获取问题之前完成恢复。

```python
import restore

handle = restore.prepare(model, model_name)
# 正常预填、选择器打分，并移除打分 hooks
n = full_cache.get_seq_length()
cache = restore.append(model, full_cache, handle)
assert cache is full_cache
assert cache.get_seq_length() == n + handle.num_restore_tokens
```

- `prepare` 可重复调用，要求模型未挂载其他适配器。本地的 `Meta-Llama-3.1-8B-Instruct` 对应标准的 Llama-3.1-8B-Instruct。
- `append` 每份缓存调用一次。接口要求无 padding、各层等长的完整缓存，禁止提前裁剪。异常也会关闭 LoRA。发生部分写入后应从原始预填结果重建缓存。不要为共享一个模型实例的多个请求并发切换适配器。
- 各恢复位置的 RoPE 索引为 `n..n+7`。后续提问从 `n+8` 开始，即使物理压缩已缩短存储。普通分支仍从 `n` 开始。
- 预算包含恢复位置。按本项目的 `round(n*r)` 口径，每层每头平均可保留 `round(n*r)-8` 个原位置，并且全部保留恢复位置。BF16 下每个缓存条目为 512 字节。Qwen3-8B 的 8 个恢复位置占 1,179,648 字节，Llama 占 1,048,576 字节。LoRA 和向量是模型侧常驻开销，另记。预填峰值、压缩后存储和恢复耗时需分开统计。

## 环境与校验

使用原有 Python 3.11.15、PyTorch 2.5.1+cu121、Transformers 4.57.6、PEFT 0.19.1。KVPress 声明需要 PEFT 0.20.0 以上。现有版本加载时会提醒跳过两个值为 null 的配置字段 `monteclora_config` 和 `velora_config`。实测两个基座所有 LoRA 权重与原始张量一致。仅将缺少的 fire 0.7.1、termcolor 3.4.0 和 cachetools 5.5.2 安装在 `third_party/restore_pkgs`，无需修改原环境。

在项目根目录运行离线 CPU 检查。

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH=src:third_party/kvpress:third_party/restore_pkgs \
  ../Tool-Cognition-Action/data/repro-env/bin/python tests/restore_check.py
```

`logs/restore_cpu.log` 记录了两个实际 8B 基座的 BF16 检查。Qwen 的 504 个和 Llama 的 448 个 LoRA 张量均与文件匹配，挂载后禁用时的预填 logits 保持不变。每个模型在 8 个初始 token 后追加 8 个位置，原前缀不变，各层 K、V 与 NVIDIA 的 `RestoreKVPress.append_restore_tokens` 逐元素相等，后续一步解码有效。该检查验证接口与数值，不衡量任务准确率或 GPU 速度。
