# KV 缓存压缩实验

本项目检验压缩预算相同时，哪些类型的检索问题会先出错，以及强制保留实体、数值或完整记录能否挽回这些错误。所有运行入口先切换到本目录。数据、结果、下载的适配器、临时缓存和日志均在本目录内。复用已有 Python 环境和两套本地模型，路径见下文。

## 查看进度

[固定字节预算下，精度会改变删除顺序吗](docs/allocation_focus.md) · [1,533 条生成的整篇档位上限复算](results/allocation_ceiling/summary.json)（2026-12-29）

[哪些文档值得多做一次 KV 重放](docs/replay_choice.md) · [分任务对照](results/replay_choice/by_task.csv) · [容量与时间上限](results/replay_choice/cost.json)

[免重放压缩查新与立项判断](docs/replay_novelty.md) · [六问成本复算](src/replay_value.py)（2026-12-29）

[什么时候值得压缩一份待复用的文档](docs/usage.md) · [六问计时与回答](results/usage/timing.md) · [同题质量](results/usage/quality.md) · [本地文件读取](results/usage/reload.md) · [原有 GPU 记录复核](results/usage/legacy_gpu.md)

[阶段评估、研究目标与下一次验证建议](docs/research_checkpoint.md)（2026-12-29）

[同一份 128× 缓存上的注意力干预](docs/frequency_attention_findings.md) · [逐题查看](docs/frequency_attention_view.html) · [设计与复现](docs/frequency_attention.md)

[词频实验结论](docs/frequency_findings.md) · [逐题查看模型回答](docs/frequency_view.html) · [实验设计与复现](docs/frequency.md)（2026-12-29，已完成）

[压缩失分、四个方向的局限与验证方案](docs/failure_analysis.md)（旧队列暂停中）

[压缩方案研究价值复评](docs/research_value.md) · [旧样本同题复算](results/value_review/old.md)

[最新核验总表](results/PROGRESS.md) · [按时间记录的结论与待验证问题](docs/RESEARCH_LOG.md)

[Qwen 与 Llama 的官方预测复核](docs/public_matrix.md) · [开发集跨预算检查](results/gate_transfer.md)

[公开预测中出现的生成重复](results/public_errors.md) · [固定选位的干预协议](docs/repetition.md) · [逐题诊断](results/repetition/report.md)

[CPU 独立复算方案](docs/precision.md) · [同位置精度分配结果](results/precision_cpu/report.md)

[两种模型的 20 倍和 32 倍压缩](docs/cpu_replay.md) · [是否可省去完整重放](results/cpu_replay/report.md)

[Qwen 同一词频题的交叉替换](results/fwe_cross/report.md)

[64 倍压力测试设计](docs/stress.md) · [K 与 V 的等字节分配](results/stress/report.md)

[新增 39 题的固定协议](docs/replication.md) · [按完整区组的配对复核](results/replication/report.md)

[同题的外部预测比较](results/replication/public.md)

[固定位置与 128 倍压缩](docs/anchors.md) · [等字节控制与结果](results/anchors/report.md)

[三组复验与球面量化对照](docs/anchor_repeat.md) · [固定位置与覆盖分解](results/anchor_repeat/report.md)

[低于两位的压缩与位置分配](docs/breadth.md) · [等预算结果](results/breadth/report.md)

[四组新开发题上的压缩和真实误差](docs/expand_cpu.md) · [新开发题复核](results/expand_cpu/report.md)

[逐词、前 k 个候选与键值绑定检查](results/strict/report.md)

[新增位置找回了什么](results/support_gain/report.md)

[新增位置的配对干预](docs/relay_cpu.md) · [轨迹结果](results/relay_cpu/report.md)

[初读与重放的概率差重排](docs/copy_cpu.md) · [初筛结论与 UUID 干预](docs/copy_findings.md) · [重排结果](results/copy_cpu/report.md)

[从压缩码直接推理](docs/direct.md) · [模型输出核验和单层读取时间](results/direct/report.md)

[全层单步读取计时](results/direct/speed.md) · [同一压缩流的向量化读取](results/direct/lanes.md)

[相同位置下的解码干预](docs/cpu_mass.md) · [独立 CPU 对照](results/cpu_mass/report.md)

[用重放查询拟合 Key 与原版组均值对照](docs/replay_fit.md) · [等字节对照和敏感性](results/replay_fit/report.md)

[重放误差能否迁移到实际问题](results/replay_fit/mechanism.md)

[重放覆盖分析](results/replay_disagreement.md) · [交并比选择假设](docs/overlap.md) · [开发集路由复核](results/gate.md)

[开发集同题进展](results/interim.md) · [候选对照筛查](results/shortlist.md) · [验证流程](docs/validation.md) · [独立计时](results/profile/Qwen3-8B/report.md) · [多次提问的成本估算](results/profile/Qwen3-8B/reuse.md)

[研究日志](docs/RESEARCH_LOG.md) · [比较与判定规则](docs/comparison.md) · [公开基线核验](docs/public.md) · [小样本复核](results/round2/report.md) · [等字节方案](docs/compact.md) · [等字节结果](results/compact/report.md)

[恢复机制对照](docs/factorial.md) · [分支结果](results/factor/report.md)。调度文件的 `extra` 单列新增 GPU 开发实验的实测记录。主队列完成标记还要求已登记的扩大实验和重复干预通过核验。各小面板需分别查验子目录的 `status.json`，独立 CPU 实验单列于 `results/precision_cpu/audit.json`。

[同题进展](results/interim.md) · [局部干预](results/local/audit.json) · [四因素分解](results/local/parts_audit.json) · [细分](results/local/detail_audit.json) · [分隔位置假设](docs/boundary.md) · [对照结果](results/boundary/report.md)

[配对筛查](results/shortlist.md) 只对每个面板 13 个子任务齐全的区组计分。多项方法共同使用的发现案例属于 327 区组。对照单列剔除该区组后的平均差。

[调度状态](results/status.json) · [实验报告](results/report.md) · [目标保留分析](results/needle.md) · [运行记录](logs/supervisor.log) · [落盘核验](results/audit.json)

`bash run_all.sh --status` 显示按已提交分片统计的进度。调度器约每 15 秒检查一次，状态文件中的 `running` 指正在执行的子进程。`waiting_for_idle_gpu` 表示正在等待空卡。汇总报告定期刷新，可能落后于进度。仅当 `results/COMPLETE` 出现且核验通过，才算原始计划完成。后台 screen 会话名前缀为 `kvcr_queue`，关闭客户端后仍可继续。主机重启、进程被关闭或连续出错时需要从断点重启。

## 实验规模

| 项目 | 模型 | 设计 | 生成记录 |
|---|---|---|---:|
| RULER 开发 | Qwen3-8B | 13 项各 50 篇，Full 和 8 种方法在 3%、5%、10%、20% 四档 | 21,450 |
| 键值绑定诊断 | Qwen3-8B 与 Llama-3.1-8B-Instruct | 每模型 352 份正文，672 个问题，每问题 19 个分支 | 25,536 |
| RULER 独立确认 | 两个模型 | 13 项各 50 篇，5% 保留，Full 和 8 种方法 | 11,700 |
| 单方法性能 | Qwen3-8B | 每个开发任务选 1 篇，9 个方法独立串行计时 | 另计 117 次 |

共 58,686 条生成记录，同一输入的多个分支共享正文。统计以题目或独立区组为单位。RULER 的 4,096 是源配置名称，保留完整文本，实际长度因分词器而变。两模型均使用本地 BF16 权重，压缩只读取模板前缀与正文。真实问题在选择完成后输入。

- 基线包含 Full、Random、StreamingLLM 式首部与尾部保留、SnapKV、KVzip+、KVgrad、RestoreKV+、Attic-KV 和 RestoreKV+ 与 Attic-KV 的组合。SnapKV 只读正文尾部。KVgrad 使用原始逐块评分，候选加速实现的真实 8B 选位重合率未过 99% 门槛。Attic-KV 为论文独立实现，自问答指令经过改写。
- 同一文档按四舍五入后的每头位置数乘层数和 KV 头数分配总预算。恢复方法的 8 个位置包括在预算内。统计字节数只含保留的 BF16 K、V。实际显存还包含模型、索引、临时工作区和为后续解码预留的空间。
- 诊断在 5% 预算下比较原选择、补实体、补数值、补整条和补等长无关句。后四种使用已知目标位置，属于实验干预，不能作为可部署方法排名。同一问题内比较增益和损失，同时核查[实际换入量](results/swaps.csv)。候选解释需要在独立组和第二模型上验证。
- RULER 看 13 个任务的宏平均和分任务配对差异。诊断看 Full 正确时的错误来源、交换后跟随情况和整条相对无关句的配对差异。报告给出分层或按组 bootstrap 区间，不将多个分支当独立样本。单个区组不用于下结论。
- 主实验解码合批，主日志的耗时不能作为单方法延迟排名。性能测量固定同一张卡，记录预填、压缩、打包、首 token、解码和峰值显存。结果在首次串行测量后写入 `results/profile/Qwen3-8B/`。

## 文件位置

| 目录 | 内容 |
|---|---|
| `config/` | [软件版本](config/environment.json) 和运行环境 |
| `src/`、`tests/` | 实验程序、调度、离线统计和核验用例 |
| `data/` | [RULER 样本与评分细节](docs/ruler.md)，[可控配对样本](docs/pairs.md)按分词器生成 |
| `third_party/` | 固定版本 KVPress、[RestoreKV+](docs/restore.md) 代码和权重、原始数据，[Attic-KV 复现差异](docs/attic.md) |
| `results/raw/`、`results/masks/` | 每份正文的生成记录和逐层逐头保留掩码 |
| `results/error/`、`logs/` | 异常、调度、各卡日志和正确性核对 |

## 本机运行

Python 取自 `../Tool-Cognition-Action/data/repro-env/`。基础模型只读复用 `../Tool-Cognition-Action/data/models/Qwen3-8B` 和 `../kv-fact-relay/data/models/Meta-Llama-3.1-8B-Instruct`。主流程离线运行，无需改系统代理。

仅在没有其他调度器运行时，使用下列命令从现有结果恢复。调度器最多同时使用两张空闲卡，先查 4、3 号，检测到新共享进程时释放 GPU。单独运行 `bash run_all.sh` 默认只检查 4、3 号卡。新建 `PAUSE` 可以请求在分片边界暂停。恢复前需移走该标记。正常续跑不覆盖已完成的分片。

```bash
cd /data_sdd/lekang/training/kv-compression-research
screen -dmS kvcr_queue bash -c 'exec bash run_all.sh --devices 4 3 1 5 6 7 2 0 >> logs/supervisor.log 2>&1'
```

仅刷新报告可使用 `bash run_all.sh --report`。这项操作不启动 GPU 训练或推理。

