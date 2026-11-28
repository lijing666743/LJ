# 多 UAV 协同卸载与任务调度

<!-- experiment-front-door-20261123 -->
**研究问题**　在无线链路、任务队列和算力不断变化的多 UAV 移动边缘计算系统中，怎样联合安排任务去向、传输与计算，使更多任务在截止期内完成，同时控制能耗和时延？CFC-QMIX 的开发实验比较了共享单路径、独立双路径、交叉残差，以及共享图编码后的时序分工和服务裕量更新门。

## 当前进度（2026-11-28）

现行 4 UAV 系统模型、既有 C/D 算法和已登记的正式训练批次均已验收。项目处于结果分析、论文方法确定和下一阶段实验准备。沿用 11 月 27 日批次索引的口径，纳入 B 场景 seed42 的简化最早截止时间优先（EDF）规则训练后，累计 **26 次 40k 正式训练、1,040,000 个环境步**，现存 **25 次**训练的正式档案。[训练盘点与计数依据](sections/5_results_template.md#formal-training-inventory)

- **结构对照**　常规 B 下 D-Shared 在 seed42 的共同开发场景中完成率最高。联合压力 LW 下，共享图编码双 GRU 相对 D-Shared 的差值较小，场景配对区间跨零。[B 结构对照](sections/5_results_template.md#b-development-comparison) · [LW 四模型对照](sections/5_results_template.md#lw-four-model-results)
- **CPU 选队**　旧 D-Shared 权重加简化 EDF，在新 B 和新 LW 开发场景中均提高了三个训练 seed 各自的按时完成率。两组共同完成任务的时延增加。[查表覆盖消融](sections/5_results_template.md#cpu-edf-coverage-ablation)
- **简化 EDF 重训**　B 场景 seed42 的 40k 训练和三组冻结评估已完成。旧权重直接加规则的按时完成率为 75.16%，新训权重加同一规则为 74.23%，配对区间跨零。当前保留旧权重加规则作为开发对照，暂缓补训 seed43、44。[重训后的三组评估](sections/5_results_template.md#b-shared-edf-training-evaluation-seed42)

论文主方法、系统规模及最终测试协议待确认。下一阶段尚未启动，独立最终测试待方法、超参数和选模规则冻结后开展。现有 B、LW 复核属于开发证据。[讨论与局限](sections/6_discussion_limitations_template.md) · [阶段性结论](sections/7_conclusion.md)

<details>
<summary>近期批次记录</summary>

**B 场景 CPU 选队对照（2026-11-27）**　原 D 与 D-Shared 完成三训练 seed 的原策略、跨队列 EDF、LLF 和服务收益改选冻结对照。服务收益改选在两种结构上均取得最高的开发场景按时完成率，相对 EDF 的配对区间跨零。[冻结对照结果](sections/5_results_template.md#b-cpu-queue-rules)

**B 场景同条件 EDF（2026-11-27）**　在相同改选资格下，同条件 EDF 在原 D 和 D-Shared 的三个训练 seed 上均比服务收益评分多完成任务。当前优先复核同条件 EDF，暂缓服务收益评分重训。[冻结对照与训练判断](sections/5_results_template.md#b-cpu-matched-edf)

**同条件 EDF 的新 B 场景复核（2026-11-27）**　D-Shared 的三个训练 seed 合计多按时完成 229 个任务，完成率提高 3.20 个百分点。共同完成任务平均时延增加 21.91 ms。[冻结验证结果](sections/5_results_template.md#b-cpu-matched-edf-fresh-validation)

**同条件 EDF 的新 LW 场景复核（2026-11-27）**　沿用 B 训练 D-Shared 的三个检查点，按时完成率提高 2.86 个百分点，多完成 310 个任务。共同完成任务平均时延增加 35.54 ms。[冻结验证结果](sections/5_results_template.md#lw-cpu-matched-edf-fresh-validation)

**同条件 EDF 查表消融（2026-11-27）**　简化版在新 B 和新 LW 的 120 个冻结配对中，与完整版的动作轨迹和评估指标逐回合一致。建议首轮训练采用简化版，下一步是配置准备和训练入口验收。[消融结果](sections/5_results_template.md#cpu-edf-coverage-ablation)

**简化 EDF 训练准备（2026-11-27）**　B 场景 seed42 的 40k 配置在正式训练启动前通过工程验收。500 时隙内核对了 89 次 CPU 改选与经验回放动作，参数更新为零，CUDA 和批次输出路径已核验。[训练配置](logs/b_shared_edf_seed42_40k_20261127_config.json) · [工程验收](logs/b_shared_edf_seed42_40k_20261127_preflight.json)

**简化 EDF 正式训练（2026-11-27）**　B 场景 seed42 的 40k 批次已按本次授权启动，首个正式回合已完成。[启动记录](logs/b_shared_edf_seed42_40k_20261127_started.json) · [训练日志](logs/b_shared_edf_seed42_40k_20261127_training_retry1.log)

**简化 EDF 训练完成（2026-11-28）**　B 场景 seed42 完成 40,000 步、80 个回合和 1,249 次优化器更新。最终检查点的校验值、配置身份和内部计数已核验，供同日三组配对冻结评估使用。[训练完成记录](logs/b_shared_edf_seed42_40k_20261127_completed.json) · [训练记录](sections/5_results_template.md#b-shared-edf-training-seed42)

**简化 EDF 重训冻结评估（2026-11-28）**　B 场景 seed42 三组对照已完成。旧权重直接加简化 EDF 的按时完成率为 75.16%，新训权重加规则为 74.23%，配对区间跨零。当前优先保留旧权重加规则作为对照，暂缓补训 seed43、44。[三组评估](sections/5_results_template.md#b-shared-edf-training-evaluation-seed42)

**LW 四模型验收（2026-11-27 索引）**　LW 下原 D 和两种双 GRU 候选的训练记录已纳入批次索引。四模型配对评估已完成，结果适用于 seed42 的开发场景。[实验批次索引](logs/experiment_batches.json) · [四模型结果](sections/5_results_template.md#lw-four-model-results)

**LW 时序记忆诊断（2026-11-24）**　两种模型的 Route、TX 和 CPU 决策均对清空历史记忆有响应。回放同时提供了服务裕量的输入覆盖证据。[诊断协议](sections/4_experimental_protocol.md#lw-replay-protocol) · [诊断结果](sections/5_results_template.md#lw-memory-results)

**LW 首轮结构对照（2026-11-25）**　共享图编码双 GRU 的按时完成率为 57.56%，相对 D-Shared 的差值为 +0.22 个百分点，配对区间跨零。[首轮结果](sections/5_results_template.md#lw-dual-gru-round1) · [训练验收](logs/lw_dual_gru_campaign_20261125/dual_gru_training.json)

**LW 服务裕量更新门（2026-11-26）**　服务裕量版按时完成率为 57.34%，与 D-Shared 持平，比无门控双 GRU 低 0.22 个百分点。两轮均为 seed42 的开发证据。[更新门定义](sections/3_methods.md#route-service-margin-gate) · [四模型结果](sections/5_results_template.md#lw-four-model-results) · [运行记录](logs/lw_dual_gru_campaign_20261125/progress.jsonl)

**常规 B 结构对照**　无门控共享图编码双 GRU 已完成 seed42、40k 从零训练和 20 个共同开发场景冻结评估。按时完成率为 70.00%，较 D-Shared -5.18 个百分点。五个对照的既有检查点与逐场景记录已完成核对。[后台运行记录](logs/b_shared_graph_dual_gru_seed42_40k_20261126_agent_retry1.launch.json) D-Gated 已退役，专属产物已清理。[启动配置](logs/config_b_shared_graph_dual_gru_seed42_40k_20261126.json) · [预检与配对计划](logs/b_shared_graph_dual_gru_seed42_40k_20261126_preflight.json) · [B 场景性能对照](sections/5_results_template.md#b-development-comparison)

**B 与 LW 交叉冻结**　四套 seed42、40k 权重已在同一组 10 个开发场景上完成交叉对照，共新增 40 个冻结回合、复用 40 个。B 训练的 D-Shared 在两种评估条件下完成率点估计均最高。[交叉冻结结果](sections/5_results_template.md#b-lw-dual-gru-cross)

**Route Event-Q 候选筛查**　双路径单向固定残差 D-Fixed 的权重 0.75 已完成隔离配置与预检。扩展只读筛查交叉比较 D-Fixed、D-Shared 及两套已保存回放，共 48 个模型–片段对照。两种结构的平均代理变化均随回放来源变号，暂未达到启动匹配重训的条件。正式结构对照需要同权重的配对组。[候选预检](logs/ablations/d-fixed-event-weight/v1/runtime/manifest.json) · [回放筛查验收](logs/diagnostics/route-event-weight-replay-screen-20261123/validation.json)

</details>

## 任务与评价口径

| 项目 | 当前开发实验的设定 |
| --- | --- |
| 系统 | 在 4 UAV 仿真中研究单跳 U2U 协同卸载。任务绑定一个目的节点，传输和计算服务经过各自的跨时隙队列 |
| 决策 | Route 选择任务去向，其他动作参与无线发送与 CPU 服务。策略利用局部观测和历史信息生成动作提案，执行器解析资源冲突 |
| 任务结果 | 每个生成任务计入按时完成、过期或截断三类之一。这三项比率统一以生成任务数为分母 |
| 能耗与时延 | 单位完成能耗为总 TX 与 CPU 能耗除以完成数。完成任务加权时延按各场景的完成数汇总 |
| 评估范围 | 共同开发场景及先后登记的 B、LW 新场景均用于开发比较。最终方法、训练 seed 范围和独立测试协议待确认 |

系统假设、动作接口及冻结协议见[系统模型](sections/2_system_model.md)、[方法](sections/3_methods.md)和[实验协议](sections/4_experimental_protocol.md)。后续开发批次的具体预算、训练 seed 和场景以各批次保存的配置为准。

## 方法对照

| 方法 | 结构或作用 |
| --- | --- |
| C（CA-GAT-MAPPO） | 学习型基线，与 D 一起提供 seed42、43、44 的 40k 对照 |
| D（CFC-QMIX） | Main 与 Route 各自使用图编码和 GRU，作为残差改造的原始双路径基线 |
| D-Shared | Main 与 Route 共用图编码和时序表示，作为共享单路径对照 |
| D-Fixed | 在 Route GRU 输入前加入 Main 图特征的投影，融合权重固定为 0.1 |
| D-BiFixed | 在两条 GRU 输入前各加入一路固定残差。两条连接使用融合前的空间特征，各自的 GRU 状态保持独立 |
| 共享图编码双 GRU | 共用空间图编码，Main 和 Route 分别维护 GRU 状态 |
| 服务裕量感知双 GRU | 在共享图编码双 GRU 上，用可见候选目的地的服务裕量调节 Route 更新门 |

单向和双向残差连接都在供体特征处阻断跨路径梯度。Event-Q、TX-Pair 和责任 TD 的消融有独立批次。辅助监督的结果按配置与训练 seed 追溯。

## 已验收的实验与数据

<details>
<summary>历次训练、冻结评估与诊断索引</summary>

| 批次 | 已完成的内容 | 数据与验收 |
| --- | --- | --- |
| C 与 D 基线 | seed42、43、44 的 40k 训练及基线对照。旧五场景和后来的共同开发场景分别保存 | [原始记录](logs/c_d_baselines_original_records.jsonl) · [逐场景比较](logs/baselines_20scenes_per_scene.csv) |
| 原 D 与 D-Shared | 三个训练 seed 的同场景对照 | [逐场景配对数据](logs/baselines_shared_vs_d_3seeds_scenes.csv) · [验收](logs/baselines_shared_vs_d_3seeds_validation.json) |
| 辅助机制消融 | Event-Q、TX-Pair 和责任 TD 对照。责任 TD 开启、关闭及均分保留两个训练 seed 的结果。Route 编码器学习率对照已退役 | [消融原始记录](logs/auxiliary_ablations_original_records.jsonl) · [责任 TD 逐场景数据](logs/credit_3variants_2seeds_scenes.csv) |
| 单向与双向残差 | D-Fixed、D-Gated、D-BiFixed 均完成 seed42、40k 训练。D-Gated 的共用历史结果仍随原批次保存。两轮均使用 2026103100–2026103119 的 20 个共同开发场景，重合的基线按原检查点复用 | [单向逐场景数据](logs/residual_unidirectional_scenes.csv) · [双向逐场景数据](logs/residual_bidirectional_scenes.csv) · [D-Gated 清理记录](logs/.repro/metadata/cleanup/20261126_d_gated_data_retirement.json) |
| 双路径双向固定残差的反向系数诊断 | D-BiFixed 的 seed42、40k 检查点已通过三档、60 回合冻结诊断。推理时关闭反向残差的完成率点估计最高，配对区间包含零 | [冻结诊断结果](sections/5_results_template.md#双路径双向固定残差的反向系数诊断) · [验收](logs/ablations/d-bifixed/v1/reverse-coefficient-20261123/validation.json) |
| 双路径双向固定残差的正反向系数对照 | 新增 60 个冻结回合，复用 20 个关闭档回合。两种正向系数下，开启 0.025 的反向残差均少完成 5 个任务。两档双向开启组合的完成率点估计均低于 D-Fixed 和 D-Shared | [系数对照结果](sections/5_results_template.md#双路径双向固定残差的正反向系数对照) · [验收](logs/ablations/d-bifixed/v1/coefficient-grid-20261123/validation.json) |
| 双路径单向固定残差的系数筛查 | D-Fixed 的 0.05 和 0.15 两档新增 40 个冻结回合，复用 0.10 档。0.15 与 0.10 的按时完成数持平，0.05 少完成 1 个。三档的完成率点估计均低于 D-Shared | [筛查结果](sections/5_results_template.md#双路径单向固定残差的系数筛查) · [验收](logs/ablations/d-main-to-route/fixed/seed42/coefficient-screen-20261123/validation.json) |
| 35 维物理关系投影的同权重筛查 | 40 个新冻结回合。投影减半后，双路径单向固定残差 D-Fixed 和单路径共享 D-Shared 分别少按时完成 50 个和 53 个任务，两者的差距变化区间包含零 | [筛查结果](sections/5_results_template.md#35-维物理关系投影的同权重筛查) · [验收](logs/ablations/physical-relation-projection/20261123/validation.json) |
| 4 UAV 冻结筛查 | 四种条件下分别配对 D-Shared、D、D-Fixed。每种条件使用 10 个场景，共 120 个冻结回合 | [逐场景数据](logs/complexity_frozen_scenes.csv) · [配对验收](logs/complexity_frozen_validation.json) |
| LW 从零重训 | D-Shared 与独立双路径原 D 的 seed42、40k 均已通过验收，各完成 80 回合、1,249 次优化器更新。两模型已完成 LW 配对评估 | [协议](logs/config_lw_seed42_campaign_protocol.json) · [D-Shared 训练数据](logs/lw_shared_seed42_training.csv) · [D-Shared 验收](logs/lw_shared_seed42_40k_validation.json) · [原 D 配置核对](logs/lw_d_seed42_40k_direct_20261123_preflight.json) · [原 D 训练日志](logs/complexity/cfc-qmix/lw-seed42-v1/d-direct-20261123/foreground.stdout.log) · [原 D 验收](logs/lw_d_seed42_40k_direct_20261123_validation.json) · [早期暂停记录](logs/complexity/cfc-qmix/lw-seed42-v1/d/8k/user_hold.json) |
| LW 重训后的配对冻结评估 | 10 个配对开发场景中，D-Shared 和原 D 的按时完成率分别为 57.34% 和 55.72%，配对差值区间跨零 | [结果](sections/5_results_template.md#lw-从零训练) · [评估验收](logs/complexity/cfc-qmix/lw-seed42-v1/d-vs-d-shared-lw-20261124/validation.json) |
| LW 双 GRU 两轮对照 | 两种候选各完成独立 40k 训练，四模型在同一组 10 个 LW 开发场景冻结评估 | [实验协议](sections/4_experimental_protocol.md#lw-development-protocol) · [逐场景数据](logs/lw_dual_gru_campaign_20261125/round2_scenes.csv) · [配对验收](logs/lw_dual_gru_campaign_20261125/round2_comparison.json) |
| 简化 EDF 首轮训练 | B 场景 seed42 的独立 40k 训练及同场景三组冻结评估 | [训练验收](logs/b_shared_edf_seed42_40k_20261127_completed.json) · [评估验收](logs/b_shared_edf_training_validation_seed42_20261128_summary.json) |

</details>

复杂度筛查从同一个 4 UAV 基准出发。B 沿用基准配置，L 将任务到达概率设为基准的 1.5 倍，W 将阴影相关距离设为 10 m，LW 同时采用 L 和 W 的设置。每个条件内，三个模型使用配对的任务生成与外生轨迹。各批次的训练记录、逐回合结果和配置按[实验索引](logs/experiment_batches.json)定位。

## 当前证据与待完成工作

| 问题 | 已有证据与适用范围 |
| --- | --- |
| 残差连接的收益 | seed42 的 20 个开发场景中，D-Fixed 的按时完成率为 74.38%，比原 D 的 72.02% 高 2.36 个百分点。D-Shared 的点估计为 75.18%，在这组场景中最高 |
| 双向连接的影响 | D-BiFixed 的完成率为 73.54%，比单向固定版低 0.84 个百分点，已完成任务的加权时延低 9.90 ms。反向系数和关系投影已做冻结诊断，训练层面的独立贡献仍待匹配消融 |
| 排序能否推广到其他训练 seed | 原 D 与 D-Shared 在 seed42、43、44 的对照中出现完成率排序变化。残差模型目前使用 seed42 的对照结果 |
| 双 GRU 的收益是否依赖场景 | seed42 的双 GRU 相对 D-Shared 在常规 B 低 5.18 个百分点，在 LW 高 0.22 个百分点。LW 的配对区间跨零，训练与评估条件的作用待区分 |
| 服务裕量门有无增益 | 相对无门控双 GRU，按时完成率差为 −0.22 个百分点，短截止预算组少完成 10 个。两轮结果均只覆盖 LW seed42 开发对照 |

早期 LW 批次的运行状态文件记录了调度停止的原因。原 D 的 8k 目录保存用户暂停记录，调度器在检测到已有目录后退出。原 D 随后在独立目录完成从零连续训练，并在 LW 下与 D-Shared 做了配对评估。[早期批次运行状态](logs/complexity/cfc-qmix/lw-seed42-v1/run_state.json)

当前论文整理以保存的开发证据为依据。B 与 LW 交叉冻结已完成。逐任务过期和本地计算服务诊断已完成。LW 下的净完成损失集中在 21–50 时隙截止预算组，双 GRU 在相同合法本地队首时更少选择本地队列。LW 的多训练 seed 复核用于检验优势能否稳定复现。D-Fixed 的 LW 匹配训练、6 UAV 和 8 UAV 扩展均尚未进入本轮四模型对照。独立最终测试待方法和选模协议确定。[过期诊断](sections/5_results_template.md#lw-expiry-stage-diagnostic) · [CPU 队列选择诊断](sections/5_results_template.md#lw-cpu-route-diagnostic) · [已完成的临期本地 CPU 优先冻结对照](sections/5_results_template.md#lw-local-cpu-priority) · [按服务裕量提前触发的 CPU 优先对照](sections/5_results_template.md#lw-cpu-last-chance) · [双 GRU 与 D-Shared 的同规则对照已完成](sections/5_results_template.md#lw-cpu-priority-shared-dual) · [共享单路径的重复让位保护筛查已完成](sections/5_results_template.md#lw-shared-cpu-repeat-guard) · [共享单路径 CPU 服务历史离线诊断已完成](sections/5_results_template.md#lw-shared-cpu-service-history) · [连续等待信息的冻结审查已完成](sections/5_results_template.md#lw-shared-cpu-wait-risk) · [三训练 seed 的 D-Shared CPU 评分复核已完成](sections/5_results_template.md#lw-shared-cpu-wait-multiseed) · [物理 CPU 改选的常规 B 迁移复核已完成](sections/5_results_template.md#b-shared-cpu-physical-transfer) · [常规 B 的两种路径同规则对照已完成](sections/5_results_template.md#b-d-shared-cpu-physical-matched) · [结果](sections/5_results_template.md) · [讨论](sections/6_discussion_limitations_template.md#b-lw-dual-gru-discussion) · [阶段性结论](sections/7_conclusion.md)

## 查找数据与本地复核

| 入口 | 用途 |
| --- | --- |
| [实验批次索引](logs/experiment_batches.json) · [11 月 28 日训练盘点](sections/5_results_template.md#formal-training-inventory) | 批次索引截至 11 月 27 日。最新简化 EDF 的训练和评估凭证由第 5 章链接 |
| [原始文件索引](logs/experiment_file_index.csv) · [文件来源与校验值](logs/experiment_catalog.json) | 按文件追溯原路径、现存位置和归档校验值。已清理的对比表可从保留的实跑记录重新提取 |
| [sections/](sections/) | 论文的 0–7 章。方法放第 3 章，评估口径放第 4 章，实跑数据的分析放第 5 章 |
| [src/](src/) · [main.py](main.py) · [tests/](tests/) | 环境、模型、训练评估实现、统一入口和回归测试 |
| [logs/](logs/) · [plots/](plots/) | 实验记录、配置和检查点在 `logs/`，训练与评估图表在 `plots/` |
| [AGENTS.md](AGENTS.md) · [.gitignore](.gitignore) | 仓库协作约定与 Git 忽略规则。历史盘点原稿见[归档版本](logs/.repro/metadata/local_backups/log_support_20261123/maintenance/project_consistency_20261102/review_branch/sections/results/20261102_EXPERIMENT_INVENTORY_VERIFIED.md) |

**本地目录整理（2026-11-26）**　JetBrains 的 `.idea/` 含编辑器工作区与检查配置，已移入本地归档。清单记录六个文件的原路径、归档路径和 SHA-256。[IDE 设置归档清单](logs/.repro/metadata/cleanup/20261126_root_organization/manifest.json)

**数据归档（2026-11-24）**　11 月 23 日四项冻结诊断的 9 个 CSV 已按批次平铺到 `logs/`，原路径和 SHA-256 见[文件来源与校验值](logs/experiment_catalog.json)。后续新实验的配置、训练数据、运行日志和 Dashboard CSV 直接写入 `logs/`，启动前核对实际输出路径。此前已启动的 LW 原 D 训练仍按原配置写出结果。

**LW 数据与源码归档（2026-11-26）**　原 D 的训练指标及与 D-Shared 的配对评估共 3 个 CSV 已按批次平铺到 `logs/`。两项双 GRU 候选的隔离源码已收入 `logs/.repro/` 的复现档案。原路径、现存路径与 SHA-256 见[归档索引](logs/experiment_catalog.json)。

`logs/.repro/` 保存冻结源码、历史资料和原始配置路径所需的目录。旧命令可通过[兼容入口](src/maintenance/run_with_original_paths.py)临时恢复路径。

在项目根目录运行以下 PowerShell 命令。第一条解析并显示 D-Fixed 的启动配置。第二条临时恢复历史路径，校验冻结的 C、D 源码。

```powershell
& 'D:/Miniconda/python.exe' -B -X utf8 .\main.py --config .\logs\config_d_main_to_route_fixed_seed42_40k.json --show-config
& 'D:/Miniconda/python.exe' -B -m src.maintenance.run_with_original_paths -- 'D:/Miniconda/python.exe' -B -m src.frozen_runtime --verify-only
```

**项目快照（2026-11-28）**　沿用 11 月 2 日的保存口径，快照包含当前源码、测试、论文章节、配置、图表和精简实验凭证。模型检查点及完整训练流保存在本地。[LJ 项目快照](https://github.com/lijing666743/LJ/tree/codex/project-state-20261128)

## 论文章节

[0 摘要](sections/0_abstract_keywords.md) · [1 引言](sections/1_introduction.md) · [2 系统模型](sections/2_system_model.md) · [3 方法](sections/3_methods.md) · [4 实验协议](sections/4_experimental_protocol.md) · [5 实验结果](sections/5_results_template.md) · [6 讨论与局限](sections/6_discussion_limitations_template.md) · [7 阶段性结论](sections/7_conclusion.md)

论文说明直接补入对应的 0–7 章。方法与结果临时稿已并入各章，原稿和校验值移入复现档案。[迁移清单](logs/.repro/metadata/publication/20261126_sections_consolidation/manifest.json)

<!-- d-event-four-cell-seed42-complete:e6ec5b593c6ac7dd7631959836389c74fa85d2e8287e627b4f40f0a582b2b72b -->
<!-- d-lr-seed42-40k-complete:f6083a14365b36ce8a118b3b2e9b9ebf400defa66ce66b4e743fc7f3ba178ece -->
<!-- d-shared-seed42-8k:85686000a6e8653f11fec09e5a8da7c0c37cc99f2236c169eec18c9d28d0025d -->
