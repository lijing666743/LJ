# 消融实验与项目文件导航（2026-10-30）

本页汇总截至2026-10-30可核验的实验状态，作为项目查阅入口。当前已完成七个消融变体，连同原D共八行固定40k结果。不同历史阶段的“已启动”“拟开展”等说明按其记录时点阅读，最新完成状态以本页链接的最终验收为准。

**最新总入口：** [全部消融、七图解释与取舍建议](20261030_ABLATION_REVIEW_AND_DECISIONS.md)、[后续实验规划](../planning/20261030_NEXT_EXPERIMENTS_PLAN.md)、[补齐八行的40k总表CSV](../../dashboard_logs/ablations/review_20261030/final40k.csv)。新报告已纳入Shared−Responsibility最终点与最新四格交互，75个检查点/1500条记录复核通过；新图位于[2026-10-30图表目录](../../plots/ablations/review_20261030/)。下文2026-10-29图组继续保留为历史入口，不代表最新完整汇总。

## 1. 先看固定40k结果

下表均为训练seed42、40000真实环境步，在同五个开发评估场景1042—1046冻结测试后的合计成绩，任务总数605。完成率为总完成数÷总生成数；执行能耗为CPU与TX能耗之和；J/完成为总执行能耗÷总完成数；时延按各场景完成任务数加权。五个评估场景不等于五个独立训练seed，以下差异只作单seed描述。

| 方案（点击查看方法） | 完成数/605 | 完成率 | 总执行能耗J | J/完成 | 完成数加权时延s | 固定40k验收 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [D：原完整双路径](../methods/d_shared_backbone_ablation.md) | 425/605 | 70.25% | 182.371864 | 0.429110 | 0.415482 | [PASS](../../metadata/audits/ablations/20261023_shared_backbone/seed42_40k/04_comparison.json) |
| [D-Shared：共享结构](../methods/d_shared_backbone_ablation.md) | 430/605 | 71.07% | 182.534856 | 0.424500 | 0.402140 | [PASS](../../metadata/audits/ablations/20261023_shared_backbone/seed42_40k/04_comparison.json) |
| [D-LR：Route编码器学习率对照](../methods/d_route_encoder_lr_ablation.md) | 390/605 | 64.46% | 175.937161 | 0.451121 | 0.431949 | [PASS](../../metadata/audits/ablations/20261024_d_route_encoder_lr/stage_040000/04_comparison.json) |
| [D−Event：双路径关闭事件Q监督](../methods/d_route_event_ablation.md) | 410/605 | 67.77% | 179.356923 | 0.437456 | 0.415171 | [PASS](../../metadata/audits/ablations/20261025_d_route_event/d-event-off/stage_040000/04_comparison.json) |
| [Shared−Event：共享结构关闭事件Q监督](../methods/d_route_event_ablation.md) | 410/605 | 67.77% | 176.529911 | 0.430561 | 0.403317 | [PASS](../../metadata/audits/ablations/20261025_d_route_event/shared-event-off/stage_040000/04_comparison.json) |
| [D−TX-Pair：关闭TX成对辅助监督](../methods/d_tx_pair_ablation.md) | 420/605 | 69.42% | 179.842942 | 0.428197 | 0.409762 | [PASS](../../metadata/audits/ablations/20261026_d_tx_pair/d-tx-pair-off/stage_040000/04_comparison.json) |
| [D−Responsibility：双路径关闭责任TD监督](../methods/d_responsibility_ablation.md) | 422/605 | 69.75% | 177.707152 | 0.421107 | 0.418294 | [PASS](../../metadata/audits/ablations/20261027_d_responsibility/d-responsibility-off/stage_040000/04_comparison.json) |
| [Shared−Responsibility：共享结构关闭责任TD监督](../methods/shared_responsibility_ablation.md) | 415/605 | 68.60% | 179.211441 | 0.431835 | 0.401880 | [PASS](../../metadata/audits/ablations/20261029_shared_responsibility/shared-responsibility-off/stage_040000/04_comparison.json) |

数据入口：[2026-10-29汇总CSV](../../dashboard_logs/ablations/all_20261029/fixed40k_summary.csv)覆盖前七行；[2026-10-30责任TD四格最终CSV](../../dashboard_logs/ablations/shared_responsibility/seed42/shared-responsibility-off/40k/comparison/D_Shared_Responsibility_seed42_final_40000.csv)补齐最新Shared−Responsibility，并复用原D、D-Shared和D−Responsibility。CSV保留未四舍五入的指标，验收JSON提供对应来源与比较范围。

## 2. 每项究竟改了什么

- **原D**保留Route/Main双路径，以及团队TD、责任TD、Route事件Q、任务价值和TX成对辅助监督，采用原legacy学习率分工。
- **D-Shared**将两套时空编码与两份GRU状态合并为一套共享编码和单份状态，保留决策头与监督。该结构对照同时涉及参数容量、记忆与既有优化分工变化，不能直接解释为容量无关的纯结构因果效应。
- **D-LR**保持双路径，仅将Route私有编码器学习率从0.00003提高到0.0003；Route专属评分头仍为0.00003，Main仍为0.0003。它是优化控制实验。
- **D−Event、Shared−Event**分别在对应结构下关闭Route事件Q辅助损失，任务价值学习与相应target/bootstrap、责任TD和TX监督继续保留；这两项不是“整个Route信用包关闭”。
- **D−TX-Pair**仅关闭TX成对差值辅助监督的优化系数，保留shadow采集、成对标签和原始loss记录。
- **D−Responsibility、Shared−Responsibility**分别在对应结构下关闭责任TD辅助监督系数，保留原始责任loss、环境责任归因、奖励与其他学习目标。

最新责任TD四格中，责任TD对双路径的完成数收益为425−422＝3，对共享结构为430−415＝15；两者之差为−12。本seed没有呈现“责任TD在双路径下具有更强正协同”的预期方向，不能据此宣称统计显著或稳定反协同。

Shared−Responsibility最终训练为40k/80回合/1249更新；按用户要求只新增最终40k一点的20条方法×场景冻结记录，其中学习策略五条，另三种固定策略十五条。它没有4k—36k冻结曲线，不能补造中途成绩。系统更新中断后的已知重算开销为2000步，最终有效轨迹仍为40k；原4k检查点与历史前缀核验见[恢复历史验收](../../metadata/audits/ablations/20261029_shared_responsibility/recovery_20261029/final_recovery_history_validation.json)。

## 3. 曲线与图表入口

以下五组图均生成于**2026-10-29**，可在同目录取得PNG、SVG与PDF。它们尚未纳入2026-10-30才完成的Shared−Responsibility；最新责任四格应以上面的最终CSV为准。

| 图组 | 阅读内容与边界 |
| --- | --- |
| [01 结构与学习率](../../plots/ablations/all_20261029/01_structure_and_learning_rate.png) | 原D、D-Shared与D-LR的已有检查点曲线。 |
| [02 Route事件Q四格](../../plots/ablations/all_20261029/02_event_four_cells.png) | 双路径/共享结构与事件Q监督开关的四格比较。 |
| [03 TX与责任TD](../../plots/ablations/all_20261029/03_tx_and_responsibility.png) | 原D、D−TX-Pair及双路径D−Responsibility；不含最新共享责任off格。 |
| [04 C-Shared未完成段](../../plots/ablations/all_20261029/04_c_shared_partial.png) | 用户取消前已验收的早期冻结点，不能视为完整40k实验。 |
| [05 历史A/B摘要](../../plots/ablations/all_20261029/05_historical_AB_summary.png) | 退役时保留的历史aggregate摘要，来源层级不同于现有逐场景原始记录。 |

旧曲线的逐点数据见[已核对检查点CSV](../../dashboard_logs/ablations/all_20261029/all_verified_checkpoints.csv)，来源检查见[汇总核对记录](../../logs/analysis/ablation_summary_20261029/validation.json)。不以最好中间点代替固定40k主报告，不把训练回合指标或32/4时隙工程试验当作605任务冻结成绩。

## 4. 未完成、退役与后续方案

| 项目 | 可核验状态 | 入口 |
| --- | --- | --- |
| C-Shared | 用户取消，最后已确认训练15000步/30回合；冻结评估只完成4k、8k，最高已验收点为8k，共40条方法×场景记录。没有完整40k结果。 | [停止状态](../../metadata/audits/ablations/20261024_c_shared_backbone/run_state.json)、[8k比较](../../metadata/audits/ablations/20261024_c_shared_backbone/stage_008000/comparison.json)、[方法](../methods/c_shared_backbone_ablation.md) |
| 历史A/B | 已按用户要求退役；仅保留4k—16k的历史摘要，不能表述为可由原模型/逐场景日志完整复算的当前实验。 | [摘要CSV](../../dashboard_logs/ablations/all_20261029/historical_AB_summary_only.csv)、[退役计划与摘要来源](../../metadata/cleanup/20261020_retire_ab/plan.json) |
| D−Physical | 后续方案，尚无可核验的完整训练消融曲线，不计入已完成八行。 | [研究方案](../planning/20261029_NEXT_EXPERIMENTS_ABLATION_ROBUSTNESS.md) |
| D−Route-Credit整包关闭 | 后续方案，尚无可核验的完整训练消融曲线，不能由已完成的Event单项关闭替代。 | [研究方案](../planning/20261029_NEXT_EXPERIMENTS_ABLATION_ROBUSTNESS.md) |

上述研究方案文档保留其2026-10-29制定时的状态；其中Shared−Responsibility已经完成的事实由本页更新。UAV数量、任务概率/负载、CSI陈旧程度等鲁棒性与规模扩展仍应单独登记协议和预算，不从现有消融表推断已执行。

## 5. 项目目录怎样查

| 位置 | 用途与保留要求 |
| --- | --- |
| [README.md](../../README.md) | 宏观进度和入口；详细定义、数值与学术材料查`sections/`。 |
| [src/](../../src/)与[main.py](../../main.py) | 实现源码与轻量入口。历史模型须匹配其源码身份。 |
| [experiments/](../../experiments/) | 实验配置、seed与预算；配置hash属于模型及结果身份。 |
| [tests/](../../tests/) | 工程与产物验证；临时测试缓存与正式验收记录应区分。 |
| [logs/](../../logs/) | 原始JSONL、模型检查点、训练/评估历史与监督控制台，不能整体作为缓存清理。 |
| [dashboard_logs/](../../dashboard_logs/) | 训练CSV、逐点比较和最终表；部分文件被验收SHA引用。 |
| [plots/](../../plots/) | 阶段Dashboard、汇总图和文稿配图；“阶段性”不等于无用。 |
| [metadata/audits/](../../metadata/audits/) | 实际训练、恢复、冻结评估和比较的验收、来源hash及状态。 |
| [metadata/reference/frozen_runtime/](../../metadata/reference/frozen_runtime/) | 历史源码/配置快照，供旧检查点严格加载和复核。 |
| [sections/](../) | 方法、计划、结果索引及论文/汇报材料；成品、源材料和验收应对应保存。 |

已有验收可能把**旧阶段模型、PNG、CSV、原始JSONL、配置和冻结源码**的绝对路径及SHA串联引用。即使某文件看起来重复、阶段已结束或当前不常打开，也应原位保留；直接删除、改名或移动会破坏复核、精确恢复或既有链接。清理优先针对已确认可再生的缓存与临时文件，并保存具体清单、前后核验和例外情况。`.agents/`与`knowledge/`继续按仓库约定保持受保护，不自动整理。
