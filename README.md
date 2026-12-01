# 多 UAV 协同卸载与任务调度

<!-- experiment-front-door-20261123 -->
**研究问题**　在无线链路、任务队列和算力不断变化的多 UAV 移动边缘计算系统中，怎样联合安排任务去向、传输与计算，使更多任务在截止期内完成，同时控制能耗和时延？本项目以 CFC-QMIX 为学习方法，重点考察本地与远端任务竞争时的 CPU 选队。

## 当前进度（2026-12-01）

项目处于结果分析与论文整理阶段。当前主线以普通 D-Shared 为骨干，在推理时用 `0–10` 时隙的峰值计算裕量筛选备选 CPU 队首，再将合格备选与模型原选项一起按截止时间排序。4 UAV 的三个训练 seed 是主验证，6 UAV B、LW 各自在本环境从零训练并完成 seed42 的四组冻结评估，作为规模扩展证据。[方法定义](sections/3_methods.md#cpu-cross-queue-rules) · [批次索引](sections/5_results_template.md#cpu-edf-experiment-index)

**本地实验档案（2026-12-01）**　按现行盘点口径，历史累计完成 **28 次 40k 正式训练、1,120,000 个环境步**。清理后，本地现存 **23 次正式训练档案**，对应 **920,000 个环境步**。存留清单覆盖原 D、普通 D-Shared、CA-GAT-MAPPO、带服务裕量门的双 GRU、辅助机制消融和 CPU 选队相关批次。含存留模型结果的联合原始记录按原文件保留。[存留清单](sections/5_results_template.md#retained-data-index) · [清理回执](logs/.repro/metadata/cleanup/20261201_residual_and_ungated_dual_gru_retirement.json)

**成稿证据与图表规划（2026-12-01）**　已复核 4 UAV 独立验证、机制消融和 6 UAV B/LW 扩展结果。拟以 4 UAV 验证为正文主证据，配套呈现调度机制、逐任务诊断和规模扩展。论文主方法、系统规模及最终留出测试协议待确认。[CPU 选队批次索引](sections/5_results_template.md#cpu-edf-experiment-index)

**辅助训练与基线证据复核（2026-12-01）**　已核对 D-Shared 辅助损失及历史消融。成稿拟说明辅助训练设置，并在同一最终留出协议下纳入 CA-GAT-MAPPO 和全流程启发式对照。新增评估组别待确认。[辅助消融](sections/5_results_template.md#早期基线与辅助损失消融) · [共同开发基线](sections/4_experimental_protocol.md#common-development-bridge)

- **开发基线**　保留 CA-GAT-MAPPO、原 D 和普通 D-Shared 的训练与结果。四架 UAV 的联合压力对照也保留服务裕量感知双 GRU。[B 开发基线](sections/5_results_template.md#b-development-comparison) · [LW 开发结果](sections/5_results_template.md#lw-service-margin-results)
- **早期 CPU 选队对照**　带筛选的同条件 EDF 在共同 B 开发场景中比直接跨队列 EDF 完成更多任务。查表消融后得到双限制版，D-Shared 旧权重加该规则在 B 和 LW 两组开发场景分别提高 3.20 和 2.86 个百分点，三个训练 seed 均受益。[选队范围对照](sections/5_results_template.md#b-cpu-edf-restriction-contrast) · [查表覆盖消融](sections/5_results_template.md#cpu-edf-coverage-ablation)
- **双限制 EDF 重训与开关对照**　B 场景 seed42 的独立 40k 训练和四组冻结评估已完成。旧权重直接加规则的按时完成率为 75.16%，新权重开启和关闭规则时分别为 74.23% 和 72.14%。新权重关闭规则相对原 D-Shared 的配对区间跨零。[四组冻结评估](sections/5_results_template.md#b-shared-edf-training-native-evaluation-seed42)

**4 UAV 首轮独立冻结测试已完成**　B 与 LW 各 30 个独立场景，三份旧 D-Shared 权重完成四组配对共 720 个冻结回合。双限制 EDF 相对原策略分别提高 2.46 和 3.07 个百分点，相对直接 EDF 分别提高 1.38 和 4.65 个百分点。两种环境均达到预登记的判断条件。[首轮独立测试](sections/5_results_template.md#cpu-edf-independent-four-uav) · [登记协议](logs/cpu_edf_independent_20261128_protocol.json)

**论文定位与投稿调研（2026-11-28）**　已结合近期文献和已归档评估梳理写作主线及候选期刊。建议围绕单跳 U2U 卸载中的 CPU 跨队列竞争、受限 EDF 改选及其完成率、时延和能耗取舍组织初稿，优先考虑网络系统类期刊。[选队对照与复核](sections/5_results_template.md#b-cpu-matched-edf)

**选队限制 2×2 消融已完成（2026-11-29）**　B、LW 各 20 个开发场景，三个既有 D-Shared 权重完成 480 个配对回合，其中 360 个新评估、120 个复用。计算裕量筛选在两种改选范围下均提高按时完成率。只保留裕量相对两项全开在 B、LW 分别高 0.66、0.77 个百分点，LW 的配对区间跨零，两种环境的共同完成任务时延均增加。[开发场景消融](sections/5_results_template.md#cpu-edf-factorial)

**只保留裕量的独立复核已完成（2026-11-29）**　B、LW 各 30 个新场景，三份 B 训练的 D-Shared 权重共完成 720 个冻结回合。相对原策略，按时完成率分别提高 2.97 和 3.98 个百分点。相对直接跨队列 EDF，分别提高 1.15 和 5.16 个百分点。相对双限制 EDF，分别提高 0.49 和 0.72 个百分点。六项配对区间均高于零。[独立复核主结果](sections/5_results_template.md#cpu-edf-margin-independent) · [本轮登记协议](logs/cpu_edf_margin_independent_20261129_protocol.json)

**原双路径 D 的冻结对照已完成（2026-11-29）**　用三个原 D 旧权重在同一批 B、LW 场景配对完成 540 个冻结回合。只保留裕量 EDF 相对原策略分别提高 2.10 和 3.41 个百分点，相对直接 EDF 分别提高 0.90 和 4.72 个百分点，配对区间均高于零。论文主线采用只保留裕量的推理调度结果。双限制版的训练与开关对照已完成，暂缓训练阶段的版本复测。[跨结构复核结果](sections/5_results_template.md#cpu-edf-original-d-transfer) · [原 D 登记协议](logs/cpu_edf_original_d_transfer_20261129_protocol.json)

**6 UAV B 正式训练与四组冻结评估已完成（2026-11-30）**　普通 D-Shared seed42 从零训练 40k。四组共用最终权重与 30 个 B 场景，LLF 补评新增 30 回合并复用原有 90 回合。模型原策略、直接跨队列 EDF、只保留裕量 EDF 和 LLF 的按时完成率分别为 **73.37%、74.55%、75.09% 和 72.45%**。裕量组比 LLF 多完成 143 个任务（+2.64 个百分点，配对 95% 区间 +1.63 至 +3.70），比直接 EDF 多完成 29 个任务（+0.54 个百分点，区间跨零）。[完整对照](sections/5_results_template.md#six-uav-b-edf-plan) · [训练验收](logs/b_shared_six_uav_b_seed42_40k_20261129_completed.json) · [LLF 冻结汇总](logs/b_shared_six_uav_b_seed42_40k_20261130_llf_summary.json)

**4 UAV 选队机制补评已完成（2026-11-30）**　沿用独立复核场景，新增 360 个冻结回合。EDF 比同候选 LLF 在 B、LW 分别多按时完成 99、330 个任务，三个训练 seed 均同向。两组共用候选生成、峰值裕量估算与频率选择，差别在排序。仅去掉裕量上界时，两种环境的完成率差区间均跨零，LW 共同完成任务的平均时延减少 6.24 ms。[机制对照结果](sections/5_results_template.md#cpu-edf-mechanism-comparison) · [补评协议](logs/cpu_edf_mechanisms_20261130_protocol.json)

**论文主线与后续实验（2026-11-30）**　以推理时基于峰值计算裕量的 CPU 跨队列候选筛选为主线，4 UAV 独立结果为主证据，6 UAV B、LW 为规模扩展。仅保留非负裕量的 EDF 留作后续独立复核候选。稿件优先考虑 Ad Hoc Networks。[4 UAV 独立复核](sections/5_results_template.md#cpu-edf-margin-independent) · [6 UAV 讨论](sections/6_discussion_limitations_template.md#six-uav-b-discussion)

**机制补评后的选型建议（2026-11-30）**　稿件可突出基于峰值计算裕量的筛选和截止时间排序，将 10 时隙上界作为消融参数。6 UAV LW 已按与 6 UAV B 相同的四组口径完成评估。非负裕量 EDF 的新场景独立复核留待后续决定。[4 UAV 排序与上界结果](sections/5_results_template.md#cpu-edf-mechanism-comparison)

**6 UAV LW 正式训练与四组冻结评估已完成（2026-11-30）**　普通 D-Shared seed42 在 LW 从零训练 40k，四组共用最终权重和 30 个新 LW 场景。原策略、直接 EDF、`0–10` 裕量 EDF 和 LLF 的完成率分别为 **57.52%、56.35%、63.01% 和 49.20%**。裕量 EDF 在全部 30 个场景都比原策略多完成任务，合计净增 **444 个（+5.50 个百分点）**。共同完成任务的平均时延增加 67.71 ms，单位完成能耗由 0.39822 降至 0.37112 J。[完整结果](sections/5_results_template.md#six-uav-lw-matched) · [训练验收](logs/lw_shared_six_uav_seed42_40k_20261130_completed.json) · [评估汇总](logs/lw_shared_six_uav_seed42_40k_20261130_evaluation_summary.json)

**相关工作与投稿分区复核（2026-11-30）**　已查到 EDF 与裕量阈值、空中边缘计算与学习调度的结合先例。拟将论文贡献限定在单跳 U2U 的推理期 CPU 队首筛选与同权重配对验证。投稿参考分别记录 2026 年发布的 JCR（2025 年数据）和中科院 2025 年版大类分区。[EDF 与裕量先例](https://doi.org/10.1016/j.sysarc.2011.01.002) · [JCR 发布说明](https://clarivate.com/news/clarivate-releases-journal-citation-reports-2026/) · [中科院分区停更声明](https://www.las.cas.cn/news/tzgg/202603/t20260327_8178738.html)

<details>
<summary>近期批次记录</summary>

**B 场景 CPU 选队对照（2026-11-27）**　原 D 与 D-Shared 完成三训练 seed 的原策略、跨队列 EDF、LLF 和服务收益改选冻结对照。服务收益改选在两种结构上均取得最高的开发场景按时完成率，相对 EDF 的配对区间跨零。[冻结对照结果](sections/5_results_template.md#b-cpu-queue-rules)

**B 场景同条件 EDF（2026-11-27）**　在相同改选资格下，同条件 EDF 在原 D 和 D-Shared 的三个训练 seed 上均比服务收益评分多完成任务。该批结果用于当时的选型，后续已完成同条件 EDF 的开发复核和查表资格消融。[冻结对照与训练判断](sections/5_results_template.md#b-cpu-matched-edf) · [查表资格消融](sections/5_results_template.md#cpu-edf-coverage-ablation)

**同条件 EDF 的新 B 场景复核（2026-11-27）**　D-Shared 的三个训练 seed 合计多按时完成 229 个任务，完成率提高 3.20 个百分点。共同完成任务平均时延增加 21.91 ms。[冻结验证结果](sections/5_results_template.md#b-cpu-matched-edf-fresh-validation)

**同条件 EDF 的新 LW 场景复核（2026-11-27）**　沿用 B 训练 D-Shared 的三个检查点，按时完成率提高 2.86 个百分点，多完成 310 个任务。共同完成任务平均时延增加 35.54 ms。[冻结验证结果](sections/5_results_template.md#lw-cpu-matched-edf-fresh-validation)

**同条件 EDF 查表消融（2026-11-27）**　去掉查表资格要求后得到双限制 EDF。该版在 B 和 LW 的 120 个冻结配对中，与查表版的动作轨迹和评估指标逐回合一致，随后用于首轮重训。[消融结果](sections/5_results_template.md#cpu-edf-coverage-ablation)

**双限制 EDF 训练准备（2026-11-27）**　B 场景 seed42 的 40k 配置在正式训练启动前通过工程验收。500 时隙内核对了 89 次 CPU 改选与经验回放动作，参数更新为零，CUDA 和批次输出路径已核验。[训练配置](logs/b_shared_edf_seed42_40k_20261127_config.json) · [工程验收](logs/b_shared_edf_seed42_40k_20261127_preflight.json)

**双限制 EDF 正式训练启动（2026-11-27）**　B 场景 seed42 的训练采样启用了双限制 EDF。[启动记录](logs/b_shared_edf_seed42_40k_20261127_started.json) · [训练日志](logs/b_shared_edf_seed42_40k_20261127_training_retry1.log)

**双限制 EDF 训练完成（2026-11-28）**　B 场景 seed42 完成 40,000 步、80 个回合和 1,249 次优化器更新。最终检查点的校验值、配置身份和内部计数已核验，新权重的开关评估加载同一份检查点。[训练完成记录](logs/b_shared_edf_seed42_40k_20261127_completed.json) · [训练记录](sections/5_results_template.md#b-shared-edf-training-seed42)

**双限制 EDF 重训冻结评估（2026-11-28）**　B 场景 seed42 先完成三组对照。旧权重直接加规则的按时完成率为 75.16%，新训权重加规则为 74.23%，两者的配对区间跨零。随后补测同一新权重关闭外部规则的第④组。[三组评估](sections/5_results_template.md#b-shared-edf-training-evaluation-seed42)

**新权重关闭外部 EDF（2026-11-28）**　使用与第③组相同的 seed42、40k 检查点补齐四组冻结对照。关闭 EDF 后完成率为 72.14%，高于原策略的点估计，配对区间跨零。同一新权重开启 EDF 时多完成 50 个任务。[四组冻结结果](sections/5_results_template.md#b-shared-edf-training-native-evaluation-seed42)


**LW 时序记忆诊断（2026-11-24）**　两种模型的 Route、TX 和 CPU 决策均对清空历史记忆有响应。回放同时提供了服务裕量的输入覆盖证据。[诊断协议](sections/4_experimental_protocol.md#lw-replay-protocol) · [诊断结果](sections/5_results_template.md#lw-memory-results)


**LW 服务裕量更新门（2026-11-26）**　服务裕量版与 D-Shared 均按时完成 1,062 个任务，完成率为 57.34%。这组对照覆盖 seed42 的 LW 开发场景。[更新门定义](sections/3_methods.md#route-service-margin-gate) · [评估结果](sections/5_results_template.md#lw-service-margin-results)

</details>

## 任务与评价口径

| 项目 | 当前开发实验的设定 |
| --- | --- |
| 系统 | 4 UAV 用于主验证，6 UAV B、LW 用于匹配训练后的扩展验证。任务绑定一个目的节点，传输和计算经过各自的跨时隙队列 |
| 决策 | Route 选择任务去向，其他动作参与无线发送与 CPU 服务。策略利用局部观测和历史信息生成动作提案，执行器解析资源冲突 |
| 任务结果 | 每个生成任务计入按时完成、过期或截断三类之一。这三项比率统一以生成任务数为分母 |
| 能耗与时延 | 单位完成能耗为总 TX 与 CPU 能耗除以按时完成数。各组已完成任务的时延按完成数加权。共同完成任务的时延差按任务身份配对 |
| 评估范围 | 4 UAV 的共同开发场景用于选型，双限制版与只保留裕量版各用一批 B、LW 独立场景复核，机制补评沿用后者场景。6 UAV 在 B、LW 各 30 个场景上分别完成四组冻结对照。最终测试须在方法、超参数和选模规则确定后另行登记 |

系统假设、动作接口及冻结协议见[系统模型](sections/2_system_model.md)、[方法](sections/3_methods.md)和[实验协议](sections/4_experimental_protocol.md)。后续开发批次的具体预算、训练 seed 和场景以各批次保存的配置为准。

## 方法对照

| 方法 | 结构或作用 |
| --- | --- |
| C（CA-GAT-MAPPO） | 学习型基线，与 D 一起提供 seed42、43、44 的 40k 对照 |
| D（CFC-QMIX） | Main 与 Route 各自使用图编码和 GRU，作为原始双路径基线 |
| D-Shared | Main 与 Route 共用图编码和时序表示，作为当前 CPU 调度主线的主要实验骨干 |
| 直接跨队列 EDF | 模型选择使用 CPU 时，在全部合法队首中按截止时间选队 |
| 双限制 EDF | 在模型提出的 CPU 动作基础上，仅允许本地与远端队列之间改选。备选队首的峰值计算裕量为 0–10 时隙，再按截止时间比较 |
| 只保留裕量 EDF | 将峰值计算裕量在 0–10 时隙的合法备选队首和模型原选项一起按截止时间比较 |
| 标准跨队列 LLF | 将全部合法队首按各队列最高评分合法频率下的计算裕量从小到大排序，用于 6 UAV 四组对照 |
| 同候选 LLF | 在与 `0–10` 裕量 EDF 相同的候选中按峰值计算裕量从小到大排序，用于 4 UAV 排序消融 |
| 服务裕量感知双 GRU | 共用空间图编码，分开维护 Main 与 Route 的历史，并用可见候选目的地的服务裕量调节 Route 更新门 |

## 已验收的实验与数据

<details>
<summary>历次训练、冻结评估与诊断索引</summary>

| 批次 | 已完成的内容 | 数据与验收 |
| --- | --- | --- |
| C 与 D 基线 | seed42、43、44 的 40k 训练及基线对照。旧五场景和后来的共同开发场景分别保存 | [原始记录](logs/c_d_baselines_original_records.jsonl) · [逐场景比较](logs/baselines_20scenes_per_scene.csv) |
| 原 D 与 D-Shared | 三个训练 seed 的同场景对照 | [逐场景配对数据](logs/baselines_shared_vs_d_3seeds_scenes.csv) · [验收](logs/baselines_shared_vs_d_3seeds_validation.json) |
| 辅助机制消融 | Event-Q、TX-Pair 和责任 TD 对照。责任 TD 开启、关闭及均分保留两个训练 seed 的结果。Route 编码器学习率对照已退役 | [消融原始记录](logs/auxiliary_ablations_original_records.jsonl) · [责任 TD 逐场景数据](logs/credit_3variants_2seeds_scenes.csv) |
| 4 UAV 冻结筛查 | 保留 D-Shared 和原 D 在 B、L、W、LW 各 10 个场景的冻结记录 | [结果](sections/5_results_template.md#4-uav-复杂度筛查) · [联合逐场景原表](logs/complexity_frozen_scenes.csv) |
| LW 从零重训 | D-Shared 与独立双路径原 D 的 seed42、40k 均已通过验收，各完成 80 回合、1,249 次优化器更新。两模型已完成 LW 配对评估 | [协议](logs/config_lw_seed42_campaign_protocol.json) · [D-Shared 训练数据](logs/lw_shared_seed42_training.csv) · [D-Shared 验收](logs/lw_shared_seed42_40k_validation.json) · [原 D 配置核对](logs/lw_d_seed42_40k_direct_20261123_preflight.json) · [原 D 训练日志](logs/complexity/cfc-qmix/lw-seed42-v1/d-direct-20261123/foreground.stdout.log) · [原 D 验收](logs/lw_d_seed42_40k_direct_20261123_validation.json) · [早期暂停记录](logs/complexity/cfc-qmix/lw-seed42-v1/d/8k/user_hold.json) |
| LW 重训后的配对冻结评估 | 10 个配对开发场景中，D-Shared 和原 D 的按时完成率分别为 57.34% 和 55.72%，配对差值区间跨零 | [结果](sections/5_results_template.md#lw-从零训练) · [评估验收](logs/complexity/cfc-qmix/lw-seed42-v1/d-vs-d-shared-lw-20261124/validation.json) |
| LW 服务裕量感知双 GRU | 40k 匹配训练，10 个共同 LW 开发场景的冻结评估 | [评估协议](sections/4_experimental_protocol.md#lw-development-protocol) · [独立原始记录](logs/lw_dual_gru_campaign_20261125/margin_gru_evaluation.jsonl) |
| 双限制 EDF 训练及部署开关对照 | B 场景 D-Shared seed42 的独立 40k 训练。旧、新两套权重分别在开启与关闭外部改选时同场景冻结评估 | [训练验收](logs/b_shared_edf_seed42_40k_20261127_completed.json) · [四组评估验收](logs/b_shared_edf_native_validation_seed42_20261128_summary.json) · [逐场景数据](logs/b_shared_edf_native_validation_seed42_20261128_by_scene.csv) |
| EDF 消融、独立复核与跨结构复用 | 查表覆盖消融、双限制独立对照、选队 2×2 消融、只保留裕量独立复核及原 D 跨结构复核均已完成 | [分批协议与结果入口](sections/5_results_template.md#cpu-edf-experiment-index) |
| 6 UAV B 扩展 | 普通 D-Shared seed42 独立训练 40k。原策略、直接 EDF、只保留裕量 EDF 和 LLF 在同一批 30 个场景冻结评估，LLF 补评复用前三组 | [批次协议](sections/4_experimental_protocol.md#six-uav-b-evaluation-protocol) · [四组结果](sections/5_results_template.md#six-uav-b-edf-plan) |
| 6 UAV LW 扩展 | 普通 D-Shared seed42 在 LW 独立训练 40k，四组共用 30 个 LW 场景，完成 120 个冻结回合 | [批次协议](logs/lw_shared_six_uav_seed42_40k_20261130_protocol.json) · [四组结果](sections/5_results_template.md#six-uav-lw-matched) |

</details>

复杂度筛查从同一个 4 UAV 基准出发。B 沿用基准配置，L 将任务到达概率设为基准的 1.5 倍，W 将阴影相关距离设为 10 m，LW 同时采用 L 和 W 的设置。每个条件内，保留的模型使用配对的任务生成与外生轨迹。各批次的训练记录、逐回合结果和配置按[实验索引](logs/experiment_batches.json)定位。

## 当前证据与待完成工作

| 问题 | 已有证据与适用范围 |
| --- | --- |
| 结构排序能否推广到其他训练 seed | 原 D 与 D-Shared 在 seed42、43、44 的对照中出现完成率排序变化 |
| 服务裕量门有无增益 | 服务裕量版与 D-Shared 在 LW 的按时完成率均为 57.34%，完成任务加权时延高 6.37 ms。结果覆盖 seed42 开发对照 |
| EDF 的收益来自哪里 | 2×2 消融显示裕量筛选在两种改选范围下均提高完成率。4 UAV 同候选 LLF 对照单独检验排序。非负裕量 EDF 的上界补评沿用既有场景，两种环境的完成率差区间均跨零 |
| 重训后能否独立改善选队 | 已完成 4 UAV B、seed42 的双限制 EDF 四组对照。新权重关闭规则比原 D-Shared 高 0.50 个百分点，配对区间跨零。同一新权重开启规则时多完成 50 个任务。只保留裕量版的证据来自普通模型权重上的推理改选 |
| 扩到 6 UAV 后的表现 | 两种环境均使用各自训练的 seed42 权重。裕量 EDF 相对原策略在 B、LW 分别提高 1.72、5.50 个百分点。相对直接 EDF，B 的配对区间跨零，LW 的配对区间高于零 |

早期 LW 批次的运行状态文件记录了调度停止的原因。原 D 的 8k 目录保存用户暂停记录，调度器在检测到已有目录后退出。原 D 随后在独立目录完成从零连续训练，并在 LW 下与 D-Shared 做了配对评估。[早期批次运行状态](logs/complexity/cfc-qmix/lw-seed42-v1/run_state.json)

最终留出测试待方法、超参数和选模规则冻结后另行登记，候选基线和最终规模待确认。非负裕量 EDF 的新场景复核、6 UAV 多 seed 验证和 8 UAV 扩展留待后续决定。`0–10` 裕量 EDF 的训练开关复测暂缓。[统计与复现边界](sections/6_discussion_limitations_template.md#统计与复现边界) · [阶段性结论](sections/7_conclusion.md)

**GitHub 版本快照（2026-12-01）**　发布当前源码、测试、论文章节和精简实验凭证。GitHub 快照可用于核对规则、配置与逐场景结果。正式模型及完整原始流留在本地实验工作区。[发布分支](https://github.com/lijing666743/LJ/tree/codex/project-state-20261201) · [发布说明与文件清单](logs/.repro/metadata/publication/20261201_current_state/README.md)

## 查找数据与本地复核

| 入口 | 用途 |
| --- | --- |
| [实验批次索引](logs/experiment_batches.json) · [存留数据清单](sections/5_results_template.md#retained-data-index) · [CPU 选队批次索引](sections/5_results_template.md#cpu-edf-experiment-index) | JSON 的 `current_inventory` 记录 12 月 1 日存留档案，`inventory` 保留 11 月 27 日历史口径。CPU 选队各批协议和结果见第 5 章 |
| [原始文件索引](logs/experiment_file_index.csv) · [文件来源与校验值](logs/experiment_catalog.json) · [清理回执](logs/.repro/metadata/cleanup/20261201_residual_and_ungated_dual_gru_retirement.json) | 历史索引与目录记录原路径及归档校验值，清理回执登记已移除的专属文件 |
| [sections/](sections/) | 论文的 0–7 章。方法放第 3 章，评估口径放第 4 章，实跑数据的分析放第 5 章 |
| [src/](src/) · [main.py](main.py) · [tests/](tests/) | 环境、模型、训练评估实现、统一入口和回归测试 |
| [logs/](logs/) · [plots/](plots/) | 实验记录、配置和检查点在 `logs/`，训练与评估图表在 `plots/` |
| [AGENTS.md](AGENTS.md) · [.gitignore](.gitignore) | 仓库协作约定与 Git 忽略规则。历史盘点原稿见[归档版本](logs/.repro/metadata/local_backups/log_support_20261123/maintenance/project_consistency_20261102/review_branch/sections/results/20261102_EXPERIMENT_INVENTORY_VERIFIED.md) |

**本地目录整理（2026-11-26）**　JetBrains 的 `.idea/` 含编辑器工作区与检查配置，已移入本地归档。清单记录六个文件的原路径、归档路径和 SHA-256。[IDE 设置归档清单](logs/.repro/metadata/cleanup/20261126_root_organization/manifest.json)

**本地磁盘整理（2026-12-01）**　对 C 基线的 6 份历史训练日志及其 6 份平铺副本进行 NTFS 就地无损压缩，合计释放约 9.8 GiB。保留原路径并逐份核验 SHA-256。[磁盘整理记录](logs/disk_space_cleanup_20261201.json)


**LW 数据与源码归档（2026-11-26）**　保留原 D 的训练指标及与 D-Shared 的配对评估，以及服务裕量感知双 GRU 的隔离源码。[历史归档索引](logs/experiment_catalog.json)

`logs/.repro/` 保存冻结源码、历史资料和原始配置路径所需的目录。旧命令可通过[兼容入口](src/maintenance/run_with_original_paths.py)临时恢复路径。

在项目根目录运行以下 PowerShell 命令可校验冻结的 C、D 源码。

```powershell
& 'D:/Miniconda/python.exe' -B -m src.maintenance.run_with_original_paths -- 'D:/Miniconda/python.exe' -B -m src.frozen_runtime --verify-only
```

**历史项目快照（2026-11-28）**　快照保存发布时的源码、测试、论文章节、配置、图表和精简实验凭证。本地档案以 12 月 1 日的存留清单为准。[LJ 历史快照](https://github.com/lijing666743/LJ/tree/codex/project-state-20261128)

## 论文章节

[0 摘要](sections/0_abstract_keywords.md) · [1 引言](sections/1_introduction.md) · [2 系统模型](sections/2_system_model.md) · [3 方法](sections/3_methods.md) · [4 实验协议](sections/4_experimental_protocol.md) · [5 实验结果](sections/5_results_template.md) · [6 讨论与局限](sections/6_discussion_limitations_template.md) · [7 阶段性结论](sections/7_conclusion.md)

论文说明直接补入对应的 0–7 章。方法与结果临时稿已并入各章，原稿和校验值移入复现档案。[迁移清单](logs/.repro/metadata/publication/20261126_sections_consolidation/manifest.json)

<!-- d-event-four-cell-seed42-complete:e6ec5b593c6ac7dd7631959836389c74fa85d2e8287e627b4f40f0a582b2b72b -->
<!-- d-lr-seed42-40k-complete:f6083a14365b36ce8a118b3b2e9b9ebf400defa66ce66b4e743fc7f3ba178ece -->
<!-- d-shared-seed42-8k:85686000a6e8653f11fec09e5a8da7c0c37cc99f2236c169eec18c9d28d0025d -->
