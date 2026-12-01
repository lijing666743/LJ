# 引言

## 1.1 研究背景

无人机在协同作业中持续产生有时限的计算任务。任务留在源节点时，完成时间受本地队列和算力约束。卸载到另一架 UAV 可以利用远程计算资源，同时会增加等待传输和远端排队的时间。移动、遮挡及干扰改变可用链路，先前有效的任务去向也会随队列状态和资源占用而变化。因此，协同卸载需要同时考虑任务绑定、无线发送和 CPU 服务，并用任务截止期衡量调度结果。[系统模型](2_system_model.md)

## 1.2 研究问题

本项目研究单跳 U2U 协同卸载中，同一架 UAV 的本地与各来源远端 CPU 队列竞争时，推理阶段怎样改选队列，让更多任务按时完成，并衡量时延与能耗的变化。现行规则以普通 D-Shared 为主要骨干。在模型选择使用 CPU 后，以峰值算力估算合法备选队首的计算裕量，将 `0–10` 时隙内的备选与模型原选项一起按最早截止时间优先（EDF）排序。各队列内部沿用 EDF，保留模型的空闲决定，改选后采用新队列的最高评分合法频率。[规则定义](3_methods.md#cpu-cross-queue-rules)

在离散时隙内，任务被绑定到一个计算节点，通信和计算分别在跨时隙队列中执行。CFC-QMIX 的 Route 决策负责选择任务去向，其他动作参与传输与计算资源编排。开发对照中，D-Shared 让各决策使用共同表示，原 D 分别编码 Main 与 Route。

LW 的服务裕量感知双 GRU 让 Main 和 Route 共用空间表示、分别维护历史，并用候选目的地的截止风险调节 Route 更新门。[模型与公式](3_methods.md#lw-cfc-architecture)

保留的结构对照考察不同骨干在相同训练预算与共同评估场景下的按时完成率、过期、能耗和时延。B、L、W、LW 的冻结筛查用已有权重观察跨场景表现。4 UAV 的 LW 匹配重训用于观察模型在目标环境学习后的表现。[开发基线](5_results_template.md#b-development-comparison) · [复杂度筛查](5_results_template.md#4-uav-复杂度筛查)

CPU 选队实验比较直接跨队列 EDF、双限制 EDF 和只保留计算裕量的 EDF。4 UAV 机制补评固定候选生成、峰值裕量估算和频率选择，比较截止时间排序与同候选最小裕量优先（LLF），并单独检验去掉裕量上界的影响。6 UAV 的 B 和 LW 四组对照均含标准跨队列 LLF，其候选范围和裕量估算与同候选 LLF 有别。早期双限制版另有训练采样和推理开关对照，用于区分旧权重直接加规则的收益、重训增量和新权重独立选队的表现。[双限制版训练开关对照](5_results_template.md#b-shared-edf-training-native-evaluation-seed42) · [规则与批次索引](5_results_template.md#cpu-edf-experiment-index)

## 1.3 当前工作和证据范围

1. 实现多 UAV 仿真及本地、规则和学习型对照。存留的配置、训练记录、检查点和逐场景结果可按批次追溯。[保留的实验数据](5_results_template.md#retained-data-index)
2. 在共同开发场景对照原 D 和 D-Shared，检查不同训练 seed 下的结构排序，并用独立批次追溯 Event-Q、TX-Pair 和责任 TD 的辅助训练证据。[基线与辅助消融](5_results_template.md#早期基线与辅助损失消融)
3. 在同一 4 UAV 规模下设置基准 B、负载压力 L、链路压力 W 和联合压力 LW，完成冻结模型筛查。D-Shared、原 D 和服务裕量感知双 GRU 已完成 LW seed42、40k 从零训练，并在 10 个共同开发场景完成配对冻结评估。
4. 对已保存的 LW 训练回放做时序记忆和服务裕量诊断，区分同一输入下的决策敏感性、门控行为和闭环任务完成结果。[回放诊断](5_results_template.md#lw-memory-results)
5. 基于既有检查点完成 CPU 选队规则的匹配比较，在 B 和 LW 开发场景复核双限制 EDF，并完成 B 场景 seed42、40k 的独立重训。四组冻结评估分别记录两套权重在开启与关闭外部跨队列改选后的结果。[查表覆盖消融](5_results_template.md#cpu-edf-coverage-ablation) · [四组冻结评估](5_results_template.md#b-shared-edf-training-native-evaluation-seed42)
6. 固定双限制 EDF 及三个旧 D-Shared 检查点，在 4 UAV 的 B 与 LW 各 30 个独立场景比较原策略、直接 EDF、双限制 EDF 和服务收益改选。B 用于主验证，LW 用于联合压力复核。[首轮独立冻结测试](5_results_template.md#cpu-edf-independent-four-uav)
7. 在开发场景消融本地与远端改选限制和计算裕量筛选，再用独立登记的 B、LW 各 30 个新场景，复核只保留裕量的 EDF 相对双限制、直接 EDF 和原策略的按时完成率、时延与能耗。[选队限制消融](5_results_template.md#cpu-edf-factorial) · [独立复核](5_results_template.md#cpu-edf-margin-independent)
8. 用原双路径 D 的三份已验收权重，在同一批场景复核只保留裕量的 EDF，比较两个网络骨干各自使用规则后的完成率增益和资源代价。[跨结构冻结复核](5_results_template.md#cpu-edf-original-d-transfer)
9. 沿用 4 UAV 裕量 EDF 独立复核的场景和权重，完成同候选 LLF、非负裕量 EDF 的机制补评，两组共新增 360 个冻结回合。[机制补评](5_results_template.md#cpu-edf-mechanism-comparison)
10. 在 6 UAV B 和 LW 各从零训练一份普通 D-Shared，训练时由模型选队。每种环境用各自的 seed42、40k 最终权重，在组内相同的 30 个场景冻结比较原策略、直接跨队列 EDF、只保留裕量 EDF 与标准跨队列 LLF。[6 UAV B 结果](5_results_template.md#six-uav-b-edf-plan) · [6 UAV LW 结果](5_results_template.md#six-uav-lw-matched)

模型比较使用各批次保存的实际运行配置和评估场景。共同开发场景与早期 B、LW 复核用于选型。双限制版和只保留裕量版各有一套预登记的 4 UAV 独立评估场景，主证据来自只保留裕量版的独立复核，原 D 的跨结构复核与机制补评沿用该批场景。6 UAV 的证据覆盖 B 和 LW 的单训练 seed 匹配对照。最终留出测试待方法、超参数与选模规则冻结后另行登记。训练 seed、轨迹配对和统计口径见对应协议。[实验批次及现存检查点](../logs/experiment_batches.json) · [规则与扩展批次索引](5_results_template.md#cpu-edf-experiment-index)

## 1.4 全文安排

第 2 章定义系统、任务队列和资源约束。第 3 章给出模型与动作接口。第 4 章记录仿真和实验的冻结基础契约，后续开发批次的预算与场景以对应运行配置为准。第 5 章汇总已验收结果，第 6 章说明结果的适用范围，第 7 章给出阶段性结论。
