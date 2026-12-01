# 结论

> 更新于 2026-12-01，使用截至 11 月 30 日验收的结果。[实验结果](5_results_template.md) · [讨论与局限](6_discussion_limitations_template.md)

当前主线采用普通 D-Shared 权重，在推理时以 `0–10` 时隙的峰值计算裕量筛选备选 CPU 队首，再按截止时间选队。以 4 UAV 三份 B 训练权重为主验证，B 和 LW 各用 30 个独立场景。相对原策略，裕量 EDF 分别多按时完成 320、644 个任务，完成率提高 2.97、3.98 个百分点。相对直接跨队列 EDF，完成率分别提高 1.15、5.16 个百分点。四项 95% 配对区间均高于零。与原策略相比，两组共同完成任务的平均时延分别增加 23.87、46.36 ms，单位完成能耗均下降。[规则定义](3_methods.md#cpu-cross-queue-rules) · [4 UAV 主验证](5_results_template.md#cpu-edf-margin-independent)

在 20 个共同开发场景中，seed42 的 D-Shared 按时完成率点估计高于原 D 和 CA-GAT-MAPPO。原 D 与 D-Shared 的完成率排序随训练 seed 变化，结构比较的结论仍限定在相应训练条件和评估场景。[共同开发场景](5_results_template.md#b-development-comparison)

4 UAV 冻结复杂度筛查中，提高任务负载增加了过期任务。D-Shared 在四种条件下的完成率点估计均高于原 D。LW 匹配训练后，服务裕量感知双 GRU 与 D-Shared 的按时完成率均为 57.34%，差值的场景配对区间跨零。服务裕量版的完成任务加权时延高 6.37 ms，证据仍限于 seed42 的 LW 开发场景。[LW 结果](5_results_template.md#lw-service-margin-results) · [结构讨论](6_discussion_limitations_template.md#lw-structure-discussion)

共同 B 开发场景中，带筛选的同条件 EDF 相对直接跨队列 EDF 在原 D 和 D-Shared 上分别提高 2.05 和 1.90 个百分点。这组结果衡量整套改选条件的效果。B 训练的 D-Shared 旧权重加双限制 EDF，在新 B 和新 LW 开发场景中相对原策略分别提升 3.20 和 2.86 个百分点，三个训练 seed 均受益，共同完成任务的平均时延也均增加。[选队范围对照](5_results_template.md#b-cpu-edf-restriction-contrast) · [CPU 选队与重训讨论](6_discussion_limitations_template.md#cpu-edf-discussion)

在 B 场景 seed42 的双限制 EDF 四组冻结评估中，原 D-Shared、旧权重加规则、新训权重加规则和新训权重关闭外部规则的完成率分别为 71.63%、75.16%、74.23% 和 72.14%。关闭规则时，重训的 +0.50 个百分点增量的配对区间跨零。同一新权重开启规则时，完成率增加 2.10 个百分点。该训练对照覆盖双限制版及这一组 B 开发场景。[四组冻结评估](5_results_template.md#b-shared-edf-training-native-evaluation-seed42)

4 UAV 首轮独立测试中，双限制 EDF 在 B 与 LW 的按时完成率为 77.43% 和 55.94%。相对原策略分别高 2.46 和 3.07 个百分点，相对直接跨队列 EDF 分别高 1.38 和 4.65 个百分点，配对区间均高于零。相对原策略的完成率收益伴随共同完成任务的时延上升和单位完成能耗下降。[首轮独立测试](5_results_template.md#cpu-edf-independent-four-uav)

开发场景的 2×2 消融确认 0–10 时隙计算裕量筛选的正向贡献。随后用新的 B、LW 各 30 个独立场景复核，只保留裕量的按时完成率分别为 76.29% 和 59.60%，相对双限制分别提高 0.49、0.72 个百分点，95% 配对区间均高于零。共同完成任务的平均时延分别增加 5.28、11.35 ms，单位完成能耗下降。按完成率优先的 4 UAV 比较采用只保留裕量的 EDF。[选队限制消融](5_results_template.md#cpu-edf-factorial) · [独立复核](5_results_template.md#cpu-edf-margin-independent)

原双路径 D 的跨结构复核中，只保留裕量相对原策略在 B、LW 分别提高 2.10、3.41 个百分点，相对直接 EDF 则提高 0.90、4.72 个百分点，四项配对区间均高于零。当前主线采用推理阶段只保留裕量的 EDF，训练开关证据来自已完成的双限制版对照，训练阶段的版本复测暂缓。[跨结构冻结复核](5_results_template.md#cpu-edf-original-d-transfer) · [已完成的训练开关对照](5_results_template.md#b-shared-edf-training-native-evaluation-seed42)

4 UAV 机制补评固定候选生成、峰值裕量估算和频率选择。EDF 相对同候选 LLF 在 B、LW 的按时完成率分别高 0.92、2.04 个百分点，三个训练 seed 均同向。仅去掉 10 时隙上界，两种环境完成率差区间均跨零，LW 共同完成任务的平均时延减少 6.24 ms。该补评沿用既有场景。非负裕量 EDF 的新场景独立复核留待后续决定。[4 UAV 排序与上界对照](5_results_template.md#cpu-edf-mechanism-comparison)

6 UAV B 的匹配训练与冻结评估表明，单个 seed42、40k 权重上，只保留裕量 EDF 比模型原策略多完成 93 个任务，比标准跨队列 LLF 多完成 143 个任务，完成率分别高 1.72 和 2.64 个百分点，配对区间均高于零。相对直接 EDF 的增量为 0.54 个百分点，区间跨零。[6 UAV B 四组结果](5_results_template.md#six-uav-b-edf-plan)

6 UAV LW 从零训练后，只保留裕量 EDF 在 30 个 LW 场景按时完成 5,089 个任务，完成率为 63.01%，相对原策略、直接 EDF 和标准跨队列 LLF 分别提高 5.50、6.66、13.82 个百分点，三项配对区间均高于零。相对原策略，它在全部 30 个场景均多完成任务，合计净增 444 个，共同完成任务的平均时延增加 67.71 ms，单位完成能耗由 0.39822 降至 0.37112 J。两种 6 UAV 环境的结论各基于一次 seed42 匹配训练，标准 LLF 的比较覆盖完整选队规则。[6 UAV LW 四组结果](5_results_template.md#six-uav-lw-matched) · [规模扩展的局限](6_discussion_limitations_template.md#six-uav-b-discussion)

当前证据用于论文整理。最终留出测试待方法、超参数和选模规则冻结后另行登记。6 UAV 的跨训练 seed 稳定性、非负裕量 EDF 在新场景的表现和 8 UAV 扩展仍待后续决定。[统计与复现边界](6_discussion_limitations_template.md#统计与复现边界)
