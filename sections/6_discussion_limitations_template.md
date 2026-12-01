# 讨论与局限性

> 更新于 2026-12-01。讨论依据为截至 11 月 30 日验收且仍存留的实验数据。[第 5 章实验结果](5_results_template.md) · [存留清单](5_results_template.md#retained-data-index)

## 场景复杂度与泛化

4 UAV 的 B/L/W/LW 冻结筛查中，原 D 和 D-Shared 的完成率都对任务负载增加比对单独改变阴影相关距离更敏感。6 UAV B 和 LW 各自已有普通 D-Shared 匹配训练和四组冻结评估。6 UAV 的多 seed 验证和 8 UAV 扩展留待后续决定。6 UAV B 与 4 UAV B 的单机平均到达率相同，节点配置、系统总到达量、训练权重和评估场景随批次变化，直接比较完成率难以隔离规模影响。[4 UAV 压力筛查](5_results_template.md#4-uav-复杂度筛查) · [6 UAV B 协议](4_experimental_protocol.md#six-uav-b-evaluation-protocol) · [6 UAV LW 协议](4_experimental_protocol.md#six-uav-lw-evaluation-protocol)

<a id="lw-structure-discussion"></a>

## 服务裕量更新门与共享模型的 CPU 调度

4 UAV LW 匹配训练后，服务裕量感知双 GRU 相对 D-Shared 的按时完成数持平，已完成任务的加权时延增加 6.37 ms。比较覆盖 seed42 和 10 个共同开发场景，包含骨干与门控的联合差异。Route 门控只在目的地选择中使用可见估时，闭环完成结果还受传输与计算竞争影响。[门控定义](3_methods.md#route-service-margin-gate) · [LW 对照](5_results_template.md#lw-service-margin-results)

在共享单路径上拦截重复让位后，远端少过期 39 个，但本地完成数下降 44 个，总按时完成数比现有本地优先规则少 9 个。保护确实带来服务机会，按时完成收益仍取决于当前让位双方的可完成性和对后续服务的影响。现有证据支持保留为调度消融，待验证能兼顾两侧队首的评分方式。[重复让位保护对照](5_results_template.md#lw-shared-cpu-repeat-guard)

共享单路径的离线判断显示，控制峰值估算所需时隙、服务裕量与队列类型后，加入连续未获服务时间在 10 个场景中的 9 个改善事实完成结果的预测。峰值裕量接近耗尽的子组有改善点估计，配对区间跨零。后续闭环冻结对照复核了连续等待的额外作用。[CPU 服务历史离线诊断](5_results_template.md#lw-shared-cpu-service-history) · [闭环对照](5_results_template.md#lw-shared-cpu-wait-risk)

将连续等待加入服务收益比较后，相对仅物理信息组多完成 8 个任务，配对区间跨零。带历史的联合规则相对原策略多完成 34 个，时延增加 38.03 ms。随后用同为 B 训练的 seed43、44 既有权重继续冻结复核。[连续等待信息的冻结审查](5_results_template.md#lw-shared-cpu-wait-risk) · [三训练 seed 复核](5_results_template.md#lw-shared-cpu-wait-multiseed)

三训练 seed 的新证据把两部分收益区分开来。仅物理评分相对各自原策略均提高完成率，附加等待历史带来的完成数变化为 +8、-10 和 -4。这提示优先保留仅物理评分并检查时延代价。常规 B 下原始共享结构与原 D 的排序仍随 seed 变化，那组结构对照与本轮 LW 同检查点的调度对照分别解释各自的处理差异。[CPU 评分跨训练 seed 复核](5_results_template.md#lw-shared-cpu-wait-multiseed)

固定物理改选规则迁移到 B 后，D-Shared 在三个训练 seed 上的完成数均提高。时延也同向增加，单位完成能耗在 seed44 略有上升。seed43 加规则后超过原 D 的旧完成数，seed44 的差距收窄至 7 个任务。随后在同一组 B 场景给原 D 应用了同一规则。[B 场景迁移对照](5_results_template.md#b-shared-cpu-physical-transfer) · [两种路径的同规则对照](5_results_template.md#b-d-shared-cpu-physical-matched)

对原 D 加上同一规则后，两种结构各自的平均完成率增益接近，且都付出了时延代价。共享结构只在 seed42 的点估计领先，三 seed 的配对区间跨零。后续若进入正式重训，应围绕调度本身的收益和时延代价设计同预算对照；共享结构的跨 seed 优势仍待新的证据。[两种路径的同规则对照](5_results_template.md#b-d-shared-cpu-physical-matched)

<a id="cpu-edf-discussion"></a>

## CPU 选队规则与重训增量

直接跨队列 EDF 与带筛选的 EDF 使用相同的截止时间排序、空闲决定和合法频率选择。共同 B 开发场景中，带筛选的同条件 EDF 相对直接版在原 D 和 D-Shared 上分别提高 2.05 和 1.90 个百分点，两个配对区间均高于零。这组比较衡量同条件 EDF 整体的效果。后续先消融查表资格，再在 2×2 冻结对照中分别检验本地与远端改选限制和计算裕量筛选。[选队范围对照](5_results_template.md#b-cpu-edf-restriction-contrast) · [规则与批次索引](5_results_template.md#cpu-edf-experiment-index)

旧 D-Shared 权重加双限制 EDF 在 B 和 LW 开发场景各 60 个训练 seed 与场景组合中，分别取得 3.20 和 2.86 个百分点的总体完成率增量，共同完成任务的平均端到端时延增加 21.91 和 35.54 ms。共同完成任务按身份配对，时延变化仍为正。两种条件下单位完成能耗下降，总能耗上升。双限制版与查表版在本批 120 个配对中的动作轨迹和结果一致。这一一致性覆盖已评估场景、训练 seed 和检查点。[B 开发场景复核](5_results_template.md#b-cpu-matched-edf-fresh-validation) · [LW 开发场景复核](5_results_template.md#lw-cpu-matched-edf-fresh-validation) · [查表覆盖消融](5_results_template.md#cpu-edf-coverage-ablation)

B 条件下，seed42 的四组冻结比较使用同一组 20 个开发场景。两套权重都开启规则时，新训权重少完成 22 个任务，完成率差的 95% 场景配对区间为 [−2.41, +0.58] 个百分点。新训权重的完成任务加权时延低 3.85 ms，双方共同完成任务的配对时延差为 +3.76 ms，区间跨零。关闭规则时，新训权重相对原 D-Shared 多完成 12 个任务，差值为 +0.50 个百分点，区间为 [−1.14, +2.01]。该训练方式用改选动作采样，沿用原有 QMIX 学习目标。独立完成率的点估计变化只能用于判断独立调度效果，模型是否学到了相似的 EDF 选队行为仍需在相同观测下比较动作。[四组冻结评估](5_results_template.md#b-shared-edf-training-native-evaluation-seed42)

同一新训权重开启外部 EDF 后多完成 50 个任务，完成率提升 2.10 个百分点，配对区间为 [+0.89, +3.29]。共同完成任务平均时延增加 22.12 ms。评估只有一个训练 seed，配对区间反映给定权重下的场景差异。双限制版的训练采样证据限于本组，当前主线使用普通 D-Shared 权重加 `0–10` 裕量 EDF 做推理调度。[四组逐场景数据](../logs/b_shared_edf_native_validation_seed42_20261128_by_scene.csv) · [主规则的独立复核](5_results_template.md#cpu-edf-margin-independent)

## 独立测试的收益与代价

在 4 UAV 首轮独立测试中，双限制 EDF 相对原策略与直接 EDF 的配对完成率优势在 B 和 LW 都为正。相对原策略，完成更多任务伴随共同完成任务时延上升和总能耗上升。相对直接 EDF，两种环境的共同完成任务时延和单位完成能耗均更低。在负载与链路压力并存的 LW 中，直接 EDF 的完成率低于原策略，两项筛选组合使用时的完成率高于原策略。[首轮独立冻结测试](5_results_template.md#cpu-edf-independent-four-uav)

随后在开发场景做的 2×2 消融显示，计算裕量筛选在两种改选范围下均有正向完成率贡献。仅保留裕量筛选时，B 的完成率进一步提高，LW 的点估计也提高但区间跨零。[选队限制消融](5_results_template.md#cpu-edf-factorial)

在裕量 EDF 的 4 UAV 独立复核中，相对原策略，B 和 LW 各多按时完成 320、644 个任务，共同完成任务的平均时延增加 23.87、46.36 ms。两种环境的总能耗上升，单位完成能耗下降。相对双限制 EDF，两种环境的完成率均进一步提高。LW 相对双限制多完成的任务主要集中在 21–50 时隙截止预算组，51 时隙及以上组净少完成 11 个。[只保留裕量的独立复核](5_results_template.md#cpu-edf-margin-independent)

同场景跨结构复核中，原双路径 D 使用同一规则后也在 B、LW 取得更高的完成率，并承担相对原策略的共同任务时延增量。D-Shared 的规则增益点估计更大，两种骨干的规则增益差在 B 与 LW 的区间均跨零。证据覆盖 4 UAV、两种评估环境及两类各三份 B 训练权重。已有训练开关结果适用于 B、seed42 的双限制 EDF，单独关闭规则时的训练增量仍不确定。[跨结构冻结复核](5_results_template.md#cpu-edf-original-d-transfer) · [已完成的训练开关对照](5_results_template.md#b-shared-edf-training-native-evaluation-seed42)

在首轮独立测试中，双限制 EDF 相对原策略的净完成收益集中在截止预算 50 时隙及以内，较长预算组的完成数下降。LW 的远端队列承担了较大的 CPU 能耗增量，并伴随更多远端绑定任务完成。绑定由调度策略决定，因此实际绑定组用于描述闭环资源分配结果。截止预算在任务到达时确定，可用于比较同一外生任务分组下的收益。[截止预算与实际绑定分组](5_results_template.md#cpu-edf-independent-subgroups)

在 4 UAV 的补充机制对照中，沿用同一候选生成规则和峰值算力裕量估算，把 EDF 的截止时间排序换成 LLF 的裕量排序后，B 和 LW 分别少按时完成 99 和 330 个任务，三个训练 seed 均同向。只去掉 10 时隙上界时，B 和 LW 的完成率差区间均跨零，但 LW 共同完成任务平均时延减少 6.24 ms，区间为 [−9.75, −2.77] ms。该补评复用原来的场景，新规则的独立验证需要另行登记场景。[排序与裕量上界对照](5_results_template.md#cpu-edf-mechanism-comparison)

<a id="six-uav-b-discussion"></a>

## 6 UAV B 与 LW 的调度收益

在 6 UAV B 的同权重配对中，只保留裕量 EDF 相对原策略多按时完成 93 个任务，完成率提高 1.72 个百分点，95% 配对区间为 [+1.07, +2.45]。两组共同完成任务的平均时延增加 24.12 ms，单位完成能耗由 0.40636 降至 0.39683 J/任务。相对直接 EDF，完成率点估计增量为 0.54 个百分点，区间跨零。[6 UAV B 配对结果](5_results_template.md#six-uav-b-edf-plan)

只保留裕量 EDF 相对标准 LLF 多按时完成 143 个任务，完成率提高 2.64 个百分点，95% 配对区间为 [+1.63, +3.70]。6 UAV B 和 LW 都使用标准 LLF，按各队列最高评分的合法频率估算裕量，并排序全部合法队首。该差值同时包含候选范围、裕量估算和排序方式的差异。排序本身的证据来自 4 UAV 同候选 LLF 对照。[4 UAV 机制对照](5_results_template.md#cpu-edf-mechanism-comparison) · [6 UAV B LLF 冻结汇总](../logs/b_shared_six_uav_b_seed42_40k_20261130_llf_summary.json)

在 6 UAV LW 从零训练后，只保留裕量 EDF 在 30 个场景中均比原策略多完成任务，合计多按时完成 444 个。直接 EDF 和标准 LLF 的完成率均低于原策略，只保留裕量 EDF 相对直接 EDF 提高 6.66 个百分点。这一对照支持在本批联合压力场景保留候选筛选。相对原策略，裕量 EDF 的单位完成能耗下降，总能耗增加 38.88 J，共同完成任务时延增加 67.71 ms。6 UAV B 和 LW 都使用 seed42，各自的配对区间反映场景变异，跨训练 seed 的稳定性仍待检验。[6 UAV LW 配对结果](5_results_template.md#six-uav-lw-matched)

## 统计与复现边界

旧场景 1042–1046、20 个共同开发场景 2026103100–2026103119、复杂度筛查及早期 B、LW 场景均用于开发比较。双限制 EDF 和只保留裕量 EDF 的两轮独立复核各自预登记了 B、LW 各 30 个场景。原 D 的跨结构复核沿用第二轮的场景，以便配对比较。配对控制外生任务与环境轨迹差异。三 seed 的 D-Shared 与 D 已出现完成率差变号。责任 TD 相对关闭的效果在两个 seed 同向，相对均分即时标签的差幅波动较大。

筛选条件的 2×2 消融已在开发场景完成，两轮 4 UAV 独立评估使用各自登记的配置和场景，区间同时重采样训练 seed 和场景。4 UAV 机制补评沿用第二轮场景。6 UAV B、LW 各 30 个场景用于规模扩展，各自按场景配对重采样。最终留出测试待方法、超参数和选模规则冻结后另行登记，最终规模及纳入的基线待确认。已有记录可按模型结构、训练 seed、规则版本和评估协议追溯。[现存实验批次](../logs/experiment_batches.json) · [规则与扩展批次索引](5_results_template.md#cpu-edf-experiment-index)
