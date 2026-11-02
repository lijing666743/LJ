# 多 UAV 协同卸载与任务调度

<!-- final-inference-backup-scope-20261102 -->
2026-11-02，已完成[17个最终模型备份审计](sections/results/20261102_MODEL_BACKUP_AUDIT.md)，[公开清单](metadata/audits/model_backup/20261102_MODEL_BACKUP_MANIFEST.json)保存逐模型身份与摘要：17个原始final.pt共16.05GiB，SHA256、ZIP及配置/训练/既有评估身份核对均为17/17通过。当前尚未复制到独立备份介质；C的三个36k恢复点原位保留。76文件、51.91GiB的完整续训备份不再是当前必做任务。此次同步仅涉及文档、公开清单和核验回执，不上传模型，不启动训练或评估；原始实验身份与历史记录保留。

<!-- publication-current-state-20261102 -->
截至2026-11-02，已核对现行10种40k学习配置、17个完整训练实例，累计680000真实训练步；全部已授权训练已结束，下一阶段尚未启动。实验数据按训练seed、评估场景及真实预算分别记录。

本次保存源码、配置、测试、研究材料和紧凑原始结果；训练大模型、完整训练流及本机私有资料继续保留在本地。发布清单和校验见[当前快照说明](docs/reproduction/CURRENT_SNAPSHOT_20261102.md)及[发布记录](metadata/publication/20261102_current_state/README.md)。它们说明普通Git的保存范围和恢复边界。

| 需要查看 | 入口 |
|---|---|
| 一共做过哪些实验、真实完成情况 | [已核对完整清单](sections/results/20261102_EXPERIMENT_INVENTORY_VERIFIED.md) |
| 按实验查配置、原始记录和验收 | [实验总入口](sections/experiments/README.md) |
| 全部消融比较与保留建议 | [综合比较](sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md) |
| 后续实验安排（尚未执行） | [下一阶段计划](sections/planning/20261102_NEXT_EXPERIMENTS_PLAN.md) |
| 最新两训练seed三组信用对照 | [六模型最终CSV](dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv) |
| 源码、环境和论文材料 | [目录指南](docs/DIRECTORY_GUIDE.md) · [环境说明](environment/README.md) · [研究材料](sections/README.md) |
| 文件整理及检查点保留范围 | [整理回执](metadata/cleanup/20261102_repository_cleanup/README.md) · [保留方案](sections/planning/20261102_CHECKPOINT_RETENTION_OPTIONS.md) |

<!-- experiment-inventory-verified-20261102 -->
17个最终40k模型的本地存在性、训练汇总及相关状态已核对。旧605任务开发评估与新20场景2373任务验证分开比较；工程短步、冻结诊断及重复复用的旧结果不计作新训练。两训练seed的结果只作描述性证据。

<!-- ablation-drawing-stopped-20261102 -->
按用户要求，消融图重绘已经停止，本轮新图、预览及附属导出均已撤回。旧三批汇总图也已按此前清理要求移除；原始数据、日志及保留模型不受影响，后续绘图等待用户确定清单。历史进度中“已生成图”的描述仅代表当时状态。

<!-- repository-entry-20261102 -->
本地已清理16份PPTX及专属文件、缓存和空目录，完成相同内容文件去重；按确认范围退役72个早期周期检查点，累计释放约38.17GiB文件内容。40k最终模型、36k恢复点及32个续训依赖的阶段结束模型保留，原始记录、阶段评估和趋势CSV保留。发布不移动、改写或删除这些实验文件。

<details>

<summary>历史宏观进度（按记录日期阅读）</summary>

下列旧状态和预算只代表当时阶段；已清理PPT不再是当前仓库入口。

<!-- all-ablations-review-and-plan-20261102 -->

2026-11-02，已完成[全部消融综合比较与保留判断](sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)及[下一阶段实验安排](sections/planning/20261102_NEXT_EXPERIMENTS_PLAN.md)，补入均分TD和两seed三组责任信用结果，区分完整消融、取消/退役历史、冻结诊断及未做方案。76个开发检查点与120条独立验证记录回核一致，12项分析测试及数据/图表/链接核对通过，新增4组PNG/SVG/PDF比较图。建议共享结构作优先候选，暂留legacy LR、责任TD与事件Q，双路径退为参照、TX降低贡献权重；先补同场景结构/强基线桥接，再考虑seed44三组120k及压力验证。Physical和Route整包仍未完成；本次仅分析与规划，未启动任何新训练、评估或自动任务，既有产物保留。

<!-- credit-evidence-off43-completed-20261101 -->

2026-11-01北京时间21:18:31，责任TD关闭seed43已完成40000真实步、80回合、1249更新，最终训练验收、20场景CPU冻结评估（网络更新0、训练调用0）及六模型比较全部PASS；原生会话10646已实际退出0，活动子进程为空、锁已释放。已只读核对120条保存的冻结记录、manifest/receipt/汇总与[最终CSV](dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv)，本轮仅新增OFF43的20条，其余100条复用；前链80k完成证据仍有效。固定40k的两seed三组最终表及效果判断已在原聊天展示：责任ON相对OFF的完成数差分别为+50、+51，相对均分分别为+72、+2，仅作描述性证据，特定归因优势尚未稳定复现。三组seed43的120k授权预算结束，小时通知已删除，不自动追加任何实验；旧源码、配置、模型与科学结果保留。

<!-- credit-evidence-off43-launched-20261101 -->

2026-11-01北京时间12:09:44，[责任TD关闭seed43](sections/methods/credit_evidence_off43_20261101.md)通过191项回归及5个子测试、140份旧配置身份、三种监督模式实际冻结/当前状态精确重现、CPU/CUDA完整恢复、四项跨模式拒绝及冻结比较/缓存验收后，已在唯一原生会话10646实际启动从零40k生产训练。监督器初始PID23292、训练子PID12576，动态身份与进度见[运行状态](metadata/audits/credit_evidence/20261031_off43/run_state.json)及[实际启动](metadata/audits/credit_evidence/20261031_off43/launch_validation.json)。本组仅关闭责任TD辅助优化，保持旧科学核心、配置与结果，保留4k恢复检查点、仅最终20场景冻结评估，并与旧五模型保存结果作六行比较；原聊天小时任务已切换为本组严格只读跟进，三组seed43总预算120k到此为止。

<!-- credit-evidence-off43-implementation-20261101 -->

2026-11-01，前链完成并展示最终表后的下一次小时触发已开始[责任TD关闭seed43](sections/methods/credit_evidence_off43_20261101.md)独立工程准备。499份现有源码/配置/测试已冻结，已补充OFF零优化指标验收与单次从零训练、最终冻结及六模型比较的独立监督流程；正在执行实际回归、旧行为精确重现及CPU/CUDA恢复等启动门槛，尚未启动生产。仅增加原授权OFF43的40k，保持旧科学核心、配置和全部结果不变。

<!-- credit-evidence-first-pair-completed-20261101 -->

2026-11-01北京时间10:48:27，责任ON43与均分TD43首对已全部完成：各40k/80回合/1249更新、各20场景最终冻结验证及五模型比较均PASS，恢复执行器原生会话68717实际退出0、训练锁释放。已逐项核对100条保存的学习策略记录、来源验收与[最终CSV](dashboard_logs/credit_evidence/20261031/matched_pair_all_models.csv)，并在原聊天展示固定40k五行表；本次验收修复新增训练0。责任TD相对均分TD在seed42多完成72个、seed43仅多2个，现阶段仅作描述，不认定稳定优势。已保存[前链完成衔接证据](metadata/audits/credit_evidence/20261031_off43/predecessor_completion_evidence.json)，OFF43尚未实施，依约在下一次小时触发时开始独立工程准备；三组seed43总预算仍为120k。

<!-- credit-evidence-validation-repair-20261101 -->

2026-11-01，用户已授权继续处理均分TD seed43的训练验收故障。已定位为验收器把加权浮点单位标记严格比较为1所致，最大舍入偏差约6.7×10^-16；仅修正验收容限，学习源码、配置、模型和原始记录保留。353份修复前源码/配置及失败现场已冻结，49项回归检查及原36k/40k完整状态实际验收全部通过，确认均分TD43已完成40k/80回合/1249更新。北京时间10:39:35已在唯一原生会话68717启动零训练恢复执行器，只补缺失的最终20场景CPU冻结评估与五模型比较，新增训练预算为0；见[实际启动核验](metadata/audits/credit_evidence/20261031/recovery_20261101/launch_validation.json)。原聊天每小时通知已切换跟随恢复链；OFF43仍待两臂80k全部验收、比较、执行器退出及最终表展示后衔接。

<!-- credit-evidence-off43-conditional-20261031 -->

2026-10-31，用户已同意在现有责任ON/均分TD的seed43两组结束后补齐[责任TD关闭seed43](sections/planning/20261031_OFF43_AUTOSTART.md)：新增从零40k，三组seed43总计划120k。已登记独立条件授权、配置和等待状态，7项配置/合同检查通过，保持在跑的80k监督器、全部src源码与旧合同不变；两组训练/冻结验证/比较PASS、监督器退出及最终表展示后，再实施并工程验收OFF执行流程。原聊天小时任务已更新为条件衔接，当前不并行启动OFF，也不扩展seed44或其他消融。

<!-- credit-evidence-launched-20261031 -->

2026-10-31北京时间16:23:44，[责任信用独立验证与首对重复](sections/methods/credit_evidence_20261031.md)已通过141项测试及5个子测试、三个旧模型已知场景精确重现、两臂CPU/CUDA完整恢复及四项隔离跨模式拒绝，在唯一原生会话90388实际启动。当前先执行三个既有模型各20个新场景的CPU冻结验证，验收通过后自动串行开展责任ON与均分TD的seed43各40k；本批新增训练合计80k，保留4k恢复检查点且仅最终冻结评估。已恢复本聊天每小时整点只读汇报，旧结果全部保留，后续重复与鲁棒性根据本波结果分阶段衔接。见[实际启动核验](metadata/audits/credit_evidence/20261031/launch_validation.json)及[运行状态](metadata/audits/credit_evidence/20261031/run_state.json)。

<!-- credit-evidence-authorized-20261031 -->

2026-10-31，用户已要求按[后续证据规划](sections/planning/20261031_RESPONSIBILITY_EVIDENCE_NEXT_STEPS.md)推进，开始[责任信用独立验证与首对重复](sections/methods/credit_evidence_20261031.md)：先用三个现有seed42最终模型验证20个新场景，再串行执行责任ON与均分TD的seed43各40k，首批合计80k。335份旧源码/配置已冻结，140项测试及5个子测试通过，当前仍在已知场景重现与CPU/CUDA工程验收，尚未启动新生产训练。保留4k恢复检查点、仅最终冻结评估并沿用每小时汇报；后续重复与鲁棒性分阶段衔接，Physical、Route整包及规模扩展暂缓。

<!-- responsibility-next-steps-20261031 -->

2026-10-31，已根据共享责任ON/OFF/均分三组最终结果430/415/412更新[后续证据规划](sections/planning/20261031_RESPONSIBILITY_EVIDENCE_NEXT_STEPS.md)：优先现有模型的独立验证，再补责任ON与均分的匹配训练seed；建议首对80k，核心两组三seed剩余160k、完整三组剩余240k，均已扣除完成的Uniform42。Physical、Route整包及规模重训练后移。当前仅制定方案，未启动新训练/评估或恢复自动任务。

<!-- shared-uniform-credit-complete:302a3c5d178bef9bb286cb509ff0ef0c9eea71abfe6d02cdf38965d381187e3c -->

Shared均分信用TD seed42从零40k训练、最终单点20条冻结评估及三组信用比较已验收。中途未评估，周期检查点保留；本轮均分信用对照预算结束，不增加seed或其他实验。见[最终比较](metadata/audits/ablations/20261030_shared_uniform_credit/shared-uniform-credit/stage_040000/04_comparison.json)。

<!-- shared-uniform-credit-launched-20261030 -->

2026-10-30北京时间17:28:56，共享均分信用TD对照已通过245项测试及5个子测试、110份旧配置身份、八类旧实际短轨迹、CPU/CUDA完整恢复与最终单点评估/缓存验收，在唯一原生长会话33853启动seed42从零40k CUDA训练。仅替换个体辅助TD的即时奖励标签，原奖励、责任归因及其他监督保留；无中途冻结评估，4k恢复检查点保留。每小时通知已启用，完成后在本聊天核对并展示责任on/off/均分三组效果；不扩展其他seed或实验。见[实际启动](metadata/audits/ablations/20261030_shared_uniform_credit/launch_validation.json)、[方法与边界](sections/methods/shared_uniform_credit_ablation.md)。

<!-- shared-uniform-credit-authorized-20261030 -->

2026-10-30，已按用户授权开始[共享结构均分信用TD对照](sections/methods/shared_uniform_credit_ablation.md)：本轮仅新增seed42从零40k，与既有共享责任on/off组成三组，判断特定责任标签是否优于通用局部TD辅助信号。306份旧源码/配置已冻结，当前处于实现与工程验收；尚未启动生产训练。保留周期恢复检查点，仅最终40k评估，每小时汇报，训练结束核对真实结果后分析效果；不扩充其他seed或实验。

<!-- shared-responsibility-contribution-positioning-20261030 -->

2026-10-30，已结合责任目标源码与相关原始论文形成[共享主结构与责任TD贡献定位](sections/results/20261030_SHARED_MAIN_RESPONSIBILITY_NOVELTY.md)：建议优先复核共享主配置，将任务生命周期责任信用作为待验证贡献候选，明确其与C既有归因规则的继承关系；后续以训练重复、均分信用对照及未见场景区分有效性与原创性。当前仅记录研究建议，未切换默认结构、修改学习配置或启动实验。

<!-- convergence-submission-assessment-20261030 -->

2026-10-30，已结合逐点冻结曲线、训练探索计划及实验方法文献完成[曲线稳定性与投稿准备度判断](sections/results/20261030_CONVERGENCE_AND_SUBMISSION_ASSESSMENT.md)：目前支持前期跃升、后段波动平台的描述，不认定已收敛或异常快速学会；投稿前优先补主配置重复、独立测试与核心贡献/成本证据。本次仅分析，未启动新训练、评估或诊断。

<!-- ablation-review-decisions-20261030 -->

2026-10-30，已补齐最新Shared−Responsibility并复核全部消融：原D与七个完整40k变体、取消的C-Shared、历史摘要及冻结诊断分层汇总，75个检查点/1500条保存记录核对一致，12项数据测试通过，并生成7组PNG/SVG/PDF图表。已形成[作用解释与取舍报告](sections/results/20261030_ABLATION_REVIEW_AND_DECISIONS.md)及[后续实验规划](sections/planning/20261030_NEXT_EXPERIMENTS_PLAN.md)：共享结构作为优先复核候选，先补重复再检验显式关系增强与鲁棒性。当前仅完成已有数据分析与方案整理，未启动新实验；原源码、模型及全部既有结果保留。

<!-- safe-housekeeping-20261030 -->

2026-10-30，已完成安全清理与项目导航整理：仅清除C盘pip下载缓存、项目可再生缓存和空测试目录，模型、实验原始记录、阶段图表及源码配置原位保留；清理后完整性复核通过，并按原验收SHA补回一份原已缺失的PPT成品。查阅[消融实验与项目文件导航](sections/results/20261030_EXPERIMENT_NAVIGATION.md)和[清理记录](metadata/cleanup/20261030_safe_housekeeping/cleanup_report.md)。

<!-- shared-responsibility-complete:1d6287bb4eaaa9fd0457acf499517a8de835b5a0f66cfb6714fb641e810ecaa1 -->

Shared−Responsibility seed42从零40k训练、最终单点20条冻结评估及责任四格比较已验收。中途未评估，周期检查点保留；本轮预算结束，不增加seed或其他实验。见[最终比较](metadata/audits/ablations/20261029_shared_responsibility/shared-responsibility-off/stage_040000/04_comparison.json)。

<!-- shared-responsibility-explicit-recovery-20261029 -->

2026-10-29北京时间22:01，已按用户明确授权修复Shared−Responsibility的系统更新重启中断，并从原4k检查点精确恢复同一seed42训练。12项恢复测试与生产CUDA零步/零更新完整恢复通过，学习源码和配置身份不变；独立后台监督器接管剩余40k目标及最终单点评估，每小时汇报。原6k日志后未落盘的约2k需重算并单列开销，保留全部旧现场，不增加seed或其他实验。见[恢复核验](metadata/audits/ablations/20261029_shared_responsibility/recovery_20261029/restore_validation.json)、[实际启动](metadata/audits/ablations/20261029_shared_responsibility/recovery_20261029/launch_validation.json)和[方法说明](sections/methods/shared_responsibility_ablation.md)。

2026-10-29，已按相同字体与灰度要求完成[无人机智能体与协同计算环境交互可编辑版](plots/agent_environment_loop_grayscale_20261029/无人机智能体与协同计算环境交互_灰度可编辑版.vsdx)：保留下一观测、动作提案及训练奖励的反馈方向，文字、数学下标、图形与箭头均原生可编辑。8项内容、样式与连接验收通过，Visio保存重开及400dpi纯灰度预览一致性检查通过。

2026-10-29，已按相同字体与灰度要求完成[多智能体集中训练与分散执行框架可编辑版](plots/ctde_framework_grayscale_20261029/多智能体集中训练与分散执行框架_灰度可编辑版.vsdx)：保留智能体身份编号、实线交互闭环与虚线训练关系，采用宋体与Times New Roman，文字、数学下标、叠层卡片及箭头均原生可编辑。8项内容、样式与连接验收通过，Visio保存重开及400dpi纯灰度预览一致性检查通过。

2026-10-29，已按相同字体与灰度要求完成[时空特征提取与卸载调度框架可编辑版](plots/spatiotemporal_architecture_grayscale_20261029/时空特征提取与卸载调度框架_灰度可编辑版.vsdx)：保留原图四模块、GATv2与GRU关系及邻域拓扑说明，采用宋体与Times New Roman、白底灰度和原生可编辑对象，各列独立成组。8项内容、样式与连接验收通过，Visio保存重开与预览一致性检查通过。

2026-10-29，已按相同字体与灰度要求完成[任务路由与执行流程可编辑版](plots/task_routing_flow_grayscale_20261029/任务路由与执行流程_灰度可编辑版.vsdx)，保留本地与远端两条执行路径及各自完成终点。全部采用原生 Visio 文字、形状及胶合连接线；7项内容、样式与连接验收通过，Visio保存重开及预览一致性检查通过。

2026-10-29，已按导师建议完成[协同卸载与服务流程灰度可编辑版](plots/uav_service_flow_grayscale_20261029/多无人机协同卸载与服务流程_灰度可编辑版.vsdx)：中文使用宋体，英文与数字使用 Times New Roman，统一灰度配色并去掉流程步骤序号，保留设备标识与原图任务逻辑。文字、图形、无人机示意及连接线均为 Visio 原生可编辑对象；7项文件与内容验收通过，保存重开及预览一致性检查通过。

2026-10-29北京时间11:35:01，[Shared−Responsibility](sections/methods/shared_responsibility_ablation.md)已通过工程验收并在唯一原生会话15477启动seed42从零40k CUDA训练：224项测试及5个子测试、97份旧配置身份、七类旧运行时实际源码与数值回归、CPU/CUDA完整恢复及最终单点评估/缓存均通过。按用户要求取消中途冻结评估，仅保留最终40k四格比较和周期恢复检查点，每小时汇报；不含其他seed、Physical或Route整包。见[运行状态](metadata/audits/ablations/20261029_shared_responsibility/run_state.json)、[实际启动核验](metadata/audits/ablations/20261029_shared_responsibility/launch_validation.json)及[源码加载验证](metadata/audits/ablations/20261029_shared_responsibility/source_import_validation.json)。

2026-10-29，已按用户提出的双路径与责任TD配合假设，补充并汇总[后续消融执行清单及四格交互设计](sections/planning/20261029_NEXT_EXPERIMENTS_ABLATION_ROBUSTNESS.md)：建议依次开展Shared−Responsibility、D−Physical、D−Route-Credit，三个新变体seed42开发筛查合计120k；三seed完整方案去重后520k，重复验证与鲁棒性另列。现有责任四格为425/422/430，缺共享结构关闭责任TD；区分交互与强协同。当前仅核对并记录方案，未修改学习源码/配置或启动实验。

2026-10-29，已结合既有消融与实际场景实现形成[下一轮实验建议](sections/planning/20261029_NEXT_EXPERIMENTS_ABLATION_ROBUSTNESS.md)：优先冻结测试任务负载/CSI陈旧程度，补关键训练seed并检验显式关系增强，再按数量分别训练评估规模扩展。明确4架模型的维度与场景身份限制、任务期限和归一化耦合，以及分批预算；本次仅制定方案，未修改学习源码或配置、未加载模型或启动训练/评估。

2026-10-29，已汇总既有消融的设计、进度和固定40k结果，核对74个方案检查点的1480条保存记录，并生成5组[折线图](plots/ablations/all_20261029/01_structure_and_learning_rate.png)及[完整数据表](dashboard_logs/ablations/all_20261029/all_verified_checkpoints.csv)。完整D系列、取消后的C-Shared早期结果、退役A/B摘要和冻结推理诊断分别标明证据范围；4项统计测试及来源一致性检查通过。本次仅分析已有产物，未运行新实验，见[核对记录](logs/analysis/ablation_summary_20261029/validation.json)。

2026-10-28，已按用户提供的单页图片重建《选题背景及意义》可编辑PPT（PPT专属文件已于2026-11-02清理）：文字、表格、箭头和九类统一风格图标采用原生可编辑对象，三张场景图单独保留为可替换图片。5项内容与可编辑性检查通过，并完成导出回读和视觉检查；仅制作汇报材料，未修改研究路线或运行实验。

<!-- d-responsibility-seed42-complete:6bb498ba51114e9e8e83b18a3c0cce2f70f96afbcfd51abb15d3e330f6b06ce3 -->

2026-10-28，D−Responsibility seed42从零40k已完成训练、完整状态分段恢复、200条冻结评估及原D同预算比较验收。仅关闭责任TD辅助监督，环境责任归因、TX成对监督及shadow采集与Route监督保留；固定40k主报告，本轮预算结束，不增加seed或续训。见[验收比较](metadata/audits/ablations/20261027_d_responsibility/d-responsibility-off/stage_040000/04_comparison.json)。

2026-10-28，已依据李静开题报告、参考师哥报告与PPT的对应方式，另存完成23页开题答辩PPT修改版（PPT专属文件已于2026-11-02清理）。原始文件保留，报告章节对应关系见说明（PPT专属文件已于2026-11-02清理）。内容对应检查5项通过，文件结构检查通过，23页导出回读渲染一致并逐页检查；本轮仅修改汇报材料，未调整研究路线或运行实验。

<!-- d-responsibility-launched:20261028T011819+0800 -->

2026-10-28北京时间01:18:19，D−Responsibility已在唯一原生监督会话63778启动seed42首段8k CUDA训练，整臂从零40k。194项测试及5个子测试、81份旧配置文件/80个可加载身份、六类旧实际短轨迹、CPU/CUDA256→512完整状态恢复、40条冻结工程记录及80条阶段比较/缓存工程记录全部通过。只关闭责任TD辅助监督，环境责任归因、团队TD、Route与TX监督及shadow保留；工程记录不作605任务成绩。已将现有任务切换为每小时只读汇报，不再开启其他实验。见[运行状态](metadata/audits/ablations/20261027_d_responsibility/run_state.json)、[工程验收](metadata/audits/ablations/20261027_d_responsibility/01_preflight.json)、[实际启动核验](metadata/audits/ablations/20261027_d_responsibility/launch_validation.json)及[方法说明](sections/methods/d_responsibility_ablation.md)。以下准备状态按历史时点阅读。

<!-- d-responsibility-engineering-started:20261028 -->

2026-10-28，TX最终表已展示，条件衔接进入D−Responsibility实施与工程验收：253个旧源码/配置文件已冻结，责任TD系数1→0开关及独立监督/评估流程已实现，新增31项测试已通过，正在执行旧行为回归和CPU/CUDA完整恢复等工程门槛。此时尚未启动责任TD生产训练；仅授权seed42从零40k，TX/Route监督及环境责任归因保留，不增加其他实验。见[方法与边界](sections/methods/d_responsibility_ablation.md)。

<!-- d-tx-pair-final-report-handoff-prepared:20261028 -->

2026-10-28，已只读核对D−TX-Pair最后36k/40k原始冻结记录、summary、验收及CSV，结果一致；40k训练与累计200条冻结评估、最终比较均PASS，原生会话已退出且无活动子进程或训练锁。固定40k最终表在本次小时通知展示，衔接证据已保存；下一次小时触发确认本聊天已展示后，按既有授权实施并工程验收D−Responsibility。本次尚未修改学习源码或启动新训练。原生会话收尾出现日志流刷新异常，已如实记录，全部科学验收及产物核对通过。见[衔接证据](metadata/audits/ablations/20261027_d_responsibility/predecessor_completion_evidence.json)。

<!-- d-tx-pair-seed42-complete:197c246c656e2c4522a7aa22e0dd8a1420d3fe655134cf0c0aefa3c5d0e85e3d -->

2026-10-27，D−TX-Pair seed42从零40k已完成训练、完整状态分段恢复、200条冻结评估及原D同预算比较验收。仅关闭TX成对差值监督，shadow采集与Route监督保留；固定40k主报告，本轮预算结束，不增加seed或续训。见[验收比较](metadata/audits/ablations/20261026_d_tx_pair/d-tx-pair-off/stage_040000/04_comparison.json)。

<!-- d-responsibility-conditional-autostart-authorized:20261027 -->

2026-10-27，用户已授权在当前D−TX-Pair彻底完成后自动衔接D−Responsibility。现已登记条件授权并更新现有小时任务：前一实验40k/200条冻结记录/最终比较全部PASS、监督器结束且最终表展示后，才实施责任TD系数1→0、完成工程验收并自动启动原D双路径seed42从零40k；TX/Route监督等其余原D设置保留。当前仅排定衔接，未修改正在运行的科学源码或启动下一条训练，不含其他seed或Physical消融。见[自动衔接安排](sections/planning/20261027_D_RESPONSIBILITY_AUTOSTART.md)及[等待状态](metadata/audits/ablations/20261027_d_responsibility/handoff_state.json)。

<!-- next-ablation-recommendation-responsibility:20261027 -->

2026-10-27，讨论D−TX-Pair结束后的消融顺序：建议下一项相对完整原D仅关闭责任TD辅助监督，再考虑显式物理关系残差贡献；暂缓补训练seed的用户偏好延续。当前仅建议，尚未实施或启动后续实验；正在运行的D−TX-Pair仍完成既定40k训练与冻结评估。

<!-- d-tx-pair-hourly-notification:20261027 -->

2026-10-27，按用户最新要求，D−TX-Pair状态通知已取消每10分钟检查和半小时汇报，改为北京时间每小时整点检查并汇报一次。原生训练监督链继续执行既定seed42/40k预算，阶段结果在小时检查验收后展示。以下启动时的通知频率按历史时点阅读。

<!-- d-tx-pair-launched:20261027T062537+0800 -->

2026-10-27北京时间06:25:37，D−TX-Pair已完成工程验收，并在唯一原生监督会话中启动seed42首段8k CUDA训练，整轮从零40k。163项不同测试及5个子测试、五类旧配置真实短轨迹精确回归、CPU/CUDA256→512完整状态恢复、40条32-slot冻结工程记录与80条4-slot阶段比较流程记录均通过；工程记录不作开发成绩。只关闭TX成对差值监督，shadow采集与Route事件Q保留；暂缓其他seed。已建立10分钟只读检查/北京时间半小时汇报，新阶段验收后在本聊天出表。见[运行状态](metadata/audits/ablations/20261026_d_tx_pair/run_state.json)、[工程验收](metadata/audits/ablations/20261026_d_tx_pair/01_preflight.json)、[启动核验](metadata/audits/ablations/20261026_d_tx_pair/launch_validation.json)及[方法说明](sections/methods/d_tx_pair_ablation.md)。以下准备状态按历史时点阅读。

<!-- d-tx-pair-authorized:20261026 -->

2026-10-26，已获授权准备并在工程验收后启动D−TX-Pair：原D双路径seed42从零40k，仅将TX成对差值辅助监督系数0.5改为0，保留shadow采集、Route事件Q及其余原D设置。暂缓额外seed，按五段8k协议推进；修改前已冻结230份来源文件，当前处于实施/工程检查阶段，尚无本轮开发成绩。见[方法与边界](sections/methods/d_tx_pair_ablation.md)及[当前状态](metadata/audits/ablations/20261026_d_tx_pair/run_state.json)。

2026-10-26，已将协同卸载场景与服务流程图重绘为[可编辑Visio文件](plots/多无人机协同卸载与服务流程.vsdx)，保留场景、流程和任务状态三块布局，明确跨时隙规则与互斥任务结局。Visio保存重开、原生图形与连接关系核验及单页排版检查通过；本次未修改研究程序或运行实验。

2026-10-26，已整理开题报告研究方法目录的小标题修订建议，突出时空特征建模与多智能体协同调度的层次关系。原Word文件当前不在此前保存位置，本次未写回文档。

2026-10-26，已按学校模板及师哥的目录与风格修订[专硕开题报告](sections/多无人机协同卸载与资源调度_开题报告.docx)，以研究方案口吻说明问题、方法和验证思路，删除工作量与经费估计。报告含5幅说明图、14条可编辑公式及27条去重参考文献；公式已对照任务、动作、网络、奖励、能耗和指标代码，参考文献字段与正文编号已核对，18页排版已检查。本次仅交付一份Word报告，未修改研究程序或启动新训练。

<!-- d-event-four-cell-seed42-complete:e6ec5b593c6ac7dd7631959836389c74fa85d2e8287e627b4f40f0a582b2b72b -->

2026-10-26，D−Event及Shared−Event两版seed42从零各40k已完成训练、完整状态恢复、共400条冻结评估与四格比较验收。原D/Shared-on成绩只读复用；固定40k主报告，本轮80000真实步预算结束，不增加seed或续训；[四格结果](metadata/audits/ablations/20261025_d_route_event/shared-event-off/stage_040000/04_comparison.json)。以下启动描述按历史时点阅读。

<!-- d-route-event-launched:20261025T114559+0800 -->

2026-10-25北京时间11:45:59，已完成Route事件Q监督单项消融实现与工程验收，并启动唯一seed42监督链的D−Event首段8k CUDA训练。130项不同测试及5个子测试、两结构CPU/CUDA256→512完整恢复、默认D/Shared/D-LR真实短轨迹精确回归、80条32-slot冻结工程记录及160条4-slot评估/比较流程记录均通过；工程记录不作开发成绩。两版各自从零40k，总80k；D−Event完成后才启动Shared−Event，不增加其他seed，C共享继续取消。已建立只读10分钟检查/半小时汇报，新阶段验收后直接在本聊天出表。见[当前状态](metadata/audits/ablations/20261025_d_route_event/run_state.json)、[工程预检](metadata/audits/ablations/20261025_d_route_event/01_preflight.json)、[实际启动核验](metadata/audits/ablations/20261025_d_route_event/launch_validation.json)与[方法说明](sections/methods/d_route_event_ablation.md)。以下未实现/未启动说明按历史时点阅读。

<!-- d-route-event-authorized:20261025 -->

2026-10-25，用户已授权开始 D−Event 与 Shared−Event 两条 seed42 消融，各从零至固定40k，按原五段协议串行推进，累计新增真实训练步上限80k。唯一干预为关闭Route事件Q辅助监督；任务价值、责任TD、团队TD、TX成对信用、各自结构和原学习率保留。现已逐字节冻结203份原源码/配置，实施与工程验收进行中，尚未启动开发训练；不含其他seed或后续模块消融，C共享继续取消。见[执行方法与验收边界](sections/methods/d_route_event_ablation.md)。以下方案及旧运行状态按历史时点阅读。

<!-- d-credit-structure-roadmap:20261025 -->

2026-10-25，结合已完成的 D/D-Shared 结构对照、D-LR 学习率对照与固定回放诊断，已整理[后续消融路线](sections/planning/20261025_D_CREDIT_STRUCTURE_ABLATION_ROADMAP.md)：优先建议“两种既有结构 × Route事件监督开关”的四格实验，再补训练 seed 重复及按论文贡献选择其他模块消融。明确区分事件监督单项关闭与整个 Route 信用包关闭；当前仅方案整理，未实现新开关或启动新训练/评估，新预算尚未授权，C共享任务继续取消。

<!-- d-lr-seed42-40k-complete:f6083a14365b36ce8a118b3b2e9b9ebf400defa66ce66b4e743fc7f3ba178ece -->

2026-10-25，D双路径Route编码器学习率匹配对照seed42累计40k训练、完整状态分段恢复、十检查点200条冻结开发评估及D/D-Shared同预算比较已完成验收。固定40k主报告，本轮不增加seed或预算；[验收比较](metadata/audits/ablations/20261024_d_route_encoder_lr/stage_040000/04_comparison.json)。以下启动说明按历史时点阅读。

<!-- d-lr-night-window-armed:20261024 -->

2026-10-24，按用户睡前安排，D-LR当前阶段验收后继续，但已启用独立时间守护：北京时间今晚23:00前暂停原监督器及全部训练/评估子进程，2026-10-25 05:30恢复同一进程内存现场。33项父子进程专项检查、独立CUDA暂停/恢复实测与守护器实际启用核验通过，157份Python源码及5份训练配置字节未变；实际夜间暂停与晨间恢复仍待到时验证。24k训练、120条累计冻结记录及三方比较已经验收，24k→32k完整状态恢复核验通过，CUDA续训已启动，整轮仍限seed42/40k。夜间正常暂停时不发常规进度通知，电脑需保持接电开机。见[夜间安排](sections/planning/20261024_D_LR_NIGHT_PAUSE.md)与[守护器启用验收](metadata/audits/ablations/20261024_d_route_encoder_lr/night_window_20261024/activation_validation.json)。以下运行阶段按历史时点阅读。

<!-- d-route-encoder-lr-implemented:20261024 -->

2026-10-24，按用户“进行下一步”及中断后继续的要求，已实现D双路径Route编码器学习率匹配对照：仅211456个Route编码器参数由0.00003移至0.0003，Route头仍为0.00003，结构、信用与奖励保留。79个不同专项/Gate0测试及5个子测试分别通过，CPU256→512与CUDA256真实工程运行、完整状态恢复、40条CPU冻结工程记录和默认D数值回归已核验。北京时间15:05已启动唯一seed42监督执行器，8k与16k训练、冻结评估及三方比较均已验收，实际结果已在聊天展示；当前已通过16k→24k完整状态恢复核验，CUDA续训已启动，旧步重放0。整轮仍按8k→16k→24k→32k→40k推进，固定40k比较尚未完成，当前结果不构成最终结构或信用机制结论。每半小时汇报、每10分钟轻量检查评估完成状态，核验后直接出表。见[运行状态](metadata/audits/ablations/20261024_d_route_encoder_lr/run_state.json)、[启动核验](metadata/audits/ablations/20261024_d_route_encoder_lr/launch_validation.json)与[方法边界](sections/methods/d_route_encoder_lr_ablation.md)。教师关于信息公平与算法组件贡献的意见已纳入说明，不追溯改写旧基线和结果。以下“尚未实现/不启动”等描述按历史时点阅读。

<!-- c-shared-cancelled-d-analysis:20261024 -->

2026-10-24，按用户最新要求，已停止C共享单路径消融的监督器及训练器，删除定时启动任务并保留全部已有代码、模型和日志。停止前控制台确认累计15000步/30回合；已验收冻结评估到8k，最新观察到的检查点为12k，不能将未保存执行量当作可恢复进度。当前没有活动C训练，研究重点转回D双路径与共享单路径的结果分析及Task-Event Credit交互核查；不自动启动新的消融训练。以下C启动和定时安排按历史时点阅读，当前状态见[取消回执](metadata/audits/ablations/20261024_c_shared_backbone/user_cancellation_20261024.json)。

已完成D既有结果与信用梯度调用链的只读分析：40k共享版仅多5个任务，十检查点优势反复变化；Route事件梯度在共享版进入公共编码器，同时存在编码器学习率和容量变化，尚不能归因为Task-Event或证明双路径无效。详见[结果与交互分析](sections/results/20261024_D_SHARED_TASK_EVENT_ANALYSIS.md)，当前不启动新实验。

2026-10-24按用户“进行下一步”已完成五场景离线复核及32组固定回放CPU梯度诊断，36项测试与全部来源/状态不变性核验通过，没有优化器、环境或训练更新。两种结构均存在局部目标竞争，Route事件与基础梯度的相对尺度明显不同；这提供机制线索，尚不能解释为40k成绩差异的因果。原评估缺少逐步动作/服务记录，相关行为字段明确记为不可恢复。下一项建议优先检验双路径Route编码器学习率匹配，当前未实施新训练，详见[诊断结果与具体对照设计](sections/results/20261024_D_SHARED_DIAGNOSTIC_RESULTS.md)。

<!-- c-shared-implementation-started:20261024T0530 -->

2026-10-24北京时间05:30已按时接手C共享单路径任务，正在实施与工程验收，尚未启动40k开发训练。修改前已逐字节冻结180份D共享版运行文件，原30份配置与43项D科学指纹核对通过，冻结入口及原工程模型严格加载验证通过。C共享路径、PPO周期暂停/恢复和分阶段冻结评估已实现，实际CPU/CUDA与真实入口验收进行中；动态状态见[执行记录](metadata/audits/ablations/20261024_c_shared_backbone/run_state.json)。以下定时安排及D阶段按历史时点阅读。

<!-- c-shared-scheduled-start:20261024T053000+0800 -->

2026-10-23，D-Shared seed42累计40k训练、冻结评估及比较均已验收，固定40k完整D完成425/605、共享版430/605，真实JSONL与CSV独立核对通过；当前无活动训练，D阶段定时跟进已结束。用户最新授权在北京时间2026-10-24 05:30开始C共享单路径消融的代码实现和测试，工程验收通过后按seed42、累计40k预算分阶段训练/评估。单次定时启动已创建并核对本地时间，当前尚未实现C共享版或启动训练，不增加其他seed。C的PPO尾部与periodic恢复协议需专门验证；详见[定时任务与实施边界](sections/planning/20261024_C_SHARED_BACKBONE_SCHEDULE.md)。以下D阶段说明按历史时点阅读。

<!-- d-shared-seed42-40k-complete:0802d2bc56e60e2b18733b0d24b2fad0d01851832eb0629183b00f6b6b05be74 -->

2026-10-23，D-Shared seed42累计40k训练、冻结评估及原D同预算比较已完成核验：80回合、1249次更新，十检查点200条记录，原4k/8k/12k/16k/20k/24k/28k/32k继承，新增36k/40k。固定40k为主报告点，本轮不自动追加预算或seed；单seed开发结果见[40k比较](metadata/audits/ablations/20261023_shared_backbone/seed42_40k/04_comparison.json)。以下启动/运行状态按历史时点阅读。

2026-10-23，D-Shared seed42从32k完整状态续训至累计40k已完成：80回合/40000真实步/1249次更新，训练产物核验PASS，当前进入CPU冻结评估。此前11项针对性测试及真实CUDA恢复核验通过，模型、优化器、回放、随机流和信用状态完整摘要一致，恢复检查执行环境步、更新及旧步重放均为0。评估继承原八点160条记录，只新增36k/40k40条，结束后核验并生成完整D同预算对照，以固定40k作为主报告点。用户最新要求评估验收后立即在本聊天展示结果表格并提供CSV；按用户最新调整改为每10分钟轻量检查完成状态，评估及比较核验完成后直接在聊天出表并提供CSV，不额外等半小时，原半小时进度汇报保留。当前尚无经过验收的40k新成绩，不自动增加预算或seed。动态状态见[40k执行状态](metadata/audits/ablations/20261023_shared_backbone/seed42_40k/run_state.json)、[训练产物核验](metadata/audits/ablations/20261023_shared_backbone/seed42_40k/02_training_validation.json)及[真实恢复预检](metadata/audits/ablations/20261023_shared_backbone/seed42_40k/01_preflight.json)。以下32k及更早启动/完成叙述按历史时点阅读。

<!-- d-shared-seed42-32k-complete:bfc54f561ff310f5abd307ac83538cdaaaf3c743044b8e30478edac4796d33e4 -->

2026-10-23，D-Shared seed42累计32k训练、冻结评估及原D同预算比较已完成核验：64回合、993次更新，八检查点160条记录，原4k/8k/12k/16k/20k/24k继承，新增28k/32k。当前无自动续训到40k；单seed开发结果见[32k比较](metadata/audits/ablations/20261023_shared_backbone/seed42_32k/04_comparison.json)。以下启动/运行状态按历史时点阅读。

已按用户要求展示32k对照结果，比较CSV逐格与JSON一致：完整D完成423/605、共享版415/605，共享版单位完成能耗较低；仍为单seed开发比较。当前无活动训练，本阶段半小时进度任务已结束；可下载[28k/32k对照CSV](dashboard_logs/ablations/d_shared_backbone/seed42/32k/comparison/D_vs_DShared_seed42_28k32k.csv)。

2026-10-23按用户“继续训练吧”的最新授权，已启动D-Shared seed42从24k完整状态续训至累计32k，新增8000真实步。11项针对性测试和真实CUDA恢复检查通过，模型、优化器、回放、随机流及信用状态摘要一致，旧步重放0。目标64回合/32000步/993次更新，结束后继承已有六个评估点并新增28k/32k冻结评估和完整D同预算对照表；当前无32k新成绩，不自动超过32k。已恢复本聊天半小时进展汇报，动态状态见[32k续训](metadata/audits/ablations/20261023_shared_backbone/seed42_32k/run_state.json)与[预检](metadata/audits/ablations/20261023_shared_backbone/seed42_32k/01_preflight.json)。以下24k及更早阶段按历史记录阅读。

<!-- d-shared-seed42-24k-complete:9582faaaa5a0f7f5e6b0d3d51aabbc21e911054dfe2830b81d2175b4eb851216 -->

2026-10-23，D-Shared seed42累计24k训练、冻结评估及原D同预算比较已完成核验：48回合、737次更新，六检查点120条记录，原4k/8k/12k/16k继承，新增20k/24k。当前无自动续训到32k；单seed开发结果见[24k比较](metadata/audits/ablations/20261023_shared_backbone/seed42_24k/04_comparison.json)。以下启动/运行状态按历史时点阅读。

<!-- d-shared-seed42-8k:85686000a6e8653f11fec09e5a8da7c0c37cc99f2236c169eec18c9d28d0025d -->

2026-10-23，D共享单路径seed42的8k训练及4k/8k冻结开发评估已完成核验，真实/额外shadow成本分列，与原D逐场景对齐核验通过；本轮仍为早期单seed开发，未形成最终消融结论。详见[开发结果](sections/results/20261023_D_SHARED_SEED42_8K.md)。

当前处于开发实验与论文准备阶段：以 D（CFC-QMIX，共同特征与信用增强 QMIX）作为当前主方法，C 保留为学习方法对照，优先验证双路径时空编码设计。`main.py` 是轻量入口，实现位于 `src/`。

## 当前进度（2026-10-23）

2026-10-23按用户“继续进行下一步”的最新授权，已启动D-Shared seed42从16k完整状态续训到累计24k，新增8000真实步；11项针对性测试及真实CUDA恢复检查通过，恢复前后完整状态摘要一致，旧环境步重放0。科学设置与原D24k匹配，仅共享模式与独立输出不同。结束后核验训练产物，继承已有四个评估点并新增20k/24k冻结评估和同预算对照表；当前没有新的24k成绩，不自动超过24k。原半小时汇报已切换跟进本阶段，动态进度见[24k续训状态](metadata/audits/ablations/20261023_shared_backbone/seed42_24k/run_state.json)及[真实恢复预检](metadata/audits/ablations/20261023_shared_backbone/seed42_24k/01_preflight.json)。

以下为16k完成及此前阶段的历史记录。

2026-10-23北京时间14:42，D-Shared seed42累计16k训练、产物核验及冻结评估已完成：32回合、481次更新，四个检查点共80条评估记录（原4k/8k原地继承），评估更新0。16k共享版完成378/605，完整D为384/605；共享版单位完成能耗较低，属于单seed开发比较，不能据此判断最终结构优劣。目前无活动训练，未启动24k。用户新要求每半小时在当前聊天汇报进展，已启用定时跟进，当前阶段见[运行状态](metadata/audits/ablations/20261023_shared_backbone/seed42_16k/run_state.json)与[评估验收](metadata/audits/ablations/20261023_shared_backbone/seed42_16k/03_evaluation_validation.json)。

以下为16k启动时点记录，现阶段已完成。

2026-10-23已先向用户展示D-Shared seed42首段8k冻结结果，并按“再继续训练”的新授权启动8k→累计16k完整状态续训。8k共享版完成374/605、完整D为352/605，单位完成能耗基本相当；这仍是单seed早期开发证据，不能形成最终结构优劣结论。10项续训针对性测试及真实CUDA恢复检查通过，恢复前后完整状态摘要一致，旧环境步重放为0；学习设置与原D同预算匹配，保留12k/16k检查点并在结束后冻结评估。本阶段不自动超过16k，动态进度见[续训状态](metadata/audits/ablations/20261023_shared_backbone/seed42_16k/run_state.json)。

首段8k已完成8000真实步、225次更新、两个检查点40条冻结记录，真实训练产物与原D逐场景核验通过；8项训练后流程保护测试通过。首段当时只授权到8k，其预算限制已由上方最新续训授权更新，原产物保留。见[首段训练记录](metadata/audits/ablations/20261023_shared_backbone/seed42_8k/run_state.json)、[首段验收状态](metadata/audits/ablations/20261023_shared_backbone/seed42_8k/completion_state.json)及[结果报告](sections/results/20261023_D_SHARED_SEED42_8K.md)。以下“8k尚未启动”按工程验收时点阅读。

2026-10-23已按用户授权实现D共享单路径结构消融：Route/Main复用同一套GATv2+GRU及128维状态，各评分头、35维关系、信用目标和动作支持保留。161个不同专项/回归测试覆盖通过；真实入口完成256步CPU工程运行、63次更新及两检查点40条冻结记录，另通过CUDA前向/反向检查。原24份配置不改，原版本入口按字节冻结并校验，默认D短轨迹的科学状态对照通过。8k开发配置已准备，尚未启动，未产生正式消融效果结论；详见[共享消融实现与验收](sections/methods/d_shared_backbone_ablation.md)。

2026-10-23按用户强调的“必须落实到代码”要求，进一步核对D注册/构造/逐步前向/训练更新调用链，并只读严格加载seed42/43/44真实40k模型：源码指纹与合同匹配，每路45个编码参数张量均相对初值变化，训练后Main/Route权重不同。真实seed42权重的分支梯度核查通过，三seed辅助loss训练记录亦已核对；未构造优化器、改模型或运行新训练/性能评估。见[源码与真实模型证据](sections/planning/20261023_D_ABLATION_STARTING_PLAN.md#104-用户要求的源码调用与真实训练模型补核)。

2026-10-23补读用户的《10.22组会汇报》及两幅方法流程图，对照C/D三seed40k配置和实际Q前向确认：D保留Route/Main独立GATv2+GRU、35维关系和责任/任务信用来源，GAE/PPO部分需按D的Q学习机制改写。依据导师明确关注点，建议优先开展完整D与共享单路径D的结构消融，以D作为拟定主方法组织后续验证；此前信用消融优先顺序据此调整。参数独立、隐状态及分支梯度/扰动单元核查通过，未启动训练或实施新结构；详细设计与容量/学习率边界见[双路径核查补充](sections/planning/20261023_D_ABLATION_STARTING_PLAN.md#10-对1022组会汇报的核查与双路径消融优先级补充)。

2026-10-23按用户转述的老师意见，工作重点转为消融起点分析，取代10月21日暂缓讨论消融的安排。已核对系统目标、C/D配置、信用/表示/训练和恢复源码，以及60组原始冻结评估、1200条记录；固定40k结果支持优先验证D的机制。建议先分别关闭责任TD、TX成对信用、Route信用包，再检验显式物理关系增强；具体定义、实施依赖、匹配预算和验收要求见[消融起点建议](sections/planning/20261023_D_ABLATION_STARTING_PLAN.md)。40项既有针对性测试及5项子测试通过；本轮未实现新消融开关、启动训练或更换主方法，原C/D与CPU规则诊断分开保留。

2026-10-21已按汇报需求补齐以折线趋势为主的完整评估图集：9张主图、4张辅助图，包含完成率、环境回报、能耗、单位完成能耗、时延、积压、任务结局、seed波动及CPU/TX分项；CPU推理规则诊断单列。13张PNG/SVG已逐图查看，1200条原始记录、2746个折线坐标和96个比较点核对通过，11项数据测试通过。未改原始数据或重跑实验，见[最新版完整图片包](plots/C_D/stage_report_20261021/trend_revision/C_D_完整评估图_趋势版_20261021.zip)、[核心总览](plots/C_D/stage_report_20261021/trend_revision/00_core_performance_overview.png)及[核验记录](metadata/audits/figures/20261021_cd_trend_revision/01_independent_plot_check.json)。当前仍以整理阶段效果为先，暂不推进消融或主方法更换。

2026-10-21按用户最新安排，现阶段先整理既有实验并向老师展示评估图，暂不推进主方法更换、消融或新训练。已由原始冻结评估整理五张主图（进展、40k效果与能耗、逐场景、任务结局/时延/积压、回报/积压）及一张单列CPU诊断图，PNG/SVG和图片包已核验。60个检查点、1200条记录独立重算一致，6项绘图数据测试通过，见[当前阶段图片](plots/C_D/stage_report_20261021/)与[数据核验](metadata/audits/figures/20261021_cd_stage/01_independent_data_check.json)。

2026-10-21已完成C三seed固定40k的匹配CPU Idle冻结对照：原412/391/370，干预412/393/370；15个新增回合、7500个环境步，12项适配测试通过，参数更新0。复用D同规则结果439/434/441，C收益很小、D收益更明显；原正式成绩保留。下一步先明确独立推理候选与消融定义，不自动重训或更换主方法，见[匹配对照](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md#2026-10-21c三seed匹配cpu-idle冻结对照)。

2026-10-21已完成同一CPU Idle规则的D三训练seed冻结复验：固定40k原完成425/419/409，干预为439/434/441；三个seed均提高完成数并降低单位完成能耗，总能耗均增加。本轮仅新增seed42/43十回合，参数更新0，原D正式成绩保留。下一步先明确独立CPU规则候选与C/D匹配比较边界，未改学习实现或启动训练，见[三seed复验](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md#2026-10-21固定cpu-idle规则的d三训练seed冻结复验)。

2026-10-21已完成后续冻结CPU Idle干预：同一seed44的36k/40k分别从423/409增至435/441，参数更新0、27项针对性测试通过。40k总能耗增加4.51%，J/完成下降3.07%；这些是诊断规则结果，原D44正式40k仍为409。随后seed42/43冻结复验已完成，未启动训练或改动学习实现，见上段及[完整干预结果](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md#2026-10-21d-seed44冻结cpu-idle干预对照)。

2026-10-21已完成D seed44后期回落的限定诊断：原36k/40k共10回合精确复现，另做固定回放Q/TD与分支梯度对照；证据优先指向CPU等待/服务及Idle价值偏好，尚无单一根因或必须立即修复的实现错误。模型、算法和reward保持原样，未续训；后续CPU干预现已完成，见上段及[诊断结果](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md#2026-10-21d-seed44后期回落的限定诊断)。

| 方法 | 已完成训练 | 当前定位 |

| --- | --- | --- |

| C | seed42、43、44，各 40k | 学习方法对照，多 seed 开发评估已完成 |

| D（CFC-QMIX） | seed42，累计 40k | 每4k冻结开发评估已核验，共十个检查点 |

| D（CFC-QMIX） | seed43，累计 40k | 十个检查点冻结开发评估已核验，比较表与Excel已生成 |

| D（CFC-QMIX） | seed44，累计40k | 十检查点冻结开发评估与最终来源核验完成，40k为409/605；三seed开发比较已整理 |

D的seed42/43/44本地40k训练和十个检查点冻结开发评估已完成核验，已补齐与C相同的真实交互预算。当前固定D的实现和40k主报告点，seed44已由用户本地启动，并按最新授权改由代理管理接手；没有改变算法或增加既定预算。运行命令仅在聊天提供，三seed开发核验已完成，机制消融与held-out最终测试尚未完成。

seed44在4k保存后由代理完整状态恢复接手，首轮退出确认保护的故障现场保留。当前40k训练、十检查点冻结评估和最终独立核验均已完成：40000真实步、80回合、1249次更新，200条记录及JSON/CSV一致。固定40k的D三seed完成425/419/409，对应C为412/391/370；能耗、波动和成本见[详细结果](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md)。本轮预算结束，动态状态见[交接记录](metadata/audits/qmix_c_matched/20261020/seed44_handoff/run_state.json)。没有修改学习源码、reward或活动配置。

2026-10-20按用户要求启用seed44每小时进度汇报；2026-10-21训练、全部评估和最终核验完成，本轮报告完成后已暂停每小时跟进。执行器正常退出，没有重复启动实验或追加预算。

seed43已在本地完成16k→24k→32k→40k训练及全部冻结评估，最终模型、来源链、历史记录、数值与JSON/CSV核对通过；十检查点共200条记录，评估更新0。40k固定结果完成419/605个任务，详细比较和限制见结果报告。seed44重复验证现已完成，三seed结果以最新汇总为准；已有seed43无需重训。

2026-10-20按用户要求停用seed43定时跟进，后续不再自动检查。现已根据真实产物整理十点进展、固定40k比较和逐场景表，见[Excel工作簿](dashboard_logs/strong_baselines/comparisons/seed43_40k/D_C_seed43_40k_comparison.xlsx)、[结果报告](sections/results/20261018_C_FEATURE_CREDIT_QMIX.md)及[完整评估核验](metadata/audits/qmix_c_matched/20261020/seed43_40k_evaluation_check.json)。本轮只读取已有训练与评估产物，没有启动训练或评估、修改学习代码或删除模型。

2026-10-20按用户调整后的范围，当前学习方法只保留C/D，旧A/B不再补训或列为待完成实验。后续消融从完整C/D定义逐项关闭机制、按匹配协议独立训练；旧A/B模型与独立配置已清理，共用实现及最小历史证据保留。详见[退役回执](metadata/cleanup/20261020_retire_ab/receipt.json)。训练seed数量、最终测试和文献基线范围不随本次清理静默改变；没有启动新实验。

已补做seed43 8k冻结路由行为复现，核对实际本地/远端分配、任务结局及传输阶段，模型与原评估动作保持一致。该诊断确认存在两类选择及场景短板，尚未进行同状态路由反事实正确性验证；没有新增训练或改动算法。

本轮讨论了D作为论文主方法候选的条件，尚未改变C/D定位或研究路线。后续先用同预算多seed开发结果及贡献、消融证据决定候选，冻结方案后再进行未参与选择的最终测试；若调整定位，需同步明确独立比较基线与论文贡献边界。

D 的英文全称为 Common Feature and Credit Augmented QMIX。D 是本项目的比较编号，内部方法标识仍为 `c_feature_credit_qmix`；现有配置、模型及恢复路径不改。

2026-10-19 已核对 C/D 的共同环境、观测与动作支持、不同学习和信用机制，以及同预算 24k 开发评估；详细说明直接在聊天提供。本次未修改算法、配置或实验产物，也未启动训练。

2026-10-20 已按组会汇报需求核对 C/D 的历史问题、机制演进、对应公式与已有对照证据，并更新到 seed42 同预算 40k 结果；详细梳理仅在聊天输出，区分单项对照、冻结诊断与整体适配收益。本次未启动训练或评估，未修改算法、配置及实验产物。

2026-10-21 已核对 C/D 三 seed 40k 配置与信用学习源码，单独梳理责任奖励、GAE、Task-Event、候选辅助Q、TX成对信用及D的TD/混合网络信用链，明确启用状态、组合、梯度与时间边界；详细说明仅在聊天提供。本次只做配置、源码与示意算术核验，未启动训练或环境评估，未修改算法、配置及实验产物。

2026-10-21 已整合用于组会的完整项目汇报，覆盖系统与Dec-POMDP、共同表示、C/D信用及训练流程、历史改进、三seed固定40k结果和匹配CPU Idle冻结诊断，并复算统计口径。详细内容与公式直接在聊天提供，不另建报告文件；本次未启动训练或环境评估，未修改算法、配置及实验产物。

2026-10-20 已核对 C 的双路径时空编码结构及三 seed 40k 配置快照，确认保留独立 Route 路径和通信/CPU 共用路径；7 项针对性结构测试通过。详细解释在聊天提供，本次未启动训练或性能评估，未修改算法、配置及实验产物。

已据上述核查整理 C 双路径结构的组会讲述顺序与口头说明，区分设计动机、模块分工和已有验证边界；本次仅补充汇报口径，未改变研究路线或实验设置。

2026-10-21 已按现有系统模型、动作接口和奖励实现整理状态/局部观测、动作、奖励三要素的汇报说明，并明确部分可观测及状态转移边界；详细内容在聊天提供，未修改算法、配置或实验产物。

## 阅读入口

- [当前实验状态](docs/results/CURRENT_EXPERIMENT_STATUS.md)：最新结果和下一步建议。

- [结果报告索引](docs/results/README.md)：C 多 seed、QMIX、既有对照与诊断。

- [目录指南](docs/DIRECTORY_GUIDE.md)：各目录的职责与查找位置。

- [实验配置索引](experiments/README.md)：当前、工程和历史配置分类。

- [论文材料索引](sections/README.md)：0—7 章、方法、协议与结果解释。

- [身份与审计索引](metadata/README.md)：来源、历史快照和整理回执。

## 目录职责

| 目录 | 内容 |

| --- | --- |

| `src/`、`tests/`、`tools/` | 实现、自动验证与已有辅助工具 |

| `experiments/`、`environment/` | 配置与依赖记录 |

| `logs/`、`dashboard_logs/`、`plots/` | 原始日志与模型、Dashboard CSV、图片 |

| `sections/`、`docs/` | 论文与研究材料、项目导航及既有文档 |

| `metadata/` | 身份、审计、历史记录与本地备份索引 |

`.agents/`、`knowledge/` 为受保护目录。源码、配置、模型及评估产物沿用现有路径；历史身份清单按记录日期解释。

## 整理记录

2026-10-20深度检查补清理23个旧文件（约474MiB）及12个空目录，实验目录仅保留C/D的24份配置；三份旧QMIX回归配置原样迁入测试夹具。147项回归测试通过，916个保护文件字节一致，测试产生的临时文件也已清走。C/D源码、配置、完整模型来源与原始结果保留，详见[本轮清理回执](metadata/cleanup/20261020_deep_cd_cleanup/receipt.json)。后续按D seed44重复验证、同预算多seed统计、C/D组件消融、冻结最终测试与论文写作推进；训练由用户在本地执行。

2026-10-18 将累计进展归档，首页只维护当前宏观进度，详细研究内容从 `sections/` 和结果索引进入。整理前七份导航文档按原始字节保存在[历史快照](metadata/reference/repository_snapshots/20261018_before_organization/snapshot_manifest.json)，保护核验与缓存、重复文件清理见[整理回执](metadata/cleanup/20261018_repository_organization/receipt.json)。本次没有修改算法、reward、配置或实验结果，也没有启动训练。

当前强基线已固定命名为 D（CFC-QMIX）。本轮另清理 24 个旧工程/重复产物（含 4 张工程图片、2 个短程工程模型）及 36 个空目录，保留有效开发实验与验收记录；详见 [D 命名与清理回执](metadata/cleanup/20261018_method_d_cleanup/receipt.json)。

## 当前C/D版本发布整理（2026-10-21）

活动学习方法仅C、D，固定策略和共用历史回归输入保留。已核对LJ旧版为2026-10-14基线，已沿原目录发布C/D三seed40k源码、配置、测试、论文材料及紧凑真实结果；完整模型和大原始轨迹保留在本地，本次Git版本不构成新的完整模型恢复包。原训练工作区HEAD与索引保持原样，旧标签和Release保留。仅删除三份哈希相同的汇报预检查副本，修复过时索引及失效链接；不修改学习代码、reward、配置或实验结果。实际发布身份以核验回执为准。

本轮发布前验收：104项测试及17项子测试通过，862个科学输入文件字节一致；两份实验导航README按实际完成状态更新。见[清理与验收回执](metadata/cleanup/20261021_cd_publish/receipt.json)和[发布范围清单](metadata/publication/20261021_cd40k/publication_manifest.json)。

源码快照已推送至[LJ仓库](https://github.com/lijing666743/LJ)，远端README与清单原始blob身份回读一致；固定版本入口为[cd-40k-20261021](https://github.com/lijing666743/LJ/tree/cd-40k-20261021)，见[发布核验](metadata/publication/20261021_cd40k/remote_snapshot_receipt.json)。本次未上传新的完整模型恢复包，原实验工作区可继续沿既有模型路径使用。

</details>
