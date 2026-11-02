# seed43三组对照的OFF组条件衔接

**2026-11-01衔接更新：** 前链已于北京时间10:48:27完成。恢复原生会话68717实际退出0，两个40k/80回合/1249更新及各20条最终冻结记录、比较均PASS，原模型/配置SHA和零训练恢复检查通过，独占锁释放。已在原聊天展示固定40k五行表，并保存`metadata/audits/credit_evidence/20261031_off43/predecessor_completion_evidence.json`；handoff状态为等待下一次小时触发实施OFF43。原90388的验收失败与退出1已保留，经用户“现在可以继续了”授权，仅修复单位标记浮点比较并补缺失评估。下文“保持原样”的在跑边界描述登记时状态；当前以前链完成证据及恢复来源指纹为准。下一次触发可按已有条件授权开展OFF独立实施和实际工程验收，尚不能把7项登记测试称生产就绪。

2026-10-31，用户先询问“那这两跑完是不是责任信用关闭也得跑啊”，在获知补OFF seed43从零40k、三组共120k的建议后，回复“欧克，继续上边的泡吧”。按连续语境理解为同意继续当前两组，并在其完成后补齐OFF43。本次新增条件授权40k，不改变当前唯一监督器的80k合同，不重跑seed42，不扩展seed44、Physical、Route整包或规模实验。

## 当前执行边界

正在运行的原生会话90388、监督器初始PID16164保持原样，动态身份仍读取`metadata/audits/credit_evidence/20261031/run_state.json`。该监督器会在两臂之间重新核对全部`src/*.py`身份。因此，当前仅登记独立授权、配置和衔接状态；既不修改已有源码，也不新增`src`模块、不改旧授权/协议/配置/验收、不重启或操作当前进程。登记测试仅检查配置与合同，不加载模型、启动环境或占用GPU。工程验收尚未执行，不将登记测试称OFF生产就绪。

新授权、配置身份和等待状态在`metadata/audits/credit_evidence/20261031_off43/`；配置为`experiments/credit_evidence/20261031_off43/off-seed43-40k.json`。运行输出独立放在`logs/credit_evidence/20261031_off43/`、`dashboard_logs/credit_evidence/20261031_off43/`及`plots/credit_evidence/20261031_off43/`。

## 启动前置条件

1. 前链`run_state.status=completed`且`factual_steps_total=80000`；ON43与Uniform43各40000真实步、80回合、1249更新，两个`02_training_validation.json`均PASS。
2. 两组最终20场景冻结验证均PASS，网络更新与训练调用为0；`matched_pair/comparison.json`、实际JSONL、summary、receipt与CSV一致。
3. 监督器及活动子进程已结束，前链训练锁已释放；原生会话完成状态与终止日志可核实。不得仅凭Get-Process空、心跳静默或缺少文件推断退出。
4. 首对80k最终比较已在本聊天展示。若本次才确认完成，先展示并保存`predecessor_completion_evidence.json`和衔接状态，保留原小时任务，下一次小时触发再实施OFF；无需再次询问用户。

任何前链失败均保留现场并报告，不为补OFF而自动修复、重启或跳过条件。旧`no_more_training_this_wave`只结束旧80k合同，不否定本次单独的条件授权。

## 条件满足后的实施与工程验收

先读AGENTS、README、本安排、授权、等待状态和研究代码技能，核对是否已有OFF43工程或运行现场。修改源码前冻结当前完整源码、入口、依赖和配置并保留匹配旧运行时。允许新增OFF43监督与验收包装器；学习核心已有OFF开关，应保持学习算法和旧配置身份不变，不为通过测试修改旧结果。

OFF43仅把责任TD辅助监督系数1→0；保留raw责任loss及目标，要求实际`responsibility_optimized_loss=0`、`responsibility_supervision_coefficient=0`、`responsibility_applied_samples=0`。共享结构、legacy学习率、团队TD、Route事件Q、任务价值、TX成对监督与shadow、环境责任归因和奖励/动作规则均不变。从零初始化，不能接ON或Uniform检查点续训。预算单臂40k，4k完整恢复检查点保留，仅最终40k在原20个新场景CPU冻结验证；不重评旧seed42和已完成seed43模型。

当前通用`credit_evidence_validation.validate_history`只接受ON/Uniform，不能直接宣称支持OFF；需独立扩展并测试OFF零优化指标。旧共享OFF监督与验收器固定seed42，也不能只改配置数字便复用其PASS。所有新包装器须实际通过配置单项差异、默认行为/旧身份回归、OFF损失与裁剪前梯度减法、主目标保留、CPU/CUDA非空Adam/replay/RNG/信用完整恢复、跨模式错误恢复拒绝、冻结更新0、最终比较和无模型缓存验证。工程结果与2373任务验证成绩分开记录。

工程全部PASS后，在独立审计目录和独占锁下创建唯一OFF原生监督会话；保存实际启动、config/source身份、PID/日志与run_state，并把同一个小时任务更新为OFF只读跟进。若`development_training_started=true`或已有会话/锁，则只读核对，禁止重复启动或盲目恢复。生产失败保留现场，禁止自动重启、杀进程或删数据。

## 报告与结束

继续按北京时间每小时整点在原聊天汇报，先报当前单组真实步/40000、回合/80，再说明三组总计划120000；原80k与新增40k分别登记，不能把单模型称为训练120k。此前60回合独立验证结果已于本聊天展示，后续去重。

OFF43最终40k/80回合/1249更新、20条学习策略冻结记录、零更新/训练调用及最终比较均PASS后，核对实际记录，展示ON/OFF/Uniform在seed42与43的六行对照。分母采用20场景实际生成任务数；总能耗相加、J/完成按总量相除、时延按完成数加权。不称两训练seed显著或等价，不补造旧ON遥测，不挑最好中间点。展示最终表后删除小时任务，本次授权结束。三组seed43合计120k，包含先前两组80k；后续若补seed44三组，需要另计120k，当前不自动启动。
