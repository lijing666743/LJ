# 责任TD辅助监督单项消融（2026-10-28）

用户已授权在D−TX-Pair彻底完成并展示固定40k最终表后，自动实施、工程验收并启动D−Responsibility。前项已完成40000真实步、80回合、1249次更新、200条冻结评估及最终比较，最终表已在本聊天展示；[衔接证据](../../metadata/audits/ablations/20261027_d_responsibility/predecessor_completion_evidence.json)记录了产物一致性及原生会话退出信息。退出阶段的日志刷新异常保留记录，不覆盖旧结果。

本项只关闭完整D中的责任TD辅助损失，配置为`training.qmix.responsibility_td_supervision_mode=responsibility_td_off_v1`。原责任TD外层系数由1变为0；团队TD、Route事件Q系数1、任务价值系数0.5、TX成对差值监督系数0.5保持原值。双路径网络、legacy学习率分组、初始化、探索、回放、目标网络、梯度裁剪、环境奖励、动作与掩码沿用完整原D。新链从零初始化，不从TX-off检查点继续训练，不叠加关闭TX或Route事件监督。

这样可以区分责任TD辅助学习本身的贡献与环境责任归因的贡献。环境中的责任奖励守恒、source/destination分配、终止归因、任务标签及下游Route/TX消费者均保留；责任回报目标继续由同一真实回放上下文计算。`responsibility_loss`记录未乘关闭系数的原始损失，允许非零；责任目标均值、绝对均值及标签样本数只作诊断。关闭的直接证据是`responsibility_optimized_loss=0`、`responsibility_supervision_coefficient=0`和`responsibility_applied_samples=0`。TX shadow采集和成对标签仍按原预算运行。

唯一生产预算为seed42从零40000真实步，按8k、16k、24k、32k、40k串行训练、完整状态恢复、验收、冻结评估和比较。训练使用CUDA，冻结评估使用CPU；每4k检查点对场景1042—1046执行学习策略及local_only、heuristic、random，共20条记录，每阶段新增40条，最终累计200条。原完整D只读复用匹配步数的既有冻结记录，不重训或重评估旧D。

固定40k是主报告点，不选表现最好的中间点。报告完成数/605、完成率、总任务执行能耗J、总执行能耗除总完成数J/完成、以完成数加权的端到端时延s；后两者使用汇总分子分母计算。训练单回合指标不作冻结成绩，单seed差值只作描述性解释，新off遥测不能恢复旧on缺失的行为。

实施前已冻结253个旧源码/配置文件到`metadata/reference/frozen_runtime/pre_d_responsibility_20261028`，匹配运行时入口为`src/frozen_pre_d_responsibility_runtime.py`。默认开启模式从配置规范身份中省略，保持旧配置哈希和默认行为。工程门槛包括损失及裁剪前梯度单项减法、其他目标保留、旧配置与六类旧实际短轨迹一致、跨模式恢复拒绝、CPU/CUDA非空Adam/回放/RNG/信用状态256→512完整恢复、冻结更新0、阶段比较及缓存复用。horizon32/4工程记录不属于605任务成绩。

源码、配置和结果分别使用独立目录，生产监督器使用独占锁；失败保留现场，不自动重启或额外追加预算。工程全部实际通过并核验唯一原生监督器启动后，本聊天保持每小时整点只读汇报。责任TD最终验收及最终表展示完毕后，停止自动任务，不再自动开启其他实验。北京时间2026-10-28 01:18:19，全部工程门槛已实际PASS并在唯一原生会话63778启动首段8k CUDA训练，整臂从零40k；尚无责任TD冻结生产成绩。实际状态以[运行状态](../../metadata/audits/ablations/20261027_d_responsibility/run_state.json)和[衔接状态](../../metadata/audits/ablations/20261027_d_responsibility/handoff_state.json)为准。
