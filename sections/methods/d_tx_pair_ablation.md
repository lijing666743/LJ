# TX成对差值监督单项消融（2026-10-26）

用户在本聊天同意暂缓补充训练seed，授权先准备D−TX-Pair，工程检查通过后按此前方式训练。本轮只有原D双路径结构的seed42一条链，从零训练至固定40k；8k→16k→24k→32k→40k串行推进。工程验收已通过，北京时间2026-10-27 06:25:37已在唯一原生会话44405启动首段8k CUDA训练；真实步数及动态阶段以[运行状态](../../metadata/audits/ablations/20261026_d_tx_pair/run_state.json)为准。授权原文见[authorization.json](../../metadata/audits/ablations/20261026_d_tx_pair/authorization.json)。

## 消融对象与目的

本轮测试TX成对差值辅助监督是否为完整D带来收益。原方法在相同决策起点下，通过冻结贪心策略的shadow延续，形成发送与空闲两种选择的成对回报差，再监督TX上层二元Q差值。这里仅将该辅助损失的外层系数从0.5改为0，配置为`training.qmix.tx_pair_supervision_mode=paired_q_off_v1`。

设$Q_T,Q_I$分别为TX上层发送与空闲评分，$G_T,G_I$为成对shadow回报，原始成对损失为

\[
L_{\mathrm{pair}}=\tfrac12\operatorname{mean}\left[(Q_T-Q_I)-(G_T-G_I)\right]^2.
\]

完整D的优化目标保留团队TD、责任TD、Route事件Q与任务价值等项，并包含$0.5L_{\mathrm{pair}}$；本轮只移除此项。TX网络、发送动作及其通过团队/责任TD的学习继续保留。Route事件Q保持开启，任务价值系数仍为0.5，双路径结构、legacy学习率分组、回放、目标网络、奖励、探索与梯度裁剪协议沿用原D。因此参照是原完整D，而不是D−Event。

shadow采集、成对标签与原始`tx_pair_loss`仍保留；原始loss可以非零。实际关闭的判据是`tx_pair_optimized_loss=0`、`tx_pair_supervision_coefficient=0`与`tx_pair_applied_samples=0`。这是监督作用消融，不能写成整个TX机制关闭或shadow计算成本被移除。真实环境步、shadow步、pair数量与优化更新分别记账。

## 对照与验收协议

- 仅seed42、40000新增真实训练步；不补43/44，不追加其他模块消融，不按中间最好点选择结果或延长预算。
- 每4k检查点使用CPU冻结评估场景1042—1046，包含learned及local_only、heuristic、random三固定基线。每点20条，每8k阶段新增40条，最终10点共200条；固定40k为主结果。
- 原D各检查点既有冻结记录只读复用；核对配置、场景外生轨迹、固定基线、原始JSONL、summary与CSV的一致性。比较完成数/605、完成率、总执行能耗、总能耗除总完成数及完成数加权时延。
- 先验证默认行为、单项损失与裁剪前梯度变化、保留主目标的学习、模式身份及错误恢复拒绝，再执行CPU/CUDA短轨迹、非空Adam/replay/RNG完整恢复与冻结评估检查。工程horizon32/4结果不作605任务开发成绩。
- 阶段间完整恢复online、target、Adam、replay、RNG、信用采集状态与历史，不重放旧训练步。唯一原生监督器串行执行，失败保留现场，禁止自动重启。
- 新实验的被动行为遥测只用于描述新臂，不补造原D缺失的行为记录。单seed差异只作描述性结论，不称显著或证明普遍因果关系。

## 来源及运行边界

修改前逐字节冻结230份Python/JSON来源文件于`metadata/reference/frozen_runtime/pre_d_tx_pair_20261026`，manifest SHA256为`0526f8c1875fe136bc73c237752cda2ca64bb50b3ef271caf42b48022667f6f8`。旧模型、配置和结果保留；旧检查点应由对应冻结运行时读取。沿用`D:/Miniconda/python.exe`及现有依赖。

生产配置位于`experiments/ablations/d-tx-pair/configs/`；训练、CSV和审计分别位于`logs/ablations/d_tx_pair/`、`dashboard_logs/ablations/d_tx_pair/`及`metadata/audits/ablations/20261026_d_tx_pair/`。通过工程检查并启动后，沿用10分钟只读检查、北京时间每半小时进度汇报，新阶段验收后直接在本聊天展示新增检查点。最终40k、200条冻结记录与比较验收通过并展示后删除本轮通知。20261024单次夜间停训窗口已过期，不重复执行。

## 实际工程证据及启动

[工程预检](../../metadata/audits/ablations/20261026_d_tx_pair/01_preflight.json)记录163项不同测试及Gate0另5个子测试通过。损失和裁剪前梯度检查证实只移除0.5倍成对项；默认配置身份、错误模式拒绝、优化器分组和被动遥测中立性均通过。两项旧监督器测试原先引用已完成生产输出，现改为独立测试目录；初次失败记录保留，复查31项监督器测试全部通过，无需改变学习算法。

冻结快照中的65份原JSON逐字节未变，64份可加载配置的canonical hash与冻结版一致。D、D-Shared、D-LR、D−Event、Shared−Event五种既有配置各以旧/新源码实际训练64步、15次更新，online、target、Adam、replay、RNG、信用状态及历史摘要与合同全部精确一致。

CPU与CUDA各实际完成256步/63次更新→512步/127次更新的完整恢复，恢复检查中的执行、更新、旧步重放均为0；采集的pair标签与raw pair loss非空，优化pair loss与应用样本始终为0。两套512步模型各有20条32-slot冻结工程记录，检查点不变、网络更新0。另一次真实8→16步流程验证累计80条4-slot冻结记录、原D只读引用、同预算CSV及4个缓存点禁止模型/环境调用时的复查。这些都不作605任务开发成绩或收敛结论。

[实际启动核验](../../metadata/audits/ablations/20261026_d_tx_pair/launch_validation.json)记录原生会话44405及初始监督PID30372、训练PID8960；后续以运行状态为准。此前独立后台启动请求未进入监督状态，原记录保留；实际训练由本原生会话唯一执行。只读通知id为`d-tx-pair`，按10分钟检查、北京时间整点/半点简报，新阶段验收后直接出表，最终40k及200条冻结记录和最终表展示后删除通知。当前尚无本轮开发冻结成绩。
