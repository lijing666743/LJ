# Route事件Q监督单项消融实施记录（2026-10-25）

用户已授权第一波：原D−Event与Shared−Event，各自seed42从零训练至固定40k，8k→16k→24k→32k→40k串行推进，累计新增80000真实步。实现及工程验收已通过，北京时间2026-10-25 11:45:59已启动D−Event首段8k CUDA开发训练；Shared−Event尚未启动，等待第一臂完整40k结束。不增加其他seed，不执行后续模块消融，C共享保持取消。动态状态以[run_state.json](../../metadata/audits/ablations/20261025_d_route_event/run_state.json)为准。

仅将`training.qmix.route_event_supervision_mode`从默认`event_q_on_v1`改为`event_q_off_v1`，从总优化目标移除Route事件Q损失。仍计算被动事件标签与原始诊断loss，任务价值损失系数0.5及target/bootstrap、团队TD、责任TD、TX成对差值系数0.5与shadow协议保留。Route动作评分网络仍由团队/责任目标学习；不能把本轮称整个Task-Event机制关闭。

两条链分别继承各自原D/Shared的结构、参数初值规则、legacy学习率分组、奖励及动作权限；不采用D-LR的编码器提速。每4k以CPU冻结评估原五场景1042—1046及三固定基线，每版40k最终十点200条，网络更新0。原D/Shared各点只读复用，不重新训练。新off臂的独立被动行为记录只用于描述新臂，旧on日志不存在的任务/动作细节不得补造或直接做四格行为结论。

修改前已冻结203份文件（157份Python来源、44份原JSON配置及其他入口/依赖文件），与已完成D-LR的Python来源表一致。快照位于`metadata/reference/frozen_runtime/pre_d_event_20261025`，manifest SHA为`370afded4d655c48577c8424cac552923063c2e91267413d624d45c139cd0398`；新增`python -m src.frozen_pre_d_event_runtime -- ...`用于严格回到本次修改前源码。更早的原D/C/Shared模型继续使用与各自来源匹配的既有冻结入口，不能混用不同来源版本。原模型、配置和结果未被覆盖。

工程门槛：两结构的单项loss/裁剪前梯度减法、TV/主目标继续学习、默认on配置身份与真实训练状态一致、跨模式恢复拒绝、CPU/CUDA非空Adam/replay/RNG/信用状态完整恢复、冻结评估更新0及遥测中立性。所有门槛实际通过后才可启动开发监督链；失败保留现场，不自动重启。

训练与评估沿用`D:/Miniconda/python.exe`、现有torch/CUDA环境，不升级依赖。真实步、shadow步、pair数和实际更新独立记账；不把同真实步写成相同总计算量。固定40k为主结果，8k工程与中间冻结分数不能决定选择性延长或隐去低点。

## 实际验收证据

- [01_preflight.json](../../metadata/audits/ablations/20261025_d_route_event/01_preflight.json)：130个不同测试、Gate0另5子测试全部通过；初始化、单项loss与裁剪前梯度减法、保留TV/责任/成对学习、模式身份及错误恢复拒绝均覆盖。初次测试临时目录和tuple变异夹具问题保留记录，只计最终不同测试。
- 原44份JSON配置字节不变，43个可加载配置的canonical hash与冻结版逐项相同。默认D/Shared/D-LR各自旧/新两次真实64步、15次更新的online/target/Adam/replay/RNG/信用/历史及合同摘要精确一致。
- 两结构分别在CPU及CUDA真实256步/63更新后完整恢复并延伸到512步/127更新，四条工程链均通过；恢复检查执行步、更新与旧步重放均为0，原历史前缀和源模型不变。共80条32-slot冻结工程评估、20份learned任务/服务记录通过来源、轨迹、任务及能量对账。
- [真实评估/比较流程工程验收](../../logs/engineering/d_route_event_20261025/progress_integration/validation.json)：genuine旧on工程记录只读复用，两新臂真实8→16步，160条4-slot冻结记录，完整四格CSV与继承流程通过，完工后禁止模型/环境调用仍可复核8个缓存点。这些不是500-slot/605任务开发成绩。
- 遥测独立38项测试及两结构真实短训练后的Noop/采集对照通过，动作、外生/隐藏轨迹、指标、模型及RNG均不变。训练保留原五项raw loss与样本数，off额外明确优化事件loss/样本为0；原始事件诊断loss可非零。没有历史训练梯度补回或四格行为因果结论。

正式来源锁定163份Python与10份生产配置；实际监督会话2269，初始campaign PID20672、trainer PID26304仅为启动身份，后续以state为准。只读进度通知id为`d`：每10分钟轻量检查、北京时间每半小时汇报，新阶段真实验收后直接出表；两臂40k和最终四格展示完毕后删除通知，不增加实验。20261024单次夜间窗口已结束，不自动重复每日停训。

第一臂缺Shared−Event时仅展示已验证三格，明确待训练，不预测缺格或提前计算完整交互。最终完整CSV应位于`dashboard_logs/ablations/d_route_event/seed42/shared-event-off/40k/comparison/D_DShared_Event_seed42_through_40000.csv`，当前尚不存在开发冻结成绩。
