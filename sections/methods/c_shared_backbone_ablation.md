# C共享单路径消融：实现与工程验收

更新：2026-10-24。按用户授权于北京时间05:30开始实施。C仍采用MAPPO；完整D作为当前主方法，C-Shared用于检验同一双路径设计在C中的作用。本文件不预判消融成绩。

## 结构和科学边界

控制字段为training.mappo.c_feature_backbone_mode，默认dual_private_v1从规范身份剔除，shared_single_v1为显式C共享消融；旧30份C/D及D-Shared配置字节与规范hash保留。模板route_private_backbone=true用于相同初始化顺序，实际actor/spec均为false：先完成旧C构造，再移除Route私有self_encoder/public_encoder/graph_encoder/GRU，Route与Main只执行同一套编码、空间及端点表示、GRU和128维状态。

| 项目 | 完整C | C-Shared |
|---|---|---|
| Actor参数量 | 504233 | 292777 |
| 循环状态 | Route128+Main128 | 单份128 |
| 编码调用 | 两条独立路径 | 一次GATv2+GRU，Route/Main共用完整输出 |
| 共享编码学习率 | 原Main0.0003、Route编码0.00003 | 单套0.0003 |
| Route头学习率 | 0.00003 | 0.00003 |
| critic、PPO/GAE、各决策头、35维关系、动作mask和CPU约束 | 原定义 | 保留 |
| 责任、任务事件、候选Route Q/任务价值、TX成对信用 | 原定义 | 保留 |

Route Q对actor特征的detach边界保留，没有为共享结构新增辅助Q→actor梯度。CPU实际学习信号来自joint scheduler的候选评分，旧CPU raw-logit占位不作为梯度证据。此对照同时涉及参数容量和原Route编码学习率分工变化，不能单凭它宣称容量无关或梯度冲突已证明。

实现位于src/config.py、src/models/ca_gat_mappo.py、src/evaluation/actor_loader.py。没有修改PPO updater、GAE、奖励、环境、信用目标或已有输出。共享模式对完整C的信用/解码要求维持严格校验；冻结加载器记录实际false结构和共享mode，双向拒绝共享/双路径错配。

## 原D运行能力保护

修改前180份运行文件按字节冻结至metadata/reference/frozen_runtime/d_shared40k_20261024，manifest SHA256为09c8cb589ef74730e7bb5e53f1e28636df2f36986d4a3e7fe7466a6b986491a8。新入口src/frozen_d_shared_runtime.py固定校验manifest和逐文件hash，保持工作目录下原产物路径；原C/D的旧冻结入口和原模型不动。三项入口保护测试通过，实际严格加载旧D-Shared工程checkpoint通过，没有执行优化或环境步。

另外用冻结源码与当前源码独立构造完整C、完整D、D-Shared，比较actor/critic初始化及同一持久观测batch的前向输出，共484个张量bitwise相等。该验证不声称旧源码与新源码的完整学习轨迹已经重跑比较。

## PPO阶段边界

生产配置只有一份固定40k配置，不从C final扩预算。新增--pause-at-step只对显式C共享模式开放：8k、16k、24k、32k处保存真实PERIODIC_RESUME并暂停，保留未完成rollout、actor/critic、两Adam、policy RNG及已持久化诊断；评估后从同配置periodic恢复。最终40k按原C协议清除64步未满256的尾部。

| 目标真实步 | 回合 | 预期PPO更新 | 预期已优化步 | 预期pending/最终尾部 |
|---|---:|---:|---:|---:|
| 8000暂停 | 16 | 31 | 7936 | pending64 |
| 16000暂停 | 32 | 62 | 15872 | pending128 |
| 24000暂停 | 48 | 93 | 23808 | pending192 |
| 32000暂停 | 64 | 125 | 32000 | pending0 |
| 40000完成 | 80 | 156 | 39936 | 最终64按原协议丢弃 |

以上生产值是验收合同，不是尚未产生的运行结果。执行参数和入口适配位于src/execution.py、src/cli.py、src/runner.py、src/registry.py及Trainer暂停接口；main.py保持轻量。仅生成真实periodic pause收据，不将中途状态写成final或伪造最终图表。

旧Checkpoint V1只持久化每PPO epoch的基础诊断；部分可选被动Route/agent/approx-KL/clip遥测在恢复后为NA，这是既有C协议，aggregate也明确声明。验证对模型、两Adam、RNG、pending、训练计数和全部已持久化history严格逐值比较，不声称所有未持久化内存遥测都能恢复。两个各780步CPU轨迹的这六组最终状态精确一致，实际260/520暂停保留4/8步pending。

## 实际工程验收

- 核心32项覆盖三seed公共参数初始化、真实单次编码/单状态、Route/TX/CPU实际评分梯度、CPU/CUDA、正确LR分组、结构错配拒绝、非空两Adam恢复及后续更新一致。
- 入口10项合同/集成测试通过；其中新增根main.py→CLI→Runner→registry→Trainer的无mock运行，实际64步暂停并保留64步pending，未写final或最终产物。
- 原始入口首次CPU640试验暴露fresh Runner丢失暂停上下文，故该次按640工程预算自然结束；原现场保留。已只补Runner对应上下文判断，并通过上述真实入口测试及独立CUDA暂停/恢复验证，未改学习逻辑。
- CPU独立640步、20回合、2次PPO更新、512已优化步、128最终尾部；checkpoint、aggregate、JSONL/CSV逐字段一致，PNG已解码。
- CUDA独立640步同样2次PPO更新；实际320步暂停、64步pending、真实check-resume前后模型/两Adam/RNG/rollout/history一致，恢复检查执行环境步和更新均0；随后完成640，旧320历史精确继承，源checkpoint保留，JSONL/CSV与图表验收通过。Dashboard已实际查看。
- 新冻结评估模块6项通过：真实shared/dual各320步和1次PPO更新，各两点40条冻结记录；缓存复用不加载旧actor或payload，漂移/非法stage拒绝，评估更新0。短32时隙工程只有35个任务、完成0，不作为效果证据。
- 流程/快照14项通过；最终CSV按record_type统计episode和PPO，而非将遥测行误当回合，JSONL/CSV用流式逐行校验，避免大型日志的重复内存占用。
- 额外整套旧回归未完成，已停止本任务自己的测试进程并保留现场，不计为整套通过。所需专项和独立冻结默认行为验证另有实际结果。

实际审计统一在metadata/audits/ablations/20261024_c_shared_backbone/；工程根在logs/engineering/c_shared_backbone_20261024/及各专项目录。工程训练信号为insufficient-horizon，仅证明实现、训练/恢复、冻结评估及日志链路可运行。

## 授权开发流程

生产配置experiments/ablations/c-shared-backbone/configs/c-shared-seed42-40k.json相对原C40k只增加共享mode和更换三类输出根；仅训练seed42，累计上限40000，不自行增加seed或预算。CPU与CUDA工程配置独立，使用原PPO256/32/8/4几何，640工程步不计入开发曲线。

单个src/training/c_shared_campaign.py监督执行8k→16k→24k→32k→40k：每阶段真实产物验收、每4k CPU冻结评估、原C同预算比较，再继续下一阶段。旧检查点评估原地复用，不重跑原C；原C十点小产物和来源hash已固定。最终十点200条记录、评估更新0，主报告点固定40k，不选最好中间点。失败保留现场并报告，不自动重启或改科学设置；结果仅为单seed开发证据。
