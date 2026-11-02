# D 共享单路径消融：定义、实现与工程验收

更新：2026-10-23。用户已授权实现。当前主方法采用完整 D（CFC-QMIX），C 保留为学习方法对照；本文件登记 D-Shared 结构消融，不改变原 C/D 成绩。

## 消融问题与唯一结构干预

检验卸载决策和资源调度是否需要各自学习时空表示。完整 D 有独立 Route/Main 编码器；D-Shared 将两者合并为一套 self/public encoder、GATv2 与 GRU，只有一份循环隐藏状态。共享的是参数、空间及候选端点表示、时序表示和记忆，不只是在两个独立网络之间传递同一个 GRU 输出。

| 项目 | 完整 D | D-Shared |
| --- | --- | --- |
| 内部方法 ID | `c_feature_credit_qmix` | 相同，配置模式与 hash 区分变体 |
| `training.qmix.c_feature_backbone_mode` | `dual_private_v1`，历史等价默认值 | `shared_single_v1` |
| 空间/循环编码 | Route/Main 分别一套 | 只执行一套，完整输出供两类决策复用 |
| 每 UAV 运输的循环状态 | 128+128=256维 | 单份128维 |
| Agent 参数量 | 504362 | 292906 |
| Route/TX/CPU 各评分头 | 原定义 | 保留相同定义及初值 |
| 35维关系、动作支持、CPU最后机会约束 | 原定义 | 保留 |
| mixer、Double-Q、回放与团队 TD | 原定义 | 保留 |
| 责任/Route事件/任务价值/TX成对信用 | 原定义 | 保留原目标、系数和采集预算 |

减少的211456个参数来自45个 Route 编码参数张量。构造时先完成原 D 的初始化，再删除这四个 Route 编码模块，因此全部保留参数与相同 seed 的完整 D 初值逐张量一致，不额外消耗随机数。共享版 Route 候选端点也来自同一次共享 GAT，未暗中保留第二条空间路径。

TX 上层 Transmit/Idle 原本有自己的无循环候选模块，本次仍保留；Main 时序上下文用于 TX 目的地/资源评分及 CPU。共享路径不等于将 QMIX mixer 与 agent 编码器合并。

## 代码入口与学习率

- `src/models/c_feature_qmix_shared.py`：独立共享类、单次编码、128维检查和共享结构合同。
- `src/models/factorized_gat_qmix.py`：按明确配置模式选择双路径或共享网络。
- `src/config.py`：模式合法性；默认双路径字段从规范身份中剔除，原24份C/D配置不需要改写、原配置hash保留；共享模式进入新hash。
- `src/models/qmix_trainer.py`：checkpoint按来源模式保存/检查结构合同，训练记录写出模式。
- `src/evaluation/qmix_runner.py`、`qmix_checkpoint_progress.py`：按来源构造、拒绝模式错配，评估manifest和CSV显式标注模式。

共享编码器使用基础学习率0.0003，Route专属评分头保留0.1倍即0.00003。优化器根据实际模块的 `route_parameter_prefixes` 分组，每个参数只进入一个组。

为保留既有C接口和信用配置校验，配置中的 `training.mappo.route_private_backbone=true` 沿用原D构造模板。共享结构的实际控制字段是上述QMIX模式；共享类完成构造后，运行中 `backbone.route_private_backbone` 和 `backbone.spec.route_private_backbone` 均为false，Route四个编码模块从注册网络删除，checkpoint结构合同也记录false。不能仅凭继承的MAPPO字段判断实际网络。

双路径 Route 编码器原本使用慢学习率，共享后该参数分工自然变化；参数容量也减小。因此本轮检验“现有双路径方案与所定义共享方案”的整体差异。若论文需要专门声称容量无关或梯度冲突得到证明，还需要容量/优化匹配对照或直接梯度证据。

## 独立配置和使用边界

- [CPU工程配置](../../experiments/ablations/d-shared-backbone/configs/d-shared-seed42-engineering.json)：32时隙每回合、8回合、256真实步，已执行。
- [seed42的8k开发配置](../../experiments/ablations/d-shared-backbone/configs/d-shared-seed42-8k.json)：500时隙每回合、16回合、8000真实步，沿用原D的CUDA设置，训练及两个检查点冻结评估已完成。
- [seed42的16k续训配置](../../experiments/ablations/d-shared-backbone/configs/d-shared-seed42-16k.json)：32回合、累计16000真实步；仅增加两项预算和更换三个输出根，从共享8k完整状态恢复，已启动。

8k配置与原D seed42 8k只相差共享模式及三个隔离输出根。原24份配置与旧模型路径保留。共享版独立初始化，不从完整D训练权重删模块续训；跨结构恢复被拒绝。后续开发仍按已讨论的8k→16k→24k→32k→40k协议推进，4k/8k与固定40k口径不变；本轮只准备首段，不代表已完成整组实验。

## 工程验收与真实产物

本次使用 `D:/Miniconda/python.exe`、CPU float32执行工程训练和冻结评估，包和运行时版本记录在[工程核验](../../metadata/audits/ablations/20261023_shared_backbone/engineering_validation.json)。沿用项目环境及既有奖励/loss/seed协议，没有安装或升级依赖。技能引用的外部 `C:/Users/didgm/` 环境合同在本机不存在，因此采用仓库 `environment/README.md`、实测依赖清单和当前解释器核验；未引入技能通用默认超参数。

| 验收项 | 实际结果 |
| --- | --- |
| 专项与回归 | 161个不同测试用例覆盖；三轮60/89/28通过，包含重跑，不能将三轮数量相加当成独立测试数 |
| 专项结构 | 同seed共同参数/初始Q和动作一致；单次编码/候选复用；Route、TX、CPU均向共享编码器反传；35维投影梯度存在 |
| 生命周期 | 非空optimizer/replay/随机流/信用状态精确恢复；恢复后的后续更新一致；整回合预算扩展通过 |
| 原入口实际执行 | `main.py` 工程配置完成256真实步、8回合、63次更新、15次target同步 |
| 辅助采集 | 2对真实TX标签、74额外shadow步，未计入256真实主轨迹步 |
| 工程冻结评估 | 128/256步两个检查点，共40条方法/场景记录，更新0，无Adam构造；模式、外部轨迹和守恒通过 |
| 输出核验 | 8行CSV与JSON计数/指标一致，最终checkpoint/更新记录一致，Dashboard已解码并实际查看 |
| CUDA | MX450共享前向/反向检查通过；没有执行新的CUDA优化或8k训练 |

初次生命周期夹具设置了96步总预算，小于原256步信用窗口，按原协议不会采集pair，导致“必须有pair”的夹具断言失败；修正的是测试总预算，未改变实际采集规则。随后全部验收通过。

工程阶段只有8回合，信号状态为 `insufficient-horizon`；其曲线不说明收敛或消融优劣。正式结构效果需要同预算、多seed开发与后续独立测试。

## 原版本运行与默认D回归

修改前已将172份原源码、配置及Gate0测试按字节冻结到 `metadata/reference/frozen_runtime/cd40k_20261023/`。`src/frozen_runtime.py` 校验固定manifest及逐文件SHA256，再以原工作区作为cwd运行冻结 `main.py`，没有放宽checkpoint源码校验或改写旧模型。

原24份活动C/D配置字节与快照一致。冻结入口实际通过help及旧版严格loader的工程checkpoint测试；当前新源码正确拒绝旧指纹。已有旧C/D模型应使用该冻结入口；快照固定源码，不固定Git HEAD、设备或已安装依赖，C的原Git/periodic恢复限制仍生效。

另用修改前冻结代码与当前默认双路径代码分别执行相同64步、15次更新。online、target、optimizer、随机流、信用选择状态、学习更新与回放学习内容一致，见[默认D科学状态对照](../../metadata/audits/ablations/20261023_shared_backbone/original_D_science_parity.json)。

首次完整摘要不一致已定位为新增模式字段导致的两个pair `initial_state_digest` 审计差异：环境状态指纹直接递归配置dataclass字段，不使用规范config hash。该字段不进入信用目标；仅在比较副本中剔除此明确审计字段及新增episode模式字段后，其余完整状态一致。没有修改环境指纹、削弱隔离检查或改写原数据；同版本内的精确恢复测试仍比较全部状态。

## 下一步

首段seed42 8k已完成225次更新、29706额外shadow步、53对标签，以及4k/8k共40条冻结记录；数值和证据见[开发结果](../results/20261023_D_SHARED_SEED42_8K.md)。共享版8k完成374/605，完整D为352/605，当前证据不支持宣称双路径更优。首段用于检查开发学习信号，不能按早期分数筛掉版本或替代固定40k、多seed结论。

2026-10-23已先展示结果，再按用户新授权启动8k→16k续训。10项针对性测试及真实CUDA全状态恢复检查通过，完整摘要一致，恢复检查执行环境步/更新/重放均为0。16k预期累计481次更新，学习率、epsilon退火和其他科学设置保持原协议，额外shadow成本以实际运行记录为准。结束后用现有续训评估入口继承原4k/8k，只新增12k/16k CPU冻结评估，不复制或改写旧检查点与旧评估。当前授权只执行到累计16k，后续阶段按用户安排推进。

上述16k阶段现已完成，用户已进一步授权16k→24k，本段续训已启动。24k配置仅修改两项QMIX预算和三类输出根，与原D24k仅差共享模式和输出根；11项针对性测试及实际CUDA全状态恢复检查通过，源完整摘要为`56548aa03ec4fbeb106ea077c2be9dc2fb2aedf6bdd78a6668c7638dcd497729`，恢复检查无环境步、优化更新或旧步重放。目标48回合/24000真实步/737次更新，继承原四个检查点评估，只新增20k/24k，整个系列120条记录。原D对照JSON及逐文件hash已固定，后续只读比较，不重新运行原D。预检一度将原D清单名误写为manifest.json，已修正为实际evaluation_manifest.json，错误现场及实际通过的恢复输出保留；原模型与原数据未改变。当前仅执行到24k，实际结果和shadow成本需待运行产物产生后核验，见[24k预检](../../metadata/audits/ablations/20261023_shared_backbone/seed42_24k/01_preflight.json)。

24k阶段及其同预算比较已完成；用户现已授权并启动24k→32k。新[32k配置](../../experiments/ablations/d-shared-backbone/configs/d-shared-seed42-32k.json)仍仅增加两项QMIX预算并更换三输出根，科学设置与原D32k匹配。11项针对性测试及真实CUDA恢复检查通过，完整状态摘要为`4ee09ce60d91dbac7c967b6991a1345df73d7e30da0e0e7dd73b4c68422f9b6d`，恢复检查的环境步、更新与旧步重放均为0。目标64回合/32000真实步/993次更新，祖先链保留8k、16k、24k；继承六个已完成评估点，只新增28k/32k，整个系列160条记录。实际32k成绩和shadow成本尚未产生；本次不自动扩展到40k，见[32k预检](../../metadata/audits/ablations/20261023_shared_backbone/seed42_32k/01_preflight.json)。

32k训练、八检查点冻结评估及同预算比较现已完成。用户最新授权继续32k→40k，新[40k配置](../../experiments/ablations/d-shared-backbone/configs/d-shared-seed42-40k.json)仅增加两项QMIX预算并更换三输出根，相对原D40k仅差共享模式和输出根。11项针对性测试及真实CUDA恢复检查通过；完整恢复摘要为`30c0ce0627b072a2f552dd39149e9c62d3f0cc05c1a9308c5fb9d889319b3424`，检查执行的环境步、优化更新及旧步重放均为0。已启动单个续训监督会话，起点64回合/32000步/993次更新，目标80回合/40000步/1249次更新；epsilon保持0.05，祖先链保留8k、16k、24k、32k。结束后核验实际训练产物，继承八点160条评估，只新增36k/40k40条CPU冻结记录，整个系列200条，评估更新0；原D真实记录及九份来源hash已固定，只读比较。以固定40k作为主要报告点，36k用于观察过程，不按最好中间点选择结论；单seed开发不代替最终结构优劣证据。本轮不自动追加预算或seed，实际进度见[40k执行状态](../../metadata/audits/ablations/20261023_shared_backbone/seed42_40k/run_state.json)和[预检](../../metadata/audits/ablations/20261023_shared_backbone/seed42_40k/01_preflight.json)。
