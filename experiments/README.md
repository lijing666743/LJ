# 实验配置索引

<!-- experiment-navigation-20261030 -->
2026-10-30最新状态：D-Shared、D-LR、D−Event、Shared−Event、D−TX-Pair、D−Responsibility及Shared−Responsibility七个变体均已完成seed42固定40k训练及对应冻结评估验收；本次只整理索引，配置内容、hash与路径保持不变。方法、最终比较和冻结记录数量见[消融导航](../sections/results/20261030_EXPERIMENT_NAVIGATION.md)。以下配置数量与启动状态保留为历史时点说明。


当前C/D配置内容与位置保留，完成状态以[当前实验状态](../docs/results/CURRENT_EXPERIMENT_STATUS.md)和真实产物为准。

| 配置族 | 内容 | 当前状态 |
| --- | --- | --- |
| [task-allocation/configs/](task-allocation/configs/) | 8份C独立训练及续训配置 | C seed42/43/44各40k完成；A/B的8份独立配置已退役删除 |
| [strong-baselines/](strong-baselines/README.md) | 15份D分阶段配置及1份D工程配置 | D seed42/43/44各累计40k训练及十检查点冻结评估已核验 |
| [ablations/d-shared-backbone/configs/](ablations/d-shared-backbone/configs/) | D共享结构CPU工程配置及seed42 8k/16k/24k/32k/40k配置 | 工程及seed42累计40k训练/冻结评估与比较均已核验 |
| [ablations/c-shared-backbone/configs/](ablations/c-shared-backbone/configs/) | C共享结构CPU/CUDA工程配置及固定seed42 40k配置，共3份 | 工程通过；用户已取消后续开发，停止前确认15k，冻结评估验收到8k，产物保留 |
| [ablations/d-route-encoder-lr/configs/](ablations/d-route-encoder-lr/configs/) | 双路径Route编码器学习率匹配的五预算配置，另有工程/恢复检查/默认回归配置 | 工程验收通过；15:05启动seed42首段8k，累计40k单次协议执行中；C共享任务已取消 |

2026-10-24新增D-LR优化控制：仅提高Route私有编码器学习率，Route头仍慢学习率，原JSON和规范身份保留，独立输出不覆盖旧D/Shared模型或结果。生产五段配置已逐字段核对；工程运行不作为开发效果证据。详见[协议与验收](../sections/methods/d_route_encoder_lr_ablation.md)。下文旧配置数量、C启动状态按历史时点阅读。

2026-10-24，原30份C/D及D-Shared配置字节与规范hash保留，新增3份C共享配置后共33份。C固定40k生产配置相对原C40k仅差共享模式和三个输出根；工程配置沿用PPO256/32/8/4，仅缩短环境回合及总预算。C的periodic恢复保留未完成rollout，不能照搬D的final预算扩展。两种共享结构均以固定40k为主报告点，不自动增加seed或预算。定义、冻结入口和验收分别见[D方法说明](../sections/methods/d_shared_backbone_ablation.md)与[C方法说明](../sections/methods/c_shared_backbone_ablation.md)。下文旧配置数量按历史时点阅读；运行指令仍只在聊天提供。

配置数量不等于已完成实验数量。当前`task-allocation/configuration_manifest.json`只登记C活动配置；原发布身份保留在历史ABC清单中，不能将历史清单当作当前文件存在性清单。A/B不再是训练入口，后续组件消融另从完整C/D定义。清理范围见[回执](../metadata/cleanup/20261020_retire_ab/receipt.json)。

当前D seed42/43/44的五段训练及各十检查点冻结评估均已核验；固定40k分别完成425/419/409个任务，三seed同预算比较已整理。本轮不启动新训练。工程配置仅供工程验证。实验目录现共24份配置，只保留C与D；三份测试依赖的旧QMIX配置原样移至 tests/fixtures/configs/qmix_legacy/，四份无测试引用的旧工程/draft配置已删除，见[深度清理清单](../metadata/cleanup/20261020_deep_cd_cleanup/plan.json)。

完整恢复依赖配置、源码、checkpoint和来源合同。新seed配置相对seed42同预算仅改变主seed和三个输出根；同seed后续阶段只增加预算并更换输出根，既有来源身份保留。运行命令仅在聊天提供。
