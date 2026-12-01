# 实验配置索引

保留的消融结果见[第一层实验数据](../logs/experiment_batches.json)。Route 编码器学习率消融已退役。

当前C/D配置内容与位置保留。各批次的正式配置与结果可直接在 [logs 的批次索引](../logs/experiment_batches.json) 中查找。完成状态见[实验结果](../sections/5_results_template.md)。

| 配置族 | 内容 | 当前状态 |
| --- | --- | --- |
| [task-allocation/configs/](task-allocation/configs/) | 8份C独立训练及续训配置 | C seed42/43/44各40k完成；A/B的8份独立配置已退役删除 |
| [strong-baselines/](strong-baselines/README.md) | 15份D分阶段配置及1份D工程配置 | D seed42/43/44各累计40k训练及十检查点冻结评估已核验 |
| [ablations/d-shared-backbone/configs/](ablations/d-shared-backbone/configs/) | D共享结构CPU工程配置及seed42 8k/16k/24k/32k/40k配置 | 工程及seed42累计40k训练/冻结评估与比较均已核验 |
| [ablations/c-shared-backbone/configs/](ablations/c-shared-backbone/configs/) | C共享结构CPU/CUDA工程配置及固定seed42 40k配置，共3份 | 工程通过；用户已取消后续开发，停止前确认15k，冻结评估验收到8k，产物保留 |


2026-10-24，原30份C/D及D-Shared配置字节与规范hash保留，新增3份C共享配置后共33份。C固定40k生产配置相对原C40k仅差共享模式和三个输出根；工程配置沿用PPO256/32/8/4，仅缩短环境回合及总预算。C的periodic恢复保留未完成rollout，不能照搬D的final预算扩展。两种共享结构均以固定40k为主报告点，不自动增加seed或预算。定义、冻结入口和验收分别见[D方法说明（归档）](../metadata/section_notes_20261123.zip "原路径 sections/methods/d_shared_backbone_ablation.md")与[C方法说明（归档）](../metadata/section_notes_20261123.zip "原路径 sections/methods/c_shared_backbone_ablation.md")。下文旧配置数量按历史时点阅读；运行指令仍只在聊天提供。

配置数量不等于已完成实验数量。当前`task-allocation/configuration_manifest.json`只登记C活动配置；原发布身份保留在历史ABC清单中，不能将历史清单当作当前文件存在性清单。A/B不再是训练入口，后续组件消融另从完整C/D定义。清理范围见[回执](../metadata/cleanup/20261020_retire_ab/receipt.json)。

当前D seed42/43/44的五段训练及各十检查点冻结评估均已核验；固定40k分别完成425/419/409个任务，三seed同预算比较已整理。本轮不启动新训练。工程配置仅供工程验证。实验目录现共24份配置，只保留C与D；三份测试依赖的旧QMIX配置原样移至 tests/fixtures/configs/qmix_legacy/，四份无测试引用的旧工程/draft配置已删除，见[深度清理清单](../metadata/cleanup/20261020_deep_cd_cleanup/plan.json)。

完整恢复依赖配置、源码、checkpoint和来源合同。新seed配置相对seed42同预算仅改变主seed和三个输出根；同seed后续阶段只增加预算并更换输出根，既有来源身份保留。运行命令仅在聊天提供。
