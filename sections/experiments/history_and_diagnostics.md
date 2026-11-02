# 历史、取消实验与诊断

[返回总入口](README.md)

| 内容 | 位置 | 解释 |
|---|---|---|
| C-Shared取消 | [方法](../methods/c_shared_backbone_ablation.md)、[配置](../../experiments/ablations/c-shared-backbone/)、[日志](../../logs/ablations/c_shared_backbone/)、[审计](../../metadata/audits/ablations/20261024_c_shared_backbone/) | 仅部分训练与早期检查点，不补造最终40k |
| D/Shared梯度、回放等冻结诊断 | [分析](../../metadata/audits/ablations/20261024_d_shared_analysis/)、[诊断](../../metadata/audits/ablations/20261024_d_shared_diagnostics/) | 局部探针，不能当独立训练重复 |
| CPU Idle与其他推理规则诊断 | [综合报告历史部分](../results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)、[旧汇总](../results/20261030_ABLATION_REVIEW_AND_DECISIONS.md) | 原正式成绩保留，不以诊断替换 |
| A/B已退役摘要 | [退役回执](../../metadata/cleanup/20261020_retire_ab/receipt.json) | 原模型此前按授权删除，仅按保存摘要追溯 |
| 工程恢复、默认行为、梯度回归 | [工程日志](../../logs/engineering/) | 保留真实成功和失败，不计作生产成绩 |
| 清理和去重记录 | [本次清单](../../metadata/cleanup/20261102_repository_cleanup/) | 不修改科学结论或实验指标 |
