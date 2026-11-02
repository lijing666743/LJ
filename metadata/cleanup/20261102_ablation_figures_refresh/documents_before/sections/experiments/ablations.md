# 消融实验目录

[返回总入口](README.md) · [综合判断与完整指标](../results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md) · [固定40k总表](../../dashboard_logs/ablations/review_20261102/development_final40k.csv) · [全部已核对检查点评估](../../dashboard_logs/ablations/review_20261102/verified_development_checkpoints.csv)

以下完整开发消融均为训练seed42、固定40k；基准D/Shared与各控制的605任务成绩见总表。表中“暂留/不采用”是研究判断，相关记录均保留。

| 实验 | 方法/边界 | 配置 | 原始日志与模型 | CSV | 验收 |
|---|---|---|---|---|---|
| D-Shared，共享结构 | [方法](../methods/d_shared_backbone_ablation.md) | [配置](../../experiments/ablations/d-shared-backbone/) | [日志](../../logs/ablations/d_shared_backbone/) | [表](../../dashboard_logs/ablations/d_shared_backbone/) | [审计](../../metadata/audits/ablations/20261023_shared_backbone/) |
| D-LR，编码器学习率 | [方法](../methods/d_route_encoder_lr_ablation.md) | [配置](../../experiments/ablations/d-route-encoder-lr/) | [日志](../../logs/ablations/d_route_encoder_lr/) | [表](../../dashboard_logs/ablations/d_route_encoder_lr/) | [审计](../../metadata/audits/ablations/20261024_d_route_encoder_lr/) |
| D/Shared−Event，事件Q | [方法](../methods/d_route_event_ablation.md) | [配置](../../experiments/ablations/d-route-event/) | [两臂日志](../../logs/ablations/d_route_event/) | [表](../../dashboard_logs/ablations/d_route_event/) | [审计](../../metadata/audits/ablations/20261025_d_route_event/) |
| D−TX-Pair，成对监督 | [方法](../methods/d_tx_pair_ablation.md) | [配置](../../experiments/ablations/d-tx-pair/) | [日志](../../logs/ablations/d_tx_pair/) | [表](../../dashboard_logs/ablations/d_tx_pair/) | [审计](../../metadata/audits/ablations/20261026_d_tx_pair/) |
| D−Responsibility | [方法](../methods/d_responsibility_ablation.md) | [配置](../../experiments/ablations/d-responsibility/) | [日志](../../logs/ablations/d_responsibility/) | [表](../../dashboard_logs/ablations/d_responsibility/) | [审计](../../metadata/audits/ablations/20261027_d_responsibility/) |
| Shared−Responsibility | [方法](../methods/shared_responsibility_ablation.md) | [配置](../../experiments/ablations/shared-responsibility/) | [日志](../../logs/ablations/shared_responsibility/) | [表](../../dashboard_logs/ablations/shared_responsibility/) | [审计](../../metadata/audits/ablations/20261029_shared_responsibility/) |
| Shared＋均分TD | [方法](../methods/shared_uniform_credit_ablation.md) | [配置](../../experiments/ablations/shared-uniform-credit/) | [日志](../../logs/ablations/shared_uniform_credit/) | [表](../../dashboard_logs/ablations/shared_uniform_credit/) | [审计](../../metadata/audits/ablations/20261030_shared_uniform_credit/) |

最新两seed三组不在此表重复，见[责任信用证据](credit_evidence.md)。Physical关闭及Route整包关闭仍是方案，不能按目录或方法文件存在就认定完成。
