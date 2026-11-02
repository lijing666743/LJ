# 两seed责任信用证据

[返回总入口](README.md) · [六行最终CSV](../../dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv) · [综合解释](../results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)

训练seed42/43，每模型固定40k；20个场景2026103100—2026103119，各模型实际生成2373任务。120条保存的冻结学习策略记录中，最后一轮OFF43仅新增20条，其余100条复用。两训练seed作配对描述，不称显著或等价。

| 部分 | 方法 | 运行/验收 | 原始结果 | 汇总 |
|---|---|---|---|---|
| 三个seed42既有模型独立验证＋ON43/Uniform43训练和最终验证 | [协议](../methods/credit_evidence_20261031.md) | [审计](../../metadata/audits/credit_evidence/20261031/) | [日志](../../logs/credit_evidence/20261031/) | [首对表](../../dashboard_logs/credit_evidence/20261031/matched_pair_all_models.csv) |
| OFF43训练和最终验证 | [方法](../methods/credit_evidence_off43_20261101.md) | [审计](../../metadata/audits/credit_evidence/20261031_off43/) | [日志](../../logs/credit_evidence/20261031_off43/) | [六模型表](../../dashboard_logs/credit_evidence/20261031_off43/) |
| 当前逐场景和跨seed分析 | [综合报告](../results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md) | [只读分析核对](../../logs/analysis/ablation_review_20261102/) | [逐场景表](../../dashboard_logs/ablations/review_20261102/shared_credit_per_scene.csv) | [比较图](../../plots/ablations/review_20261102/) |

前链80k与OFF43新增40k均已结束；seed43三组共120k，每组40k。旧验收浮点修复、原失败现场与零训练恢复记录仍在前链审计内，不删除或改写旧失败来制造成功。
