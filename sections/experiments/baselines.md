# 方法与强基线

[返回总入口](README.md)

| 实验 | 配置 | 日志/模型 | 结果/验收 |
|---|---|---|---|
| C：CA-GAT-MAPPO，seed42/43/44 | [配置](../../experiments/task-allocation/) | [日志](../../logs/C/) | [原方法状态与结果](../../docs/results/README.md) |
| D：CFC-QMIX，seed42/43/44 | [配置](../../experiments/strong-baselines/) | [日志](../../logs/strong_baselines/development/c_feature_credit_qmix/) | [方法报告](../results/20261018_C_FEATURE_CREDIT_QMIX.md)、[审计](../../metadata/audits/qmix_c_matched/) |
| Heuristic、Local等固定策略 | [实现](../../src/policies/) | 随各冻结评估的原记录保存 | 不另算训练seed或训练步 |

D内部名称为`c_feature_credit_qmix`，保留原名称可与配置、manifest和审计相互查找。C/D在旧五场景上的三seed成绩属于方法比较，不能当作只换一个模块的干净消融；下一阶段同20场景桥接尚未执行，见[实验计划](../planning/20261102_NEXT_EXPERIMENTS_PLAN.md)。
