# CFC-QMIX 单向 Main → Route 残差实验（seed42）

D-Fixed 和 D-Gated 均从零训练，按 8k、16k、24k、32k、40k 分段验收，各完成 40,000 真实环境步、80 个回合和 1,249 次优化器更新。固定版使用 0.1 残差权重，门控版使用观测条件标量门。两组在 CPU 上各评估 20 个共同开发场景，共 40 个新评估回合。D42 和 D-Shared42 的同场景记录来自既有冻结评估。逐场景核对了外生轨迹哈希和生成任务数。本次评估参数更新为 0。

| 模型 | 按时完成数 | 按时完成率 | 总执行能耗（J） | 单位完成能耗（J） | 已完成任务平均时延（ms） |
|---|---:|---:|---:|---:|---:|
| D42 | 1,709 / 2,373 | 72.02% | 763.43 | 0.4467 | 364.0 |
| D-Shared42 | 1,784 / 2,373 | 75.18% | 794.39 | 0.4453 | 365.7 |
| D-Fixed | 1,765 / 2,373 | 74.38% | 782.58 | 0.4434 | 368.1 |
| D-Gated | 1,752 / 2,373 | 73.83% | 776.97 | 0.4435 | 353.8 |

相较原 D42，D-Fixed 和 D-Gated 的按时完成率分别提高 2.36 和 1.81 个百分点。D-Shared42 的完成率最高。D-Gated 比 D-Fixed 少完成 13 个任务，已完成任务平均时延短 14.3 ms。结论适用于 seed42 的这一组开发场景。门控版 40k 在最近四个训练回合的 8,000 个观测上，门值均值为 0.1228，标准差为 0.01145，范围为 0.0885–0.1490。

- [模型汇总表](../../dashboard_logs/ablations/d-main-to-route/seed42/development20/model_summary.csv)和[逐场景记录](../../dashboard_logs/ablations/d-main-to-route/seed42/development20/per_scene_metrics.csv)
- [冻结评估验收](../../logs/ablations/d-main-to-route/campaign_20261118/development20_retry_01/comparison.json)
- [固定版配置](../../experiments/ablations/d-main-to-route/d-main-to-route-fixed-seed42-40k.json)和[门控版配置](../../experiments/ablations/d-main-to-route/d-main-to-route-gated-seed42-40k.json)
- [分段训练计划和启动参数](../../logs/ablations/d-main-to-route/campaign_20261118/plan.json)
- [固定版 40k 训练验收](../../logs/ablations/d-main-to-route/campaign_20261118/fixed/40k/validation.json)和[门控版 40k 训练验收](../../logs/ablations/d-main-to-route/campaign_20261118/gated/40k/validation.json)
- [本批发布清单与模型校验值](../../metadata/publication/20261119_d_main_to_route/manifest.json)

首次评估入口在执行任何场景前退出。修复入口后使用原检查点完成评估。大型检查点保留在本地，清单中的模型路径和哈希记录的是本地验收身份。
