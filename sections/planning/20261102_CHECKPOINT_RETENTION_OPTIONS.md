# 检查点保留方案：已按更保守范围完成

用户已确认候选方案；实际执行只删除72个早期周期点（36.38GiB），保留13组最终40k、36k及32个续训依赖的阶段final。所有评估与趋势数据保留。相比原104份/55.25GiB方案，因源码依赖而保留更多，未扩大删除范围。

[完成回执](../../metadata/cleanup/20261102_repository_cleanup/README.md) · [实际逐文件清单](../../metadata/cleanup/20261102_repository_cleanup/checkpoint_retirement_plan.json)

<details>
<summary>原候选方案（历史讨论）</summary>

# 分步训练检查点保留方案（待选择，尚未删除）

这是释放D盘空间的单独方案，不包含在已执行的PPT/重复文件清理中。所有候选均是内容不同的恢复状态，不称为重复副本。

建议只对已核对的13条QMIX完成训练链，保留每组40k最终模型和36k恢复点，退役更早检查点。原始训练JSONL、各阶段评估、曲线CSV、配置、源码和审计均保留。

当前可审阅部分：**104个候选文件，59,321,995,220字节（55.25GiB）**。每组两个保留文件已重新计算SHA并与保存的PASS验收中的模型哈希匹配。没有加载模型或运行评估。

| 完成训练链 | 候选数 | 候选GiB | 保留 |
|---|---:|---:|---|
| `logs/ablations/d_responsibility/seed42/d-responsibility-off` | 8 | 4.28 | 最终40k＋36k |
| `logs/ablations/d_route_encoder_lr/seed42` | 8 | 4.28 | 最终40k＋36k |
| `logs/ablations/d_route_event/seed42/d-event-off` | 8 | 4.28 | 最终40k＋36k |
| `logs/ablations/d_route_event/seed42/shared-event-off` | 8 | 4.23 | 最终40k＋36k |
| `logs/ablations/d_tx_pair/seed42/d-tx-pair-off` | 8 | 4.27 | 最终40k＋36k |
| `logs/ablations/shared_responsibility/seed42/shared-responsibility-off` | 8 | 4.23 | 最终40k＋36k |
| `logs/ablations/shared_uniform_credit/seed42/shared-uniform-credit` | 8 | 4.22 | 最终40k＋36k |
| `logs/credit_evidence/20261031/responsibility/seed43` | 8 | 4.22 | 最终40k＋36k |
| `logs/credit_evidence/20261031/uniform/seed43` | 8 | 4.22 | 最终40k＋36k |
| `logs/credit_evidence/20261031_off43/off/seed43` | 8 | 4.22 | 最终40k＋36k |
| `logs/strong_baselines/development/c_feature_credit_qmix/seed42` | 8 | 4.27 | 最终40k＋36k |
| `logs/strong_baselines/development/c_feature_credit_qmix/seed43` | 8 | 4.27 | 最终40k＋36k |
| `logs/strong_baselines/development/c_feature_credit_qmix/seed44` | 8 | 4.26 | 最终40k＋36k |

删除后的限制：无法从被退役的4k—32k等早期点续训，也不能重新加载这些模型评估新场景；历史验收中的这些路径将成为退役来源。已有各阶段结果仍能重绘、复算，最终模型及36k保留点不受该方案删除。不能声称完整中间恢复链仍可用。

C三seed与Shared42的4条链暂不纳入本次可执行候选：它们的保存验收使用不同哈希字段/分散记录，本次尚未把两个保留模型都匹配到所选PASS回执格式，宁可继续保留。取消的C-Shared、工程夹具、固定回放、历史源版本也不在本清单。

[逐文件候选、保留模型SHA及对应验收](../../metadata/cleanup/20261102_repository_cleanup/checkpoint_retention_proposal.json)

此前要求避免影响项目完整性；本方案会主动缩减历史恢复能力，因此须明确选择是否接受这种保留范围。本次未执行候选删除。

</details>
