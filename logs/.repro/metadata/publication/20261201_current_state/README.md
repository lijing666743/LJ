# 2026-12-01 项目快照

本版记录多 UAV 协同卸载项目在完成实验档案清理后的状态。采用 11 月 28 日快照的发布形式，保留当前源码、测试、论文章节、配置、既有图表、必要的冻结源码及精选实验凭证。源码、配置和科研数据按原字节归档，面向发布的说明调整了本地档案链接。

项目处于结果分析与论文整理阶段。现行主验证是 4 UAV 的三训练 seed 独立冻结复核。6 UAV B 和 LW 均已完成各自的 seed42 匹配训练与四组冻结评估。历史累计 28 次 40k 正式训练，当前本地存留 23 次正式训练档案。[项目进度](../../../../../README.md) · [存留数据](../../../../../sections/5_results_template.md#retained-data-index) · [实验批次](../../../../experiment_batches.json)

| 发布身份 | 内容 |
| --- | --- |
| 发布分支 | `codex/project-state-20261201` |
| GitHub 基线 | `aae8b7ac16a4786d962ebb9e446241ee8f4fa5a6` |
| 前一版快照 | [2026-11-28](https://github.com/lijing666743/LJ/tree/codex/project-state-20261128) |
| 实验工作区源码身份 | `eb1140cefc4a0ff79b8bd0c05e73c7a23528d7ba` |
| 逐文件校验 | [文件清单](publication_manifest.tsv) · [发布范围和检查](publication_summary.json) |

文件清单列出相对路径、原始字节数、SHA-256、Git blob 和纳入依据。发布清单与其摘要在清单自身的校验范围之外。

<a id="local-only"></a>

## 本地实验档案

模型检查点、完整训练流和大型遥测留在本地。以下路径供从原实验工作区核对。本快照可用于检查实现和已保存结果。完整续训和新模型评估需要本地检查点及其相应运行环境。

| 内容 | 本地项目相对路径 |
| --- | --- |
| 正式模型权重 | `logs/b_shared_edf_seed42_40k_20261127_final.pt` |
| 完整原始冻结轨迹 | `logs/b_shared_six_uav_b_seed42_40k_20261129_evaluation_part_01.jsonl` |
| 完整原始冻结轨迹 | `logs/b_shared_six_uav_b_seed42_40k_20261130_llf_part_01.jsonl` |
| 完整原始冻结轨迹 | `logs/lw_shared_six_uav_seed42_40k_20261130_evaluation_part_01.jsonl` |

[12 月 1 日清理回执](../../cleanup/20261201_residual_and_ungated_dual_gru_retirement.json)
