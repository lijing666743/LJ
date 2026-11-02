# 实验总入口

当前已完成全部已授权训练；没有正在运行的训练或小时通知。最新科学判断看[全部消融比较](../results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)，待选择的下一阶段看[实验安排](../planning/20261102_NEXT_EXPERIMENTS_PLAN.md)。本页按研究问题找文件，原始运行路径保持不变。

| 想找什么 | 入口 |
|---|---|
| 共享/双路径、学习率、事件Q、TX、责任监督等全部消融 | [消融实验目录](ablations.md) |
| 最新两训练seed、ON/OFF/均分三组 | [责任信用证据](credit_evidence.md) |
| C/D三seed与固定策略 | [方法和强基线](baselines.md) |
| 取消实验、历史结果、冻结推理及梯度诊断 | [历史与诊断](history_and_diagnostics.md) |
| 原始数据/模型/CSV/图分别在哪 | [文件查找规则](storage.md) |

最终比较使用固定40k检查点，605任务的旧开发评估与2373任务的新20场景验证分开阅读。工程短步不是正式成绩；保留文件不等于实验成功或贡献成立。

参考老师仓库[P3轻量入口](https://github.com/didgmd/SUTResearchHub/tree/main/U20_LiJiaNi/P3)的“当前状态—下一步—程序—结果”导航方式，沿用本项目既定的`src/experiments/logs/dashboard_logs/plots/sections/metadata`分工。
