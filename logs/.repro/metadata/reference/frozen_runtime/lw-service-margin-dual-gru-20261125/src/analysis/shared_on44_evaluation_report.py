"""Compare three fixed-40k D/Shared pairs using accepted frozen scene records."""
from __future__ import annotations

import io
import json
from pathlib import Path

from src.analysis.shared_on44_report import csv_bytes, hash_bytes
from src.artifacts import atomic_write_bytes_group
from src.evaluation import development_bridge as bridge
from src.evaluation import shared_on44_development as evaluation
from src.training.credit_evidence_protocol import summarize
from src.training.d_lr_campaign import digest, read_json

ROOT, NAME, AUDIT = evaluation.ROOT, evaluation.NAME, evaluation.AUDIT
TABLES = ROOT / "dashboard_logs" / NAME / "frozen_comparison"
PLOTS = ROOT / "plots" / NAME / "frozen_comparison"
REPORT = ROOT / "sections/results/20261104_SHARED_ON44_FROZEN_COMPARISON.md"
PROOF = AUDIT / "04_frozen_comparison_validation.json"
SEEDS = (42, 43, 44)
METRICS = (
    ("completion_pp", "Completion rate difference (pp)", "Higher favors Shared"),
    ("energy_per_completion_j", "Energy difference (J/completion)", "Lower favors Shared"),
    ("completed_delay_ms", "Completion-weighted delay difference (ms)", "Lower favors Shared"),
)


def metric_values(metrics, *, pooled=False):
    done, generated, energy = metrics["completed"], metrics["generated"], metrics["total_energy_j"]
    delay_field = "completed_task_weighted_e2e_delay_s" if pooled else "completed_task_e2e_delay_s"
    delay = metrics[delay_field]
    return {
        "completion_pp": 100 * done / generated if generated else None,
        "energy_per_completion_j": energy / done if done else None,
        "completed_delay_ms": 1000 * delay if delay is not None and done else None,
    }


def differences(dual, shared):
    return {f"delta_{key}": shared[key] - dual[key] if shared[key] is not None and dual[key] is not None else None
            for key, _, _ in METRICS}


def build_tables(groups, seeds=SEEDS):
    summaries, paired, scene_rows = [], [], []
    for seed in seeds:
        dual, shared = groups[f"D{seed}"], groups[f"Shared{seed}"]
        bridge.validate_pair(shared, dual)
        dual_summary, shared_summary = summarize(dual), summarize(shared)
        for label, summary in ((f"D{seed}", dual_summary), (f"Shared{seed}", shared_summary)):
            summaries.append({"training_seed": seed, "policy": label, "scenes": len(dual),
                              "record_origin": "new" if label == "Shared44" else "reused", **summary,
                              **metric_values(summary, pooled=True)})
        paired.append({
            "training_seed": seed, "scenes": len(dual), "generated_each": dual_summary["generated"],
            "delta_completed": shared_summary["completed"] - dual_summary["completed"],
            **differences(metric_values(dual_summary, pooled=True), metric_values(shared_summary, pooled=True)),
            "shared_wins_completion": sum(s["metrics"]["completed"] > d["metrics"]["completed"] for d, s in zip(dual, shared)),
            "completion_ties": sum(s["metrics"]["completed"] == d["metrics"]["completed"] for d, s in zip(dual, shared)),
            "shared_losses_completion": sum(s["metrics"]["completed"] < d["metrics"]["completed"] for d, s in zip(dual, shared)),
        })
        for d, s in zip(dual, shared, strict=True):
            d_metrics, s_metrics = d["metrics"], s["metrics"]
            d_values, s_values = metric_values(d_metrics), metric_values(s_metrics)
            scene_rows.append({
                "training_seed": seed, "scene_seed": d["evaluation_seed"],
                "external_trace_sha256": d["external_trace_sha256"], "generated_each": d_metrics["generated"],
                "dual_completed": d_metrics["completed"], "shared_completed": s_metrics["completed"],
                "dual_expired": d_metrics["expired"], "shared_expired": s_metrics["expired"],
                "dual_truncated": d_metrics["truncated"], "shared_truncated": s_metrics["truncated"],
                "dual_energy_j": d_metrics["total_energy_j"], "shared_energy_j": s_metrics["total_energy_j"],
                **{f"dual_{key}": value for key, value in d_values.items()},
                **{f"shared_{key}": value for key, value in s_values.items()},
                **differences(d_values, s_values),
            })
    return summaries, paired, scene_rows


def draw_figure(rows, seeds=SEEDS):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "shared44-frozen", "font.size": 10})
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    figure.suptitle("Shared minus Dual-path | Fixed 40k models on common development scenes", weight="bold")
    for axis, (key, xlabel, note) in zip(axes, METRICS, strict=True):
        axis.axvline(0, color="#626870", linewidth=1, linestyle=":", zorder=1)
        for seed, color, line in zip(seeds, ("#0072B2", "#D55E00", "#009E73"), ("-", "--", "-.")):
            values = sorted(row[f"delta_{key}"] for row in rows
                            if row["training_seed"] == seed and row[f"delta_{key}"] is not None)
            if values:
                n = len(values)
                axis.step([values[0], *values], [0, *(100 * i / n for i in range(1, n + 1))],
                          where="post", color=color, linestyle=line, linewidth=1.8,
                          label=f"Training seed {seed} (n={n})")
        axis.set(xlabel=xlabel, title=note, ylim=(0, 102))
        axis.grid(axis="y", color="#dce3e8", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="lower right", fontsize=8)
    axes[0].set_ylabel("Cumulative share of paired scenes (%)")
    return figure


def report_text(summary, paired):
    def number(value, decimals, *, signed=False):
        return "—" if value is None else format(value, f"{'+' if signed else ''}.{decimals}f")

    lines = [
        "# Shared 与双路径 D 的三训练 seed 冻结性能对照", "",
        "六个固定 40k 模型在同样的 20 个开发场景 2026103100–2026103119 上配对，每场景 500 时隙。"
        "Shared44 新增 20 回合，其余 100 条逐场景记录来自已验收的原评估。"
        "每个场景逐条核对外生轨迹哈希和任务生成数，新增评估的网络更新和训练调用均为 0。", "",
        "| 训练 seed | 模型 | 完成/生成 | 完成率（%） | 执行能耗（J） | 单位完成能耗（J/完成） | 完成加权时延（ms） |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {row['training_seed']} | {row['policy']} | {row['completed']}/{row['generated']} | "
                     f"{number(row['completion_pp'], 2)} | {number(row['total_energy_j'], 2)} | "
                     f"{number(row['energy_per_completion_j'], 4)} | {number(row['completed_delay_ms'], 2)} |")
    lines.extend([
        "", "## 配对差值（Shared − D）", "",
        "| 训练 seed | 完成数差 | 完成率差（百分点） | 单位完成能耗差（J/完成） | 完成加权时延差（ms） | 场景完成数胜/平/负 |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in paired:
        lines.append(f"| {row['training_seed']} | {row['delta_completed']:+d} | "
                     f"{number(row['delta_completion_pp'], 2, signed=True)} | "
                     f"{number(row['delta_energy_per_completion_j'], 4, signed=True)} | "
                     f"{number(row['delta_completed_delay_ms'], 2, signed=True)} | "
                     f"{row['shared_wins_completion']}/{row['completion_ties']}/{row['shared_losses_completion']} |")
    lines.extend([
        "", "完成率用所有场景总完成数除以总生成数，单位完成能耗用总 CPU＋传输执行能耗除以总完成数，"
        "时延按场景完成数加权。策略改变完成任务集合时，能耗与时延需和完成数一起解读。", "",
        "## 性能图", "",
        "[PNG](../../plots/credit_evidence/20261104_shared_on44/frozen_comparison/frozen_paired_performance.png) · "
        "[SVG](../../plots/credit_evidence/20261104_shared_on44/frozen_comparison/frozen_paired_performance.svg)", "",
        "三幅面板分别绘制逐场景完成率、单位完成能耗、完成任务平均时延的配对差值。横轴为 Shared 减 D，"
        "纵轴为差值不超过横轴值的场景比例。阶梯点来自实际场景。能耗和时延在配对任一组零完成时留空，"
        "该面板图例列出参与统计的场景数。每条线对应一个独立训练 seed 的描述性分布。", "",
        "这些场景已用于方法选择。D43/44 的分段预算与 Shared43/44 的一次性预算随既有配置变化。"
        "图表用于比较现有配置在共同开发场景的表现，结构收益与部署成本另列。", "",
        "[六模型汇总 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/model_summary.csv) · "
        "[三训练 seed 差值 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/paired_summary.csv) · "
        "[60 个配对场景 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/paired_scenes.csv) · "
        "[表图验收](../../metadata/audits/credit_evidence/20261104_shared_on44/04_frozen_comparison_validation.json) · "
        "[复现脚本](../../src/analysis/shared_on44_evaluation_report.py)", "",
    ])
    return "\n".join(lines)


def main():
    state = read_json(evaluation.STATE)
    if (state["status"], state["new_frozen_episodes"], state["network_updates"], state["training_calls"]) != (
            "completed", 20, 0, 0):
        raise ValueError("Frozen evaluation must pass before generating its comparison")
    _, training, _ = evaluation.accepted_training()
    groups = evaluation.historical_records()
    receipt_path = evaluation.OUTPUT / "validation.json"
    if state["receipt_sha256"] != digest(receipt_path):
        raise ValueError("Shared44 evaluation receipt changed")
    groups["Shared44"], _ = evaluation.read_new_result(read_json(evaluation.JOB), training, groups["D44"])
    summary, paired, scenes = build_tables(groups)
    source_paths = (receipt_path, evaluation.OUTPUT / "episodes.jsonl", bridge.AUDIT / "evaluation_crosscheck.json")
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    if PROOF.exists():
        saved = read_json(PROOF)
        if (saved["status"] != "PASS" or saved["sources_sha256"] != hashes
                or any(digest(ROOT / path) != sha for path, sha in saved["outputs_sha256"].items())):
            raise ValueError("Existing frozen report proof changed")
        print(json.dumps(saved, ensure_ascii=False, indent=2))
        return
    artifacts = [(TABLES / "model_summary.csv", csv_bytes(summary)),
                 (TABLES / "paired_summary.csv", csv_bytes(paired)),
                 (TABLES / "paired_scenes.csv", csv_bytes(scenes)),
                 (REPORT, report_text(summary, paired).encode("utf-8"))]
    figure = draw_figure(scenes)
    from matplotlib import pyplot as plt
    from PIL import Image
    for extension in ("png", "svg"):
        with io.BytesIO() as stream:
            figure.savefig(stream, format=extension, dpi=240, metadata={"Date": None} if extension == "svg" else None)
            content = stream.getvalue()
            if extension == "png":
                with Image.open(io.BytesIO(content)) as image:
                    image.verify()
            artifacts.append((PLOTS / f"frozen_paired_performance.{extension}", content))
    plt.close(figure)
    proof = {"status": "PASS", "new_frozen_episodes": 20, "reused_frozen_episodes": 100,
             "training_seeds": list(SEEDS), "paired_scene_rows": len(scenes), "network_updates": 0,
             "training_calls": 0, "final_checkpoint_sha256": training["source_checkpoint_sha256"],
             "model_summary": summary, "paired_summary": paired, "sources_sha256": hashes,
             "outputs_sha256": {str(path.relative_to(ROOT)): hash_bytes(content) for path, content in artifacts}}
    artifacts.append((PROOF, (json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()))
    atomic_write_bytes_group(artifacts, group_name="Shared ON44 frozen comparison")
    print(json.dumps(proof, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
