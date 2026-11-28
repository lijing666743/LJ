"""Render Shared ON44 training results from the accepted JSONL and CSV."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

from src.artifacts import atomic_write_bytes_group

ROOT = Path(__file__).resolve().parents[2]
NAME = "credit_evidence/20261104_shared_on44"
AUDIT = ROOT / "metadata/audits" / NAME
TABLES = ROOT / "dashboard_logs" / NAME / "report"
PLOTS = ROOT / "plots" / NAME / "report"
REPORT = ROOT / "sections/results/20261104_SHARED_ON44_TRAINING_RESULTS.md"
RECEIPT = AUDIT / "03_training_report_validation.json"
BLOCK = 8
TARGET = (40000, 80, 1249)
SEED = 44
COLORS = ("#0072B2", "#D55E00")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_bytes(content):
    return hashlib.sha256(content).hexdigest()


def hash_file(path):
    return hash_bytes(path.read_bytes())


def history_sha(rows):
    return hash_bytes(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def read_training_rows(raw_path, csv_path, aggregate_path, receipt, run_id):
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    aggregate = read_json(aggregate_path)
    if (len(rows) != TARGET[1] or len(csv_rows) != len(rows) or aggregate["episodes"] != rows
            or history_sha(rows) != receipt["episode_history_sha256"]
            or (aggregate["environment_steps"], len(aggregate["episodes"]),
                aggregate["optimizer_updates"]) != TARGET):
        raise ValueError("Training history is incomplete or differs from the acceptance receipt")
    expected_seed = receipt["seed"]
    previous_updates = 0
    for epoch, (row, saved_csv) in enumerate(zip(rows, csv_rows, strict=True), 1):
        if saved_csv != {key: "" if value is None else str(value) for key, value in row.items()}:
            raise ValueError(f"JSONL/CSV mismatch at epoch {epoch}")
        if (row["run_id"], row["seed"], row["epoch"], row["episode"], row["environment_steps"]) != (
                run_id, expected_seed, epoch, epoch - 1, epoch * 500):
            raise ValueError(f"Run or step identity differs at epoch {epoch}")
        generated, completed = row["generated"], row["completed"]
        expected_rate = completed / generated if generated else 0
        new_updates = row["optimizer_updates"] - previous_updates
        if (type(generated) is not int or type(completed) is not int or not 0 <= completed <= generated
                or not math.isclose(row["completion_rate"], expected_rate, rel_tol=0., abs_tol=1e-12)
                or not math.isfinite(row["reward"]) or not math.isfinite(row["total_energy_j"])
                or row["total_energy_j"] < 0 or new_updates < 0
                or (row["loss"] is None if new_updates else row["loss"] is not None)
                or (row["loss"] is not None and not math.isfinite(row["loss"]))):
            raise ValueError(f"Invalid recorded metric at epoch {epoch}")
        previous_updates = row["optimizer_updates"]
    if previous_updates != TARGET[2]:
        raise ValueError("Final update clock differs")
    return rows


def detailed_rows(rows):
    detail = []
    previous_updates = 0
    for row in rows:
        done, generated = row["completed"], row["generated"]
        detail.append({**row,
            "episode_optimizer_updates": row["optimizer_updates"] - previous_updates,
            "episode_completion_pct": 100 * done / generated if generated else None,
            "episode_active_energy_per_completion_j": row["total_energy_j"] / done if done else None,
        })
        previous_updates = row["optimizer_updates"]
    return detail


def summarize(rows):
    generated = sum(row["generated"] for row in rows)
    done = sum(row["completed"] for row in rows)
    energy = math.fsum(row["total_energy_j"] for row in rows)
    updates = sum(row["episode_optimizer_updates"] for row in rows)
    loss = math.fsum(row["loss"] * row["episode_optimizer_updates"] for row in rows if row["loss"] is not None)
    return {
        "first_episode": rows[0]["epoch"], "last_episode": rows[-1]["epoch"],
        "step_end": rows[-1]["environment_steps"], "episode_count": len(rows),
        "completed": done, "generated": generated,
        "completion_pct": 100 * done / generated if generated else None,
        "active_energy_j": energy, "active_energy_per_completion_j": energy / done if done else None,
        "reward_mean_per_episode": math.fsum(row["reward"] for row in rows) / len(rows),
        "optimizer_updates": updates, "loss_mean_per_update": loss / updates if updates else None,
        "epsilon_last": rows[-1]["epsilon"], "shadow_steps_cumulative": rows[-1]["shadow_steps"],
        "paired_labels_cumulative": rows[-1]["paired_labels"],
    }


def make_figures(detail, windows, seed=SEED):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "shared-on44-training", "font.size": 11})
    steps = [row["environment_steps"] / 1000 for row in detail]
    endpoints = [row["step_end"] / 1000 for row in windows]
    designs = {
        "01_training_performance": (
            ("episode_completion_pct", "completion_pct", "Task completion (%)"),
            ("episode_active_energy_per_completion_j", "active_energy_per_completion_j", "Active energy (J/completion)"),
        ),
        "02_training_reward_loss": (
            ("reward", "reward_mean_per_episode", "Return per episode"),
            ("loss", "loss_mean_per_update", "Training loss per update"),
        ),
    }
    figures = {}
    for name, panels in designs.items():
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
        figure.suptitle(f"Shared responsibility TD ON | seed {seed} | training diagnostics", weight="bold")
        for axis, (raw_key, block_key, ylabel), color in zip(axes, panels, COLORS, strict=True):
            axis.plot(steps, [row[raw_key] for row in detail], color=color, alpha=.32, linewidth=1, label="Per episode")
            axis.plot(endpoints, [row[block_key] for row in windows], color=color, linewidth=2,
                      marker="o", markersize=4, label="Non-overlapping 4k-step blocks")
            axis.set(xlabel="Real training steps (thousands)", ylabel=ylabel, xticks=(4, 8, 16, 24, 32, 40))
            axis.grid(axis="y", color="#dce3e8", linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.legend(frameon=False)
        figures[name] = figure
    return figures


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def link(path, label):
    relative = Path(os.path.relpath(path, REPORT.parent)).as_posix()
    return f"[{label}]({relative})"


def format_value(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def report_text(windows, total, receipt, sources):
    table = [
        "| 真实步终点 | 回合 | 完成/生成 | 完成率 | 能耗（J） | J/完成 | 平均回报 | 平均损失 | 优化更新 | ε 期末值 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in (*windows, total):
        overall = row is total
        endpoint = "全程" if overall else f"{row['step_end'] // 1000}k"
        table.append(f"| {endpoint} | {row['first_episode']}–{row['last_episode']} | {row['completed']}/{row['generated']} | "
                     f"{format_value(row['completion_pct'], 2)}% | {format_value(row['active_energy_j'], 2)} | "
                     f"{format_value(row['active_energy_per_completion_j'])} | {format_value(row['reward_mean_per_episode'], 2)} | "
                     f"{format_value(row['loss_mean_per_update'])} | {row['optimizer_updates']} | {format_value(row['epsilon_last'])} |")
    return "\n".join([
        "# Shared ON44 训练明细与性能曲线", "",
        f"固定 seed44，CUDA 从零训练 40,000 个真实步、80 回合和 {receipt['optimizer_updates']:,} 次优化更新。"
        f"每回合 500 步。最终累计 shadow 步为 {total['shadow_steps_cumulative']:,}，配对标签为 {total['paired_labels_cumulative']:,}。", "",
        link(TABLES / "training_episodes.csv", "80 回合详细 CSV") + " · "
        + link(TABLES / "training_windows_4k.csv", "10 个分段及全程 CSV") + " · "
        + link(sources["raw_metrics"], "原始 JSONL") + " · " + link(sources["dashboard_csv"], "原始训练 CSV"), "",
        "## 每 4k 真实步汇总", "", *table, "",
        "完成率用分段总完成数除以总生成数。单位完成能耗用分段总活动能耗除以完成数。"
        "回报按回合平均，损失按实际更新数加权。零完成时单位能耗留空，零更新时损失留空。", "",
        "## 图 1 训练回合性能", "",
        link(PLOTS / "01_training_performance.png", "PNG") + " · " + link(PLOTS / "01_training_performance.svg", "SVG"), "",
        "两面板分别显示任务完成率和单位完成任务活动能耗。浅线为原始逐回合值，带点实线为每 4k 步的分段统计。"
        "横轴使用真实训练步，数据来自训练时带探索的策略。", "",
        "## 图 2 训练信号", "",
        link(PLOTS / "02_training_reward_loss.png", "PNG") + " · " + link(PLOTS / "02_training_reward_loss.svg", "SVG"), "",
        "两面板分别显示每回合回报和平均优化损失。损失缺值保留空白。原始训练记录的指标覆盖完成、能耗、回报与损失，"
        "20 场景冻结表现及端到端时延留待独立评估。", "",
        "## 来源核验", "",
        f"训练配置哈希 `{receipt['config_hash']}`。最终模型 SHA256 `{receipt['source_checkpoint_sha256']}`。"
        "逐回合数据与训练验收记录、原始 JSONL、原始 CSV 和汇总逐项相符。", "",
        link(AUDIT / "02_training_validation.json", "训练验收") + " · " + link(RECEIPT, "表图核验") + " · "
        + link(Path(__file__), "复现脚本"), "",
    ])


def main():
    state = read_json(AUDIT / "run_state.json")
    if state["status"] != "completed":
        raise RuntimeError("Reports require completed and accepted training")
    preflight, validation_path = read_json(AUDIT / "01_preflight.json"), AUDIT / "02_training_validation.json"
    receipt = read_json(validation_path)
    if (preflight["status"] != "PASS" or receipt["status"] != "PASS" or receipt["seed"] != SEED
            or receipt["initialization"] != "from_zero" or not receipt["json_csv_checkpoint_history_match"]
            or (receipt["factual_steps"], receipt["episodes"], receipt["optimizer_updates"]) != TARGET
            or (state["factual_steps_total"], state["known_completed_epochs"], state["optimizer_updates"]) != TARGET
            or state["config_hash"] != preflight["config_hash"] or state["config_hash"] != receipt["config_hash"]
            or state["run_id"] != preflight["run_id"] or state["active_child_pid"] is not None):
        raise ValueError("Training status and final acceptance identity differ")
    paths = {key: (ROOT / preflight["artifacts"][key]).resolve()
             for key in ("raw_metrics", "dashboard_csv", "aggregate_metrics", "final_checkpoint")}
    if (any(not path.is_relative_to(ROOT) or not path.is_file() for path in paths.values())
            or Path(receipt["source_checkpoint"]).resolve() != paths["final_checkpoint"]):
        raise ValueError("Accepted training artifact path differs")
    rows = read_training_rows(paths["raw_metrics"], paths["dashboard_csv"], paths["aggregate_metrics"], receipt,
                              state["run_id"])
    source_hashes = {str(path.relative_to(ROOT)): hash_file(path)
                     for key, path in paths.items() if key != "final_checkpoint"}
    source_hashes[str(validation_path.relative_to(ROOT))] = hash_file(validation_path)
    if RECEIPT.exists():
        saved = read_json(RECEIPT)
        if (saved["status"] != "PASS" or saved["sources_sha256"] != source_hashes
                or any(hash_file(ROOT / path) != sha for path, sha in saved["outputs_sha256"].items())):
            raise ValueError("Existing report evidence differs")
        print(json.dumps(saved, ensure_ascii=False, indent=2))
        return
    detail = detailed_rows(rows)
    windows = [summarize(detail[start:start + BLOCK]) for start in range(0, len(detail), BLOCK)]
    total = summarize(detail)
    artifacts = [(TABLES / "training_episodes.csv", csv_bytes(detail)),
                 (TABLES / "training_windows_4k.csv", csv_bytes(
                     [{"scope": "4k_window", **row} for row in windows] + [{"scope": "full_run", **total}])),
                 (REPORT, report_text(windows, total, receipt, paths).encode("utf-8"))]
    figures = make_figures(detail, windows)
    from matplotlib import pyplot as plt
    from PIL import Image
    for name, figure in figures.items():
        for extension in ("png", "svg"):
            with io.BytesIO() as stream:
                figure.savefig(stream, format=extension, dpi=240, metadata={"Date": None} if extension == "svg" else None)
                content = stream.getvalue()
                if extension == "png":
                    with Image.open(io.BytesIO(content)) as image:
                        image.verify()
                artifacts.append((PLOTS / f"{name}.{extension}", content))
        plt.close(figure)
    proof = {
        "status": "PASS", "scope": "single-seed training diagnostics", "seed": SEED, "run_id": state["run_id"],
        "recorded_episodes": len(detail), "non_overlapping_4k_windows": len(windows), "summary": total,
        "final_checkpoint_sha256_from_training_acceptance": receipt["source_checkpoint_sha256"],
        "sources_sha256": source_hashes,
        "outputs_sha256": {str(path.relative_to(ROOT)): hash_bytes(content) for path, content in artifacts},
    }
    artifacts.append((RECEIPT, (json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()))
    atomic_write_bytes_group(artifacts, group_name="Shared ON44 verified training report")
    print(json.dumps(proof, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
