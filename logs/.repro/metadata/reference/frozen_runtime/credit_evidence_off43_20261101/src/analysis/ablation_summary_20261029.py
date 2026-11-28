"""Reconcile saved ablations and plot frozen checkpoints; never run models."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "plots/ablations/all_20261029"
TABLES = ROOT / "dashboard_logs/ablations/all_20261029"
AUDIT = ROOT / "logs/analysis/ablation_summary_20261029"
STEPS = tuple(range(4000, 40001, 4000))
METHOD = "c_feature_credit_qmix"
SEEDS = tuple(range(1042, 1047))
FIELDS = ("generated", "completed", "expired", "truncated", "completion_ratio", "total_energy_j",
          "cpu_energy_j", "tx_energy_j", "energy_per_completed_task_j",
          "completed_task_weighted_e2e_delay_s", "total_reward")
COLORS = {"D": "#D55E00", "D-Shared": "#0072B2", "D-LR": "#009E73",
          "D−Event": "#AA4499", "Shared−Event": "#56B4E9",
          "D−TX-Pair": "#6655AA", "D−Responsibility": "#448833",
          "C": "#67747E", "C-Shared": "#0072B2"}
MARKERS = {"D": "o", "D-Shared": "s", "D-LR": "^", "D−Event": "D", "Shared−Event": "v",
           "D−TX-Pair": "s", "D−Responsibility": "^", "C": "o", "C-Shared": "s"}
COMPARISONS = [
    "metadata/audits/ablations/20261024_d_route_encoder_lr/stage_040000/04_comparison.json",
    "metadata/audits/ablations/20261025_d_route_event/shared-event-off/stage_040000/04_comparison.json",
    "metadata/audits/ablations/20261026_d_tx_pair/d-tx-pair-off/stage_040000/04_comparison.json",
    "metadata/audits/ablations/20261027_d_responsibility/d-responsibility-off/stage_040000/04_comparison.json",
    "metadata/audits/ablations/20261024_c_shared_backbone/stage_008000/comparison.json",
]


def filesystem_path(path):
    path = Path(path).resolve()
    return Path("\\\\?\\" + str(path)) if os.name == "nt" and not str(path).startswith("\\\\?\\") else path


def close(actual, expected):
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10)


def pooled_metrics(records, method=METHOD):
    rows = [item["metrics"] for item in records if item["method_id"] == method]
    if len(rows) != 5:
        raise ValueError("five saved learned-policy scenes are required")
    values = {key: sum(row[key] for row in rows) for key in ("generated", "completed", "expired", "truncated")}
    for row in rows:
        if row["generated"] != row["completed"] + row["expired"] + row["truncated"]:
            raise ValueError("task conservation failed")
        if not close(row["total_energy_j"], row["cpu_energy_j"] + row["tx_energy_j"]):
            raise ValueError("task execution energy conservation failed")
    values.update({key: math.fsum(row[key] for row in rows)
                   for key in ("total_energy_j", "cpu_energy_j", "tx_energy_j", "total_reward")})
    completed = values["completed"]
    values["completion_ratio"] = completed / values["generated"]
    values["energy_per_completed_task_j"] = values["total_energy_j"] / completed if completed else None
    values["completed_task_weighted_e2e_delay_s"] = (math.fsum(
        row["completed"] * row["completed_task_e2e_delay_s"] for row in rows if row["completed"])
        / completed if completed else None)
    return values


def check_values(actual, expected, context):
    for key in FIELDS:
        if not close(actual[key], expected[key]):
            raise ValueError(f"{context}: {key}: {actual[key]} != {expected[key]}")


class SavedEvidence:
    def __init__(self):
        self.hashes = {}
        self.records = {}

    def read_text(self, path):
        path = Path(path)
        raw = filesystem_path(path).read_bytes()
        self.hashes[path.resolve().relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def read_json(self, path):
        return json.loads(self.read_text(path))

    def point(self, variant, step, item, *, receipt_path=None):
        if receipt_path is not None:
            if item["status"] != "PASS" or item["network_updates"] != 0 or item["training_calls"] != 0:
                raise ValueError("point is not an accepted frozen evaluation")
        raw_path = ROOT / item["records_path"]
        records = [json.loads(line) for line in self.read_text(raw_path).splitlines() if line.strip()]
        method = "ca_gat_mappo" if variant.startswith("C") else METHOD
        expected = {(policy, seed) for seed in SEEDS for policy in (method, "local_only", "heuristic", "random")}
        if len(records) != 20 or {(v["method_id"], v["evaluation_seed"]) for v in records} != expected:
            raise ValueError("saved method/scene coverage differs")
        if any(v["episode_horizon"] != 500 for v in records):
            raise ValueError("engineering horizon must never enter production figures")
        manifest = self.read_json(ROOT / item.get("manifest_path", str(raw_path.parent / "evaluation_manifest.json")))
        if method == METHOD and (manifest["training_seed"] != 42 or manifest["training_steps"] != step
                                or manifest["network_updates"] != 0 or manifest["device"] != "cpu"):
            raise ValueError("QMIX frozen manifest budget/seed/device differs")
        if method != METHOD and manifest.get("evaluation_device") != "cpu":
            raise ValueError("C evaluation must be the saved CPU development evaluation")
        actual = pooled_metrics(records, method)
        if actual["generated"] != 605:
            raise ValueError("production task denominator differs from605")
        check_values(actual, item["summary"], f"receipt {variant}/{step}")
        aggregate = self.read_json(raw_path.parent / "aggregate_metrics.json")["methods"][method]
        pooled = aggregate["pooled"]
        if any(not close(actual[k], pooled[k]) for k in ("generated", "completed", "expired", "truncated", "completion_ratio")):
            raise ValueError("saved aggregate and actual JSONL differ")
        for field in ("total_energy_j", "cpu_energy_j", "tx_energy_j", "total_reward"):
            saved = aggregate["metrics"][field]
            if saved["valid_sample_count"] != 5 or not close(actual[field], saved["mean"] * 5):
                raise ValueError("saved aggregate energy/reward and actual JSONL differ")
        saved_delay = aggregate["metrics"]["completed_task_e2e_delay_s"]
        if (saved_delay["valid_sample_count"] != actual["completed"]
                or not close(actual["completed_task_weighted_e2e_delay_s"], saved_delay["mean"])):
            raise ValueError("saved task-weighted aggregate delay and actual JSONL differ")
        for path, digest in item.get("artifact_sha256", {}).items():
            if path in self.hashes and self.hashes[path] != digest:
                raise ValueError("saved point artifact identity changed")
        self.records[(variant, step)] = records
        return {"variant": variant, "training_seed": 42, "training_steps": step,
                "scope": ("partial_comparison_reference" if variant == "C" else
                          "partial_cancelled" if variant == "C-Shared" else "completed40k"),
                **actual, "source_records": item["records_path"]}


def collect_saved_evidence():
    evidence = SavedEvidence()
    base = ROOT / "metadata/audits/ablations"
    reference = evidence.read_json(base / "20261024_d_route_encoder_lr/original_D_DShared_reference.json")
    rows = []
    for variant in ("D", "D-Shared"):
        for step in STEPS:
            rows.append(evidence.point(variant, step, reference["points"][str(step)][variant]))
    arms = {
        "D-LR": "20261024_d_route_encoder_lr",
        "D−Event": "20261025_d_route_event/d-event-off",
        "Shared−Event": "20261025_d_route_event/shared-event-off",
        "D−TX-Pair": "20261026_d_tx_pair/d-tx-pair-off",
        "D−Responsibility": "20261027_d_responsibility/d-responsibility-off",
    }
    for variant, directory in arms.items():
        for step in STEPS:
            receipt_path = base / directory / f"points/step_{step:06d}.json"
            item = evidence.read_json(receipt_path)
            rows.append(evidence.point(variant, step, item, receipt_path=receipt_path))
    cref = evidence.read_json(base / "20261024_c_shared_backbone/original_C_reference.json")
    for step in (4000, 8000):
        rows.append(evidence.point("C", step, cref["points"][str(step)]))
        receipt_path = base / f"20261024_c_shared_backbone/points/step_{step:06d}.json"
        rows.append(evidence.point("C-Shared", step, evidence.read_json(receipt_path), receipt_path=receipt_path))
    indexed = {(row["variant"], row["training_steps"]): row for row in rows}
    if len(indexed) != 74:
        raise ValueError("duplicate or missing ablation/checkpoint cells")
    comparisons = []
    for relative in COMPARISONS:
        report = evidence.read_json(ROOT / relative)
        if report["status"] != "PASS":
            raise ValueError("comparison is not accepted")
        for row in report["rows"]:
            check_values(indexed[(row["variant"], row["training_steps"])], row, relative)
        if "comparison_csv" in report:
            saved = list(csv.DictReader(io.StringIO(evidence.read_text(Path(report["comparison_csv"])))))
            if len(saved) != len(report["rows"]):
                raise ValueError("comparison CSV row coverage differs")
            for row in saved:
                expected = {k: None if row[k] == "" else float(row[k]) for k in FIELDS}
                check_values(indexed[(row["variant"], int(row["training_steps"]))], expected, "CSV")
        comparisons.append(relative)
    for step in STEPS:
        original = {(v["method_id"], v["evaluation_seed"]): v for v in evidence.records[("D", step)]}
        for variant in list(arms) + ["D-Shared"]:
            for item in evidence.records[(variant, step)]:
                old = original[(item["method_id"], item["evaluation_seed"])]
                if old["external_trace_sha256"] != item["external_trace_sha256"]:
                    raise ValueError("matched environmental realizations differ")
                if item["method_id"] != METHOD and (item["metrics"] != old["metrics"]
                        or item["action_trace_sha256"] != old["action_trace_sha256"]):
                    raise ValueError("fixed baseline repeat differs")
    for relative in ("20261024_d_route_encoder_lr/run_state.json", "20261025_d_route_event/run_state.json",
                     "20261026_d_tx_pair/run_state.json", "20261027_d_responsibility/run_state.json",
                     "20261023_shared_backbone/seed42_40k/run_state.json"):
        if evidence.read_json(base / relative)["status"] != "completed":
            raise ValueError("completed campaign scope differs")
    cancelled = evidence.read_json(base / "20261024_c_shared_backbone/run_state.json")
    if cancelled["status"] != "cancelled_by_user" or cancelled["last_validated_evaluation_step"] != 8000:
        raise ValueError("C-Shared partial/cancelled boundary differs")
    return rows, evidence, comparisons


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_panel_set(rows, variants, title, filename, *, partial=False):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 12, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    metrics = [("completion_ratio", "任务完成率（%）", 100),
               ("energy_per_completed_task_j", "单位完成能耗（J/完成任务）", 1),
               ("total_energy_j", "总任务执行能耗（J，五场景合计）", 1),
               ("completed_task_weighted_e2e_delay_s", "完成数加权端到端时延（s）", 1)]
    for ax, (field, ylabel, scale) in zip(axes.flat, metrics):
        for variant in variants:
            group = sorted((row for row in rows if row["variant"] == variant), key=lambda row: row["training_steps"])
            x = [row["training_steps"] / 1000 for row in group]
            y = [float("nan") if row[field] is None else row[field] * scale for row in group]
            ax.plot(x, y, label=variant, color=COLORS[variant], marker=MARKERS[variant],
                    linewidth=2.1, markersize=5.8, linestyle="-" if variant in ("D", "C") else "--")
            if not partial and group[-1][field] is not None:
                ax.scatter(x[-1], y[-1], color=COLORS[variant], s=62, edgecolor="white", linewidth=.6, zorder=5)
        if not partial:
            ax.axvline(40, color="#777777", linewidth=.9, linestyle=":", alpha=.7)
        ax.set_xticks([4, 8] if partial else [step / 1000 for step in STEPS])
        ax.set_xlabel("累计真实训练步数（千步）")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#DDE3E8", linewidth=.7, alpha=.8)
        if field == "completion_ratio": ax.set_ylim(0, 100)
        if field == "total_energy_j": ax.set_ylim(bottom=0)
        if partial:
            ax.set_xlim(3.6, 8.4)
            if field in ("energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s"):
                ax.margins(y=.18)
            for line in ax.lines:
                for x, y in zip(line.get_xdata(), line.get_ydata()):
                    if math.isfinite(y):
                        digits = 4 if field in ("energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s") else 2
                        peers = [other.get_ydata()[list(other.get_xdata()).index(x)]
                                 for other in ax.lines if x in other.get_xdata()]
                        offset = 10 if y == max(peers) else -19
                        ax.annotate(f"{y:.{digits}f}", (x, y), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=10, color=line.get_color())
        else: ax.set_xlim(3, 41)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=17, y=.97)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .925), ncol=len(variants), frameon=False, fontsize=12)
    note = ("seed42；五个固定场景1042–1046；每场景500时隙；每个检查点共605个任务。\n"
            + ("C-Shared仅4k、8k通过冻结验收；15k时取消，后续没有可报告成绩。" if partial else
               "标记为真实冻结评估点；直线仅连接相邻点，无平滑、无误差棒；40k为固定主报告点。")
            + (" Shared−Event的4k完成数为0，其单位完成能耗和时延保留缺失。" if "Shared−Event" in variants else ""))
    fig.text(.075, .035, note, fontsize=10, color="#4A5560", va="bottom")
    fig.subplots_adjust(left=.085, right=.975, bottom=.155, top=.83, hspace=.37, wspace=.27)
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("png", "svg", "pdf"):
        path = FIGURES / f"{filename}.{suffix}"
        fig.savefig(path, dpi=180, facecolor="white")
        outputs.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    return outputs


def historical_and_diagnostic_summary(evidence):
    """Keep retired summaries and frozen interventions outside training ablations."""
    import re
    from matplotlib import pyplot as plt
    plan = evidence.read_json(ROOT / "metadata/cleanup/20261020_retire_ab/plan.json")
    history = []
    for item in plan["retired_historical_summary"]:
        source = item["source"]
        if "/checkpoint_progress/20261013_4k8k/" in source:
            step = 4000
        else:
            # The explicit final budget directory, not the old compound date label.
            match = re.search(r"/(4|8|12|16)k/", source)
            if not match: raise ValueError("unidentified historical checkpoint budget")
            step = int(match.group(1)) * 1000
        pooled = item["pooled"]
        if pooled["generated"] != 605 or item["evaluation_seeds"] != list(SEEDS) or item["episode_count"] != 5:
            raise ValueError("historical retained summary denominator differs")
        if not close(pooled["completion_ratio"], pooled["completed"] / 605):
            raise ValueError("historical completion ratio disagrees with retained counts")
        history.append({"variant": item["group"], "training_seed": 42, "training_steps": step,
                        "completed": pooled["completed"], "completion_ratio": pooled["completion_ratio"],
                        "evidence_scope": "retained_historical_aggregate_only", "original_source": source,
                        "original_source_still_present": filesystem_path(ROOT / source).exists()})
    if {(x["variant"], x["training_steps"]) for x in history} != {(v, s) for v in ("A", "B") for s in (4000, 8000, 12000, 16000)}:
        raise ValueError("historical A/B coverage differs")
    write_csv(TABLES / "historical_AB_summary_only.csv", history)
    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    for variant, color, marker in (("A", "#0072B2", "o"), ("B", "#009E73", "s")):
        group = sorted((x for x in history if x["variant"] == variant), key=lambda x: x["training_steps"])
        ax.plot([x["training_steps"] / 1000 for x in group], [x["completion_ratio"] * 100 for x in group],
                color=color, marker=marker, linewidth=2.2, markersize=7, label=variant)
        for x in group:
            ax.annotate(f"{x['completed']}/605", (x["training_steps"] / 1000, x["completion_ratio"] * 100),
                        xytext=(0, 11 if variant == "A" else -19), textcoords="offset points", ha="center", color=color)
    ax.set(title="图5  历史A/B对照：仅保留的4k–16k汇总", xlabel="累计真实训练步数（千步）", ylabel="任务完成率（%）", ylim=(0, 100), xticks=[4, 8, 12, 16])
    ax.grid(True, color="#DDE3E8", linewidth=.7)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.subplots_adjust(left=.1, right=.96, bottom=.25, top=.88)
    fig.text(.1, .055, "seed42；五个评估场景；每点605个任务。仅来自退役时保留的历史aggregate摘要。\n原模型及逐场景日志已按用户要求退役；未由原JSONL重新计算，不与现有40k结论混用。", fontsize=10, color="#4A5560")
    outputs = []
    for suffix in ("png", "svg", "pdf"):
        path = FIGURES / f"05_historical_AB_summary.{suffix}"
        fig.savefig(path, dpi=180, facecolor="white")
        outputs.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    # Keep the verified frozen CPU rule intervention as a separate endpoint table.
    report = evidence.read_json(ROOT / "metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k/03_independent_analysis.json")
    check = evidence.read_json(ROOT / "metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k/04_reporting_check.json")
    if report["status"] != "PASS" or check["status"] != "PASS":
        raise ValueError("frozen CPU intervention reporting is not accepted")
    return outputs, history, report["per_seed"]


def main():
    rows, evidence, comparisons = collect_saved_evidence()
    write_csv(TABLES / "all_verified_checkpoints.csv", rows)
    final = [row for row in rows if row["training_steps"] == 40000]
    write_csv(TABLES / "fixed40k_summary.csv", final)
    outputs = []
    for variants, title, filename, partial in [
        (["D", "D-Shared", "D-LR"], "图1  结构与学习率：完整D、共享表示与编码器学习率对照", "01_structure_and_learning_rate", False),
        (["D", "D-Shared", "D−Event", "Shared−Event"], "图2  Route事件Q监督：两种结构 × 监督开关", "02_event_four_cells", False),
        (["D", "D−TX-Pair", "D−Responsibility"], "图3  其他辅助监督：TX成对监督与责任TD", "03_tx_and_responsibility", False),
        (["C", "C-Shared"], "图4  C共享结构：仅报告已验收的4k与8k（实验已取消）", "04_c_shared_partial", True),
    ]:
        outputs.extend(draw_panel_set(rows, variants, title, filename, partial=partial))
    extra_outputs, history, diagnostic = historical_and_diagnostic_summary(evidence)
    outputs.extend(extra_outputs)
    from PIL import Image
    for relative in outputs:
        if relative.endswith(".png"):
            with Image.open(ROOT / relative) as image:
                image.load()
                if min(image.size) < 1200: raise ValueError("figure resolution is insufficient")
    proof = {"status": "PASS", "scope": "Saved evaluations only; no training/model loading/environment execution",
             "complete_variants": 7, "complete_checkpoint_cells": 70, "partial_C_checkpoint_cells": 4,
             "raw_method_scene_records_verified": len(rows) * 20, "evaluation_scenes": list(SEEDS),
             "training_seed": 42, "horizon": 500, "tasks_per_checkpoint": 605,
             "all_raw_summary_aggregate_comparison_CSV_metrics_match": True,
             "fixed_baselines_and_external_traces_match": True, "comparison_files": comparisons,
             "undefined_metrics": [{"variant": x["variant"], "step": x["training_steps"]} for x in rows if x["completed"] == 0],
             "source_sha256": evidence.hashes, "figure_outputs": outputs,
             "historical_AB_scope": "Eight retained summaries; not part of raw JSONL reconciliation count",
             "historical_AB_rows": history, "CPU_idle_frozen_diagnostic": diagnostic,
             "palette": "Repository-compatible colorblind-safe palette; fixed series colors and markers across figures",
             "smoothing": "none", "uncertainty": "none; do not reinterpret evaluation scenes as independent training seeds",
             "claim_boundary": "Single-seed descriptive ablations;40k fixed main endpoint; C-Shared cancelled after15k with only4k/8k accepted evaluations",
             "figure_lifecycle": "Conversation/research summary; plots are not automatically manuscript include targets",
             "regeneration": "D:/Miniconda/python.exe -B -X utf8 src/analysis/ablation_summary_20261029.py"}
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "validation.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (FIGURES / "figure_contract.json").write_text(json.dumps({k: v for k, v in proof.items() if k != "source_sha256"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "cells": len(rows), "source_files": len(evidence.hashes), "figures": outputs,
                      "fixed40k": final}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
