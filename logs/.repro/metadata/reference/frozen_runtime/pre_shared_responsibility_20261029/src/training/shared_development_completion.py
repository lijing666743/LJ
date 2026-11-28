"""Finish the authorized shared-D development run after its trainer exits.

This worker never constructs a trainer, resumes weights, or launches training.
It waits for the successful CLI marker, verifies the pinned inputs, performs
CPU-only frozen evaluation, and publishes source-grounded development reports.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SUCCESS_MARKER = "status=completed: QMIX training completed"
METHOD = "c_feature_credit_qmix"
MODE = "shared_single_v1"
LOSS_FIELDS = ("team_td_loss", "responsibility_loss", "route_event_loss",
               "task_value_loss", "tx_pair_loss")


class CompletionError(RuntimeError):
    """Stop completion without changing or restarting the experiment."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CompletionError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def workspace_path(path: str | Path) -> Path:
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT), "completion path is outside this workspace")
    require(not any(part.lower() in {".agents", "knowledge", ".git"}
                    for part in resolved.relative_to(ROOT).parts),
            "completion cannot access a protected output directory")
    return resolved


def publish_text(path: Path, content: str) -> None:
    """Create a result or validate its identical existing bytes; never replace it."""
    path = workspace_path(path)
    raw = content.encode("utf-8")
    if path.exists():
        require(path.read_bytes() == raw, "existing completion artifact differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)


def publish_json(path: Path, data: dict) -> None:
    publish_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def inspect_training_log(console_log: Path) -> str:
    """Return waiting/completed; reject an explicit failure even after success."""
    path = Path(console_log)
    if not path.is_file():
        return "waiting"
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    require("status=failed" not in content and "Traceback" not in content,
            "training console reports a failure; preserving all existing artifacts")
    return "completed" if SUCCESS_MARKER in content else "waiting"


class CompletionState:
    """An independent atomic state file with a heartbeat during long evaluations."""

    def __init__(self, directory: Path, config_path: Path, console_log: Path):
        self.path = directory / "completion_state.json"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        if self.path.exists():
            previous = read_json(self.path)
            require(previous.get("config") == str(config_path),
                    "existing completion state belongs to a different configuration")
        self.data = {"schema": "shared_development_completion_state.v1",
                     "pid": os.getpid(), "config": str(config_path),
                     "console_log": str(console_log), "status": "waiting",
                     "phase": "waiting_for_training", "started_at_utc": utc_now(),
                     "ended_at_utc": None, "worker_alive": True}
        self.update()

    def update(self, **fields: Any) -> None:
        with self.lock:
            self.data.update(fields)
            self.data["heartbeat_at_utc"] = utc_now()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # This worker owns this file. Read it before its atomic replacement.
            if self.path.exists():
                read_json(self.path)
            temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(self.data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, self.path)

    def start_heartbeat(self, interval: float) -> None:
        def beat():
            while not self.stop.wait(interval):
                self.update()
        self.thread = threading.Thread(target=beat, daemon=True)
        self.thread.start()

    def progress(self, record: dict) -> None:
        self.update(last_progress=record)
        print(json.dumps({"utc": utc_now(), **record}, ensure_ascii=False), flush=True)

    def close(self, status: str | None = None, **fields: Any) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        if status is not None:
            fields.update(status=status, ended_at_utc=utc_now())
        self.update(worker_alive=False, **fields)


def validate_preflight(config: Any, audit_directory: Path) -> dict:
    """Require the exact launch config and every pinned training source byte."""
    from ..models.qmix_trainer import implementation_fingerprints
    preflight = read_json(Path(audit_directory) / "01_preflight.json")
    require(preflight.get("status") == "PASS", "launch preflight did not pass")
    require(config.config_hash == preflight["config_hash"], "launch config hash changed")
    require(implementation_fingerprints() == preflight["implementation_source_sha256"],
            "training implementation source changed after launch")
    for name in ("logs_dir", "plots_dir", "dashboard_logs_dir"):
        require(getattr(config.output, name) == preflight["outputs"][name],
                "launch output directory changed: " + name)
        workspace_path(getattr(config.output, name))
    return preflight


def _check_finite(value: Any) -> int:
    import torch
    if torch.is_tensor(value):
        require(bool(torch.isfinite(value).all()), "nonfinite checkpoint tensor")
        return 1
    if isinstance(value, dict):
        return sum(_check_finite(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_check_finite(child) for child in value)
    if isinstance(value, float):
        require(math.isfinite(value), "nonfinite checkpoint scalar")
    return 0


def validate_training(config: Any) -> dict:
    """Validate real persisted training; derive counts from its declared budget.

    Supports the actual engineering config as well as 8k, allowing a test to
    exercise the real artifact/checkpoint path without inventing 8k outputs.
    """
    from ..models.qmix_continuation import load_continuation_checkpoint
    from ..config import canonical_config_identity_hash
    from ..env.randomness import derive_training_episode_seed
    paths = {key: workspace_path(value) for key, value in config.artifact_paths().items()}
    aggregate = read_json(paths["aggregate_metrics"])
    snapshot = read_json(paths["config_snapshot"])
    require(canonical_config_identity_hash(snapshot) == config.config_hash,
            "saved training snapshot differs from the launch configuration")
    checkpoint = load_continuation_checkpoint(paths["final_checkpoint"])
    require(checkpoint["runtime"]["device"] == config.training.mappo.training_device,
            "checkpoint training device differs from the requested runtime")
    q = config.training.qmix
    episodes = q.max_training_episodes
    steps = q.max_training_environment_steps
    chunks = episodes * math.ceil(config.environment.episode_horizon / q.recurrent_sequence_length_slots)
    expected_updates = max(0, chunks - q.sequence_batch_size + 1)
    require(checkpoint["config_hash"] == config.config_hash and checkpoint["kind"] == "final",
            "final checkpoint configuration/kind differs")
    require(checkpoint["steps"] == steps and checkpoint["next_episode"] == episodes
            and checkpoint["update_count"] == expected_updates,
            "final checkpoint step/episode/update counts differ")
    require(aggregate["environment_steps"] == steps and aggregate["optimizer_updates"] == expected_updates,
            "training aggregate budget/counters differ")
    require(aggregate["episodes"] == checkpoint["episodes"]
            and aggregate["updates"] == checkpoint["updates"],
            "training histories differ between JSON and final checkpoint")
    history, updates = aggregate["episodes"], aggregate["updates"]
    require(len(history) == episodes and len(updates) == expected_updates,
            "training history length differs")
    raw = [json.loads(line) for line in paths["raw_metrics"].read_text(encoding="utf-8").splitlines() if line.strip()]
    require(raw == history, "raw JSONL differs from checkpoint episode history")
    with paths["dashboard_csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == episodes, "dashboard CSV row count differs from actual episodes")
    for index, (row, episode) in enumerate(zip(rows, history)):
        require(set(row) == set(episode), "dashboard CSV columns differ from checkpoint")
        require(all(row[key] == ("" if value is None else str(value))
                    for key, value in episode.items()), "dashboard CSV values differ from checkpoint")
        require(episode["episode"] == index and episode["environment_steps"] == (index + 1) * config.environment.episode_horizon,
                "episode/step history is not contiguous")
        require(episode["environment_seed"] == derive_training_episode_seed(config.seed, index),
                "episode environment seed differs from launch seed policy")
        require(episode["c_feature_backbone_mode"] == config.training.qmix.c_feature_backbone_mode,
                "episode backbone label differs")
    require(paths["dashboard_png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),
            "training dashboard is missing or not a PNG")
    from PIL import Image
    with Image.open(paths["dashboard_png"]) as dashboard:
        dashboard_size = list(dashboard.size)
        dashboard.verify()
    tensor_counts = {key: _check_finite(checkpoint[key]) for key in ("online", "target", "optimizer")}
    _check_finite(history)
    _check_finite(updates)
    require(bool(checkpoint["optimizer"]["state"]) and all(tensor_counts.values()),
            "training checkpoint has no Adam or model state")
    require(sum(bool(row["target_updated"]) for row in updates)
            == expected_updates // q.target_update_interval_updates,
            "target synchronization count differs")
    for field in LOSS_FIELDS:
        require(any(row.get(field, 0) > 0 for row in updates), "no observed training signal for " + field)
    samples = {field: sum(row[field] for row in updates)
               for field in ("route_credit_samples", "task_value_samples", "tx_pair_samples")}
    require(all(count > 0 for count in samples.values()), "one or more auxiliary targets have no samples")
    credit = checkpoint["credit_collection_state"]
    require(credit["total_shadow_steps"] == history[-1]["shadow_steps"]
            and credit["pair_count"] == history[-1]["paired_labels"], "shadow/pair accounting differs")
    require(credit["pair_count"] > 0 and credit["total_shadow_steps"] > 0,
            "no paired shadow evidence in completed training")
    require(all(seq["hidden"].shape[-1] == config.training.qmix.gru_hidden_dimension
                for seq in checkpoint["replay"]["sequences"]), "shared replay hidden geometry differs")
    return {"schema": "shared_development_training_validation.v1", "status": "PASS",
            "config_hash": config.config_hash, "c_feature_backbone_mode": config.training.qmix.c_feature_backbone_mode,
            "seed": config.seed, "factual_steps": steps, "episodes": episodes,
            "optimizer_updates": expected_updates, "target_syncs": expected_updates // q.target_update_interval_updates,
            "shadow_steps": credit["total_shadow_steps"], "paired_labels": credit["pair_count"],
            "sample_uses_in_replay_updates_not_unique_labels": samples,
            "finite_checkpoint_tensor_counts": tensor_counts,
            "json_csv_checkpoint_history_match": True, "dashboard_csv_rows": len(rows),
            "dashboard_dimensions": dashboard_size,
            "cost_by_checkpoint": {str(row["environment_steps"]): {
                "factual_steps": row["environment_steps"], "shadow_steps": row["shadow_steps"],
                "paired_labels": row["paired_labels"], "optimizer_updates": row["optimizer_updates"]}
                for row in history if row["environment_steps"] % q.checkpoint_interval_steps == 0
                or row["environment_steps"] == steps},
            "training_signal_gate_status": aggregate["signal_gate_status"],
            "files_sha256": {str(path.relative_to(ROOT)): file_sha256(path)
                for key, path in paths.items() if key in {"config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png"}},
            "claim_boundary": "Single-seed early development; no convergence or final superiority claim"}


def _summarize_metrics(metrics: list[dict]) -> dict:
    counts = {key: sum(row[key] for row in metrics)
              for key in ("generated", "completed", "expired", "truncated")}
    require(counts["generated"] == 605 and counts["generated"] == sum(
        counts[key] for key in ("completed", "expired", "truncated")),
        "pooled task conservation/denominator differs")
    totals = {key: math.fsum(row[key] for row in metrics)
              for key in ("total_energy_j", "cpu_energy_j", "tx_energy_j", "total_reward")}
    delay = math.fsum((row["completed_task_e2e_delay_s"] or 0) * row["completed"] for row in metrics)
    return {**counts, **totals,
            "pooled_completion_ratio": counts["completed"] / counts["generated"],
            "scene_mean_completion_ratio": math.fsum(row["completion_ratio"] for row in metrics) / len(metrics),
            "pooled_energy_per_completed_task_j": totals["total_energy_j"] / counts["completed"] if counts["completed"] else None,
            "completed_task_weighted_e2e_delay_s": delay / counts["completed"] if counts["completed"] else None}


def _original_records(reference: dict, step: int, expected: set) -> dict:
    """Rebuild the original summary from pinned raw records, checking its cache."""
    paths = [relative for relative in reference["source_files_sha256"]
             if relative.endswith("/episode_metrics.jsonl")
             and f"/step_{step:06d}/" in relative]
    require(len(paths) == 1, "original raw checkpoint record source is ambiguous")
    records = [json.loads(line) for line in workspace_path(paths[0]).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    require(len(records) == len(expected)
            and {(row["method_id"], row["evaluation_seed"]) for row in records} == expected,
            "original raw scene coverage differs")
    rebuilt = {}
    for method in sorted({method for method, _ in expected}):
        selected = sorted((row for row in records if row["method_id"] == method),
                          key=lambda row: row["evaluation_seed"])
        cached = reference["evaluation"][str(step)]["methods"][method]
        summary = _summarize_metrics([row["metrics"] for row in selected])
        for key, value in summary.items():
            saved = cached[key]
            require((value is None and saved is None)
                    or (value is not None and saved is not None
                        and math.isclose(value, saved, rel_tol=1.e-12, abs_tol=1.e-12)),
                    "original reference cached summary differs from raw evidence: " + key)
        scenes = [{"evaluation_seed": row["evaluation_seed"], "metrics": row["metrics"],
                   "external_trace_sha256": row["external_trace_sha256"],
                   "action_trace_sha256": row["action_trace_sha256"]} for row in selected]
        require(scenes == cached["per_scene"], "original reference cached scenes differ from raw evidence")
        rebuilt[method] = {**summary, "per_scene": scenes}
    return rebuilt


def _original_training_cost(reference: dict) -> dict:
    paths = [relative for relative in reference["source_files_sha256"]
             if relative.endswith("/aggregate_metrics.json") and "/checkpoint_progress/" not in relative]
    require(len(paths) == 1, "original training aggregate source is ambiguous")
    training = read_json(workspace_path(paths[0]))
    episodes, updates = training["episodes"], training["updates"]
    cost = {"factual_steps": training["environment_steps"], "episodes": len(episodes),
            "optimizer_updates": training["optimizer_updates"],
            "target_syncs": sum(bool(row["target_updated"]) for row in updates),
            "shadow_steps": episodes[-1]["shadow_steps"], "paired_labels": episodes[-1]["paired_labels"],
            "per_checkpoint": {str(step): {
                "factual_steps": step, "shadow_steps_cumulative": row["shadow_steps"],
                "paired_labels_cumulative": row["paired_labels"],
                "optimizer_updates_cumulative": row["optimizer_updates"]}
                for step in (4000, 8000) for row in episodes if row["environment_steps"] == step},
            "shadow_pair_fields": "Episode shadow_steps/paired_labels are cumulative, not summed",
            "training_reward_sum": math.fsum(row["reward"] for row in episodes),
            "training_energy_j_sum": math.fsum(row["total_energy_j"] for row in episodes)}
    require(cost == reference["training_cost"], "original cached training cost differs from raw history")
    return cost


def build_comparison(config: Any, series_result: dict, reference_path: Path) -> dict:
    """Recompute pooled quantities and match the original per-scene evidence."""
    reference = read_json(reference_path)
    require(reference["status"] == "PASS" and reference["training_seed"] == config.seed,
            "original D reference identity differs")
    require(reference["evaluation_seeds"] == list(config.evaluation.evaluation_seeds),
            "original D reference scenes differ")
    for relative, expected in reference["source_files_sha256"].items():
        require(file_sha256(workspace_path(relative)) == expected, "original D reference source changed: " + relative)
    original_training_cost = _original_training_cost(reference)
    manifest = series_result["manifest"]
    require(manifest["network_updates"] == 0 and manifest["episode_count"] == 40,
            "frozen evaluation has unexpected update/record counts")
    rows, per_scene = [], []
    baseline_matches = 0
    checkpoints = Path(config.artifact_paths()["checkpoint_directory"])
    for cp in manifest["checkpoints"]:
        step = cp["training_steps"]
        episode_path = checkpoints.parent / "checkpoint_progress" / f"step_{step:06d}" / cp["evaluation_run_id"] / "episode_metrics.jsonl"
        records = [json.loads(line) for line in episode_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        expected = {(method, seed) for method in manifest["method_suite"] for seed in config.evaluation.evaluation_seeds}
        require({(row["method_id"], row["evaluation_seed"]) for row in records} == expected and len(records) == len(expected),
                "frozen evaluation scene coverage differs")
        original = _original_records(reference, step, expected)
        for record in records:
            source = next(r for r in original[record["method_id"]]["per_scene"]
                          if r["evaluation_seed"] == record["evaluation_seed"])
            require(record["external_trace_sha256"] == source["external_trace_sha256"],
                    "shared/original external scene trace differs")
            require(record["metrics"]["generated"] == source["metrics"]["generated"],
                    "shared/original generated task count differs")
            if record["method_id"] != METHOD:
                require(record["metrics"] == source["metrics"]
                        and record["action_trace_sha256"] == source["action_trace_sha256"],
                        "shared/original fixed baseline differs")
                baseline_matches += 1
            else:
                per_scene.append({"training_steps": step, "training_seed": config.seed,
                    "c_feature_backbone_mode": MODE, "evaluation_seed": record["evaluation_seed"],
                    "external_trace_sha256": record["external_trace_sha256"],
                    "original_metrics": source["metrics"], "shared_metrics": record["metrics"]})
        selected = [row["metrics"] for row in records if row["method_id"] == METHOD]
        shared = _summarize_metrics(selected)
        for label, mode, values in (("D", "dual_private_v1", original[METHOD]), ("D-Shared", MODE, shared)):
            rows.append({"variant": label, "c_feature_backbone_mode": mode,
                "training_seed": config.seed, "training_steps": step,
                **{key: value for key, value in values.items() if key != "per_scene"}})
    require(baseline_matches == 30, "shared/original fixed baseline matching count differs")
    for relative, expected in reference["source_files_sha256"].items():
        require(file_sha256(workspace_path(relative)) == expected, "original D source changed during comparison: " + relative)
    return {"schema": "shared_development_comparison.v1", "status": "PASS",
            "training_seed": config.seed, "evaluation_seeds": list(config.evaluation.evaluation_seeds),
            "rows": rows, "per_scene": per_scene, "fixed_baseline_exact_matches_to_original": baseline_matches,
            "matched_external_scene_traces": len(per_scene),
            "original_training_cost": original_training_cost,
            "original_reference_sha256": file_sha256(reference_path),
            "claim_boundary": "Early single-training-seed development comparison, not a final ablation or statistical significance result"}


def _csv_text(rows: list[dict]) -> str:
    output = io.StringIO(newline="")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(output, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_reports(config: Any, validation: dict, comparison: dict, audit_directory: Path) -> list[str]:
    """Publish only validated numeric results and append bounded progress notes."""
    table = workspace_path(config.output.dashboard_logs_dir) / "comparison"
    comparison["shared_training_cost"] = {key: validation[key] for key in
        ("factual_steps", "episodes", "optimizer_updates", "target_syncs", "shadow_steps", "paired_labels")}
    for row in comparison["rows"]:
        step = str(row["training_steps"])
        if row["variant"] == "D":
            cost = comparison["original_training_cost"]["per_checkpoint"][step]
            row.update(factual_steps=cost["factual_steps"],
                shadow_steps_cumulative=cost["shadow_steps_cumulative"],
                paired_labels_cumulative=cost["paired_labels_cumulative"],
                optimizer_updates_cumulative=cost["optimizer_updates_cumulative"])
        else:
            cost = validation["cost_by_checkpoint"][step]
            row.update(factual_steps=cost["factual_steps"],
                shadow_steps_cumulative=cost["shadow_steps"],
                paired_labels_cumulative=cost["paired_labels"],
                optimizer_updates_cumulative=cost["optimizer_updates"])
    validation_path = audit_directory / "02_training_validation.json"
    comparison_path = audit_directory / "03_comparison.json"
    csv_path = table / "D_vs_DShared_seed42_4k8k.csv"
    publish_json(validation_path, validation)
    publish_json(comparison_path, comparison)
    publish_text(csv_path, _csv_text(comparison["rows"]))
    lines = ["# D共享单路径：seed42的8k开发检查", "", "日期：2026-10-23。",
        "", "完整D为主方法，D-Shared为共享GATv2+GRU结构消融。以下为一个训练seed、五个固定开发场景的早期结果；尚不能作为固定40k、多seed消融结论，未进行统计显著性或泛化判断。",
        "", "| 版本 | 真实训练步 | 完成/605 | 完成率 | 总能耗J | J/完成 | 完成任务加权时延s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in comparison["rows"]:
        energy = row["pooled_energy_per_completed_task_j"]
        delay = row["completed_task_weighted_e2e_delay_s"]
        # Zero completion remains NA rather than an invented energy or delay.
        lines.append(f"| {row['variant']} | {row['training_steps']} | {row['completed']}/605 | "
                     f"{100*row['pooled_completion_ratio']:.2f}% | {row['total_energy_j']:.6f} | "
                     + (f"{energy:.6f}" if energy is not None else "NA") + " | "
                     + (f"{delay:.6f}" if delay is not None else "NA") + " |")
    costs = comparison["shared_training_cost"]
    lines += ["", f"共享版实际完成{costs['factual_steps']}真实步、{costs['episodes']}回合、{costs['optimizer_updates']}次更新；额外shadow步{costs['shadow_steps']}，成对标签{costs['paired_labels']}。真实交互与额外模拟成本分列，不能由相同真实步推断总训练成本相同。",
        "", "4k和8k均按预先固定预算保存并冻结评估，参数更新为0。与原D逐场景外部轨迹及任务分母匹配，30条固定策略记录的指标与动作轨迹匹配。训练JSON、CSV和最终checkpoint历史一致，online/target/Adam有限，四项辅助信用均存在学习样本。",
        "", "本轮只比较现有双路径方案与所定义共享方案；参数容量及编码器学习率分工存在已登记差异。8k时epsilon尚未退火完成，早期分数不能用于挑选性筛掉版本，也不能解释为已证明梯度冲突。后续是否延伸预算仍需用户安排；本worker未启动续训或额外seed。",
        "", f"配置hash：`{config.config_hash}`。",
        "", f"真实数值与来源审计：`{comparison_path.relative_to(ROOT).as_posix()}`；训练验收：`{validation_path.relative_to(ROOT).as_posix()}`；可复算CSV：`{csv_path.relative_to(ROOT).as_posix()}`。", ""]
    report = ROOT / "sections/results/20261023_D_SHARED_SEED42_8K.md"
    publish_text(report, "\n".join(lines))
    marker = f"<!-- d-shared-seed42-8k:{config.config_hash} -->"
    note = (f"{marker}\n2026-10-23，D共享单路径seed42的8k训练及4k/8k冻结开发评估已完成核验，"
            "真实/额外shadow成本分列，与原D逐场景对齐核验通过；本轮仍为早期单seed开发，未形成最终消融结论。"
            "详见[开发结果](sections/results/20261023_D_SHARED_SEED42_8K.md)。\n")
    status_note = note.replace("(sections/results/", "(../../sections/results/")
    for path, addition in ((ROOT / "README.md", note),
                           (ROOT / "docs/results/CURRENT_EXPERIMENT_STATUS.md", status_note)):
        previous = path.read_text(encoding="utf-8")
        if marker not in previous:
            first, separator, rest = previous.partition("\n")
            # Preserve all existing material; add only the new macro progress.
            path.write_text(first + separator + "\n" + addition + "\n" + rest, encoding="utf-8")
    return [str(path) for path in (validation_path, comparison_path, csv_path, report)]


def complete_run(config_path: Path, console_log: Path, audit_directory: Path,
                 state: CompletionState) -> dict:
    from ..config import load_run_config
    from ..evaluation.qmix_checkpoint_progress import QMIXCheckpointProgressRunner
    import torch
    require(inspect_training_log(console_log) == "completed", "training completion marker is missing")
    config = load_run_config(config_path)
    require(config.method_id == METHOD and config.training.qmix.c_feature_backbone_mode == MODE,
            "completion requires the shared D configuration")
    require(config.seed == 42 and config.environment.episode_horizon == 500
            and config.training.qmix.max_training_episodes == 16
            and config.training.qmix.max_training_environment_steps == 8000
            and config.training.qmix.checkpoint_interval_steps == 4000
            and list(config.evaluation.evaluation_seeds) == list(range(1042, 1047)),
            "completion is limited to the authorized seed42 8k development budget")
    state.update(status="running", phase="source_verification", config_hash=config.config_hash)
    validate_preflight(config, audit_directory)
    state.update(phase="training_validation")
    validation = validate_training(config)
    require(validation["optimizer_updates"] == 225, "8k optimizer update count is not 225")
    torch.set_num_threads(1)
    state.update(phase="CPU_frozen_evaluation")
    result = QMIXCheckpointProgressRunner(config, device="cpu", reuse_completed=True).run(progress=state.progress)
    state.update(phase="matched_comparison")
    validate_preflight(config, audit_directory)
    comparison = build_comparison(config, result, audit_directory / "original_D_reference.json")
    require(inspect_training_log(console_log) == "completed", "training log changed to failure")
    state.update(phase="publishing_verified_reports")
    artifacts = write_reports(config, validation, comparison, audit_directory)
    return {"artifacts": artifacts, "validation_status": "PASS", "factual_steps": 8000,
            "frozen_evaluation_updates": 0, "evaluated_checkpoints": [4000, 8000],
            "claim_boundary": comparison["claim_boundary"]}


def run_worker(config_path: Path, console_log: Path, audit_directory: Path, *,
               once: bool = False, poll_seconds: float = 30,
               timeout_hours: float = 24) -> int:
    require(0 < poll_seconds <= 30 and 0 < timeout_hours <= 24,
            "poll must be <=30 seconds and wait timeout <=24 hours")
    config_path, console_log, audit_directory = map(workspace_path, (config_path, console_log, audit_directory))
    audit_directory.mkdir(parents=True, exist_ok=True)
    lock_path = audit_directory / "completion_worker.lock"
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise CompletionError("completion worker lock exists; inspect its PID before restarting") from exc
    state = None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
        state = CompletionState(audit_directory, config_path, console_log)
        state.start_heartbeat(poll_seconds)
        started = time.monotonic()
        while inspect_training_log(console_log) != "completed":
            if once:
                state.close(phase="waiting_for_training", last_check="completion marker absent; no evaluation performed")
                return 0
            require(time.monotonic() - started < timeout_hours * 3600,
                    "training completion not observed within the bounded waiting period")
            time.sleep(poll_seconds)
        outcome = complete_run(config_path, console_log, audit_directory, state)
        state.close("completed", phase="completed", **outcome)
        print(json.dumps({"status": "completed", **outcome}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        if state is not None:
            state.close("failed", phase="failed", error_type=type(exc).__name__, error=str(exc),
                        recovery="Artifacts preserved; no training restart or budget extension attempted")
        print("Shared development completion failed: " + str(exc), flush=True)
        return 1
    finally:
        lock_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--console-log", required=True, type=Path)
    parser.add_argument("--audit-directory", required=True, type=Path)
    parser.add_argument("--once", action="store_true", help="Check the trainer log once; return waiting when unfinished")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--timeout-hours", type=float, default=24)
    args = parser.parse_args(argv)
    try:
        return run_worker(args.config, args.console_log, args.audit_directory,
                          once=args.once, poll_seconds=args.poll_seconds, timeout_hours=args.timeout_hours)
    except (OSError, ValueError, CompletionError) as exc:
        print("Shared development completion error: " + str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
