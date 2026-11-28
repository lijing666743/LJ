"""Run the approved frozen D-Fixed Main-to-Route coefficient comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from bifixed_coefficient_grid import override_coefficient, use_frozen_runtime
from bifixed_reverse_diagnostic import terminal_counts, write_line


ROOT_NAME = Path("ablations/d-main-to-route/fixed/seed42/coefficient-screen-20261123")
SCALES = ("0.05", "0.15")
SCENES = tuple(range(2026103100, 2026103120))
METHOD = "c_feature_credit_qmix"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_arm(runtime, checkpoint, snapshot, baseline_path, historical, reference, output, scale):
    use_frozen_runtime(runtime)
    import torch
    from src.config import QMIX_FIXED_CROSS_BACKBONE, load_run_config
    from src.evaluation import cfc_qmix_complexity as screen, qmix_runner
    from src.evaluation.development_bridge import validate_pair, validate_rows
    from src.evaluation.service_telemetry import EvaluationServiceTelemetryCollector, snapshot_tasks
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    torch.set_num_threads(1)
    config = screen.evaluation_config(load_run_config(snapshot), SCENES)
    config = replace(config, output=replace(config.output, logs_dir=str(baseline_path.parents[1])))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40000)
    if (runner.source_seed, runner.training_steps, runner.backbone_mode, runner.source_config_hash,
            runner.checkpoint_hash, config.config_hash, runner.run_id) != (
            42, 40000, QMIX_FIXED_CROSS_BACKBONE, historical["source_training_config_hash"],
            historical["checkpoint_sha256"], historical["config_hash"], historical["evaluation_run_id"]):
        raise ValueError("Checkpoint or evaluation configuration differs from the archived D-Fixed baseline")
    if runner.agent.training or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                                    for p in runner.agent.parameters()):
        raise ValueError("Expected a frozen CPU float32 actor")
    actor_hash = state_digest(runner.agent.state_dict())
    arm = output / f"forward-{scale}"
    arm.mkdir()
    run_id = f"{runner.run_id}__{output.name}__forward-{scale}"
    environment = qmix_runner.U2UMECEnvironment

    class ObservedEnvironment(environment):
        def reset(self, *args, **kwargs):
            result = super().reset(*args, **kwargs)
            self.service_probe = EvaluationServiceTelemetryCollector(
                evaluation_run_id=run_id, method_id=METHOD, evaluation_seed=self.config.seed, episode_id=0)
            captured.append(self)
            return result

        def step(self, proposals):
            before = snapshot_tasks(self.lifecycle.active_tasks())
            result = super().step(proposals)
            self.service_probe.observe_step(before=before, after=snapshot_tasks(self.lifecycle.tasks.values()),
                                            step_info=result.info)
            return result

    rows = []
    route_totals, expire_stages = Counter(), Counter()
    with ExitStack() as stack:
        episodes = stack.enter_context((arm / "episodes.jsonl").open("x", encoding="utf-8"))
        task_log = stack.enter_context((arm / "tasks.jsonl").open("x", encoding="utf-8"))
        stack.enter_context(patch.object(qmix_runner, "U2UMECEnvironment", ObservedEnvironment))
        stack.enter_context(patch.object(torch.optim.Adam, "step", side_effect=AssertionError("No optimizer updates")))
        stack.enter_context(patch.object(QMIXTrainer, "train", side_effect=AssertionError("No training")))
        override_coefficient(stack, runner.agent.route_cross_residual, scale)
        for scene, baseline in zip(SCENES, reference, strict=True):
            captured = []
            row = runner.episode(METHOD, scene).artifact_record(run_id)
            validate_rows([row], [scene], METHOD)
            validate_pair([row], [baseline])
            observed, = captured
            tasks = observed.service_probe.task_records()
            terminal_counts(tasks, row["metrics"])
            for task in tasks:
                source, destination = task["source_uav"], task["destination_uav"]
                route = "unbound" if destination is None else "local" if destination == source else "remote"
                route_totals[route] += 1
                if task["final_status"] == "EXPIRED":
                    expire_stages[task["expire_stage"]] += 1
                write_line(task_log, {**task, "route_class": route})
            write_line(episodes, row)
            episodes.flush()
            task_log.flush()
            rows.append(row)
            counts = row["metrics"]
            print(f"Main->Route={scale} scene={scene} completed={counts['completed']}/{counts['generated']}", flush=True)
    if state_digest(runner.agent.state_dict()) != actor_hash or digest(checkpoint) != runner.checkpoint_hash:
        raise ValueError("Frozen actor or checkpoint changed")
    summary = screen.summarize(rows)
    if sum(route_totals.values()) != summary["generated"] or sum(expire_stages.values()) != summary["expired"]:
        raise ValueError("Task summaries do not match evaluation totals")
    screen.write_json(arm / "validation.json", {
        "status": "PASS", "evaluation_run_id": run_id, "main_to_route": scale, "scenes": SCENES,
        "new_episodes": len(rows), "optimizer_updates": 0, "actor_sha256": actor_hash,
        "episodes_sha256": digest(arm / "episodes.jsonl"), "tasks_sha256": digest(arm / "tasks.jsonl"),
        "route_counts": dict(route_totals), "expired_by_stage": dict(expire_stages), "metrics": summary,
    })
    print(f"PASS Main->Route={scale}: {summary['completed']} completed", flush=True)
    return rows, actor_hash


def paired_statistics(all_rows, historical_shared):
    import numpy as np

    generated = np.array([row["metrics"]["generated"] for row in all_rows["0.10"]])
    resamples = np.random.default_rng(20261123).integers(len(SCENES), size=(10000, len(SCENES)))
    completed = {scale: np.array([row["metrics"]["completed"] for row in rows]) for scale, rows in all_rows.items()}
    completed["D-Shared"] = np.array([int(row["completed"]) for row in historical_shared])
    summaries = []
    for scale, references in (("0.05", ("0.10", "D-Shared")), ("0.10", ("D-Shared",)),
                              ("0.15", ("0.10", "D-Shared", "0.05"))):
        for reference in references:
            change = completed[scale] - completed[reference]
            low, high = np.percentile(100 * change[resamples].sum(axis=1) / generated[resamples].sum(axis=1), [2.5, 97.5])
            summaries.append({"main_to_route": scale, "reference": reference, "completed_delta": int(change.sum()),
                              "completion_delta_pp": float(100 * change.sum() / generated.sum()),
                              "paired_scene_bootstrap_ci95_pp": [float(low), float(high)],
                              "scene_wins": int((change > 0).sum()), "scene_ties": int((change == 0).sum()),
                              "scene_losses": int((change < 0).sum())})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    arguments = parser.parse_args()
    workspace = arguments.workspace.resolve()
    logs = workspace / "logs"
    legacy_validation = read_json(logs / "residual_unidirectional_validation.json")
    baseline_source = legacy_validation["sources"]["D-Fixed"]
    baseline_path = Path(baseline_source["episodes_path"])
    historical_manifest = baseline_path.with_name("evaluation_manifest.json")
    historical = read_json(historical_manifest)
    index = read_json(logs / "experiment_batches.json")["runs"]["d_fixed_seed42"]
    checkpoint = workspace / index["checkpoint"]
    snapshot = workspace / index["snapshot"]
    if (legacy_validation["status"], historical["training_seed"], historical["training_steps"],
            historical["network_updates"], tuple(historical["evaluation_seeds"]), digest(checkpoint), digest(baseline_path)) != (
            "PASS", 42, 40000, 0, SCENES, baseline_source["checkpoint_sha256"], baseline_source["episodes_sha256"]):
        raise ValueError("The archived reference or checkpoint failed preflight")

    import torch
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_sources = {**payload["implementation_source_sha256"], **historical["evaluation_source_sha256"]}
    del payload
    runtime_candidates = (workspace, logs / "ablations/d-bifixed/v1/runtime")
    for runtime in runtime_candidates:
        if all((runtime / path).is_file() and digest(runtime / path) == value for path, value in expected_sources.items()):
            break
    else:
        raise ValueError("No source tree matches both the checkpoint and historical evaluation fingerprints")
    use_frozen_runtime(runtime)
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation.development_bridge import read_rows, validate_rows

    reference = read_rows(baseline_path)
    validate_rows(reference, SCENES, METHOD)
    shared_csv = logs / "residual_unidirectional_scenes.csv"
    with shared_csv.open(encoding="utf-8", newline="") as stream:
        shared = [row for row in csv.DictReader(stream) if row["model"] == "Shared42"]
    for row, fixed in zip(shared, reference, strict=True):
        if (int(row["scene"]), row["external_trace_sha256"], int(row["generated"])) != (
                fixed["evaluation_seed"], fixed["external_trace_sha256"], fixed["metrics"]["generated"]):
            raise ValueError("The archived D-Shared scenes are not paired with D-Fixed")
    shared_summary, = (row for row in legacy_validation["model_summary"] if row["model"] == "Shared42")
    for metric in ("generated", "completed", "expired", "truncated"):
        if sum(int(row[metric]) for row in shared) != shared_summary[metric]:
            raise ValueError(f"The D-Shared {metric} differs from its archived validation receipt")
    source_hashes = {path: digest(path) for path in (checkpoint, snapshot, baseline_path, historical_manifest, shared_csv)}
    output = logs / ROOT_NAME
    dashboard = workspace / "dashboard_logs" / ROOT_NAME
    if output.exists() or dashboard.exists():
        raise FileExistsError("The screen output already exists")
    output.mkdir(parents=True)
    screen.write_json(output / "protocol.json", {
        "kind": "paired_frozen_development", "training_seed": 42, "checkpoint_steps": 40000,
        "checkpoint_sha256": source_hashes[checkpoint], "script_sha256": digest(Path(__file__)),
        "source_fingerprints": expected_sources, "evaluation_config_hash": historical["config_hash"],
        "historical_episodes_sha256": source_hashes[baseline_path], "shared_csv_sha256": source_hashes[shared_csv],
        "scenes": SCENES, "new_main_to_route": SCALES, "reused_main_to_route": "0.10",
        "shared_completed": shared_summary["completed"], "decision_rule": "frozen_greedy_cpu_float32",
        "bootstrap_unit": "paired_scene", "bootstrap_samples": 10000, "bootstrap_seed": 20261123,
        "task_telemetry": "new arms only; archived D-Fixed and D-Shared provide episode metrics",
    })
    print(f"PASS preflight: matched training and evaluation sources, 20 reused scenes, {output}", flush=True)

    all_rows = {"0.10": reference}
    actor_hashes = set()
    with ProcessPoolExecutor(max_workers=len(SCALES)) as pool:
        work = {scale: pool.submit(evaluate_arm, runtime, checkpoint, snapshot, baseline_path, historical,
                                   reference, output, scale) for scale in SCALES}
        for scale, future in work.items():
            rows, actor_hash = future.result()
            all_rows[scale] = rows
            actor_hashes.add(actor_hash)
    if len(actor_hashes) != 1 or any(digest(path) != value for path, value in source_hashes.items()):
        raise ValueError("The arms did not preserve their common frozen actor or archived evidence")

    dashboard.mkdir(parents=True)
    summary = [{"main_to_route": scale, "origin": "reused" if scale == "0.10" else "new", **screen.summarize(all_rows[scale])}
               for scale in ("0.05", "0.10", "0.15")]
    screen.write_csv(dashboard / "model_summary.csv", summary)
    screen.write_csv(dashboard / "per_scene.csv", [
        {"main_to_route": scale, "scene": row["evaluation_seed"], "external_trace_sha256": row["external_trace_sha256"],
         **row["metrics"]} for scale, rows in all_rows.items() for row in rows
    ])
    screen.write_json(output / "validation.json", {
        "status": "PASS", "actual_evaluation_episodes": sum(len(all_rows[scale]) for scale in SCALES),
        "reused_fixed_episodes": len(reference), "reused_shared_episodes": len(shared), "optimizer_updates": 0,
        "checkpoint_sha256": source_hashes[checkpoint], "actor_sha256": actor_hashes.pop(), "summary": summary,
        "paired_contrasts": paired_statistics(all_rows, shared),
        "model_summary_sha256": digest(dashboard / "model_summary.csv"), "per_scene_sha256": digest(dashboard / "per_scene.csv"),
    })
    print(f"PASS: {output / 'validation.json'}", flush=True)


if __name__ == "__main__":
    main()
