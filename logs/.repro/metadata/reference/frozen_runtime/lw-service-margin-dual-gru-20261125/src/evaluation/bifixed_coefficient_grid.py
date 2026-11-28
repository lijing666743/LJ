"""Evaluate the approved two-direction coefficient grid without changing the actor weights."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from pathlib import Path
import sys
from unittest.mock import patch

from bifixed_reverse_diagnostic import EXPERIMENT, write_line


GRID = (("0.10", "0"), ("0.10", "0.025"), ("0.05", "0"), ("0.05", "0.025"))
HISTORICAL = ("D-Fixed", "D-Shared")
GRID_NAME = "coefficient-grid-20261123"


def use_frozen_runtime(runtime):
    location = str(runtime)
    if location not in sys.path:
        sys.path.insert(0, location)


def arm_name(coefficients):
    forward, reverse = coefficients
    return f"forward-{forward}__reverse-{reverse}"


def override_coefficient(stack, adapter, coefficient):
    if coefficient == "0.10":
        return

    weight = float(coefficient)

    def forward(donor, receiver):
        if weight == 0:
            return receiver
        return receiver + weight * adapter.projection(donor.detach()).tanh()

    stack.enter_context(patch.object(adapter, "forward", forward))


def evaluate_arm(runtime, checkpoint, protocol, output, coefficients, reference):
    use_frozen_runtime(runtime)
    import torch
    from src.config import load_run_config
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation.cfc_qmix_bifixed_eval import METHOD, SCENES
    from src.evaluation.development_bridge import validate_pair, validate_rows
    from src.evaluation.qmix_runner import QMIXEvaluationRunner
    from src.models.c_feature_qmix_bidirectional import BIDIRECTIONAL_MODE
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    torch.set_num_threads(1)
    source = load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
    config = screen.evaluation_config(source, SCENES)
    runner = QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40000)
    actor_hash = state_digest(runner.agent.state_dict())
    if (runner.source_seed, runner.training_steps, runner.backbone_mode, runner.source_config_hash,
            runner.checkpoint_hash, actor_hash) != (42, 40000, BIDIRECTIONAL_MODE, protocol["training_config_hash"],
                                                   protocol["checkpoint_sha256"], protocol["actor_sha256"]):
        raise ValueError("The loaded actor does not match the prior frozen diagnostic")
    if runner.agent.training or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                                    for p in runner.agent.parameters()):
        raise ValueError("Expected the frozen CPU float32 actor")

    arm = output / arm_name(coefficients)
    arm.mkdir()
    path = arm / "episodes.jsonl"
    run_id = f"{runner.run_id}__{output.name}__{arm.name}"
    rows = []
    with ExitStack() as stack:
        stream = stack.enter_context(path.open("x", encoding="utf-8"))
        stack.enter_context(patch.object(torch.optim.Adam, "step", side_effect=AssertionError("No optimizer steps")))
        stack.enter_context(patch.object(QMIXTrainer, "train", side_effect=AssertionError("No training")))
        override_coefficient(stack, runner.agent.route_cross_residual, coefficients[0])
        override_coefficient(stack, runner.agent.main_cross_residual, coefficients[1])
        for scene, archived in zip(SCENES, reference, strict=True):
            row = runner.episode(METHOD, scene).artifact_record(run_id)
            validate_rows([row], [scene], METHOD)
            validate_pair([row], [archived])
            write_line(stream, row)
            stream.flush()
            rows.append(row)
            counts = row["metrics"]
            print(f"{arm.name} scene={scene} completed={counts['completed']}/{counts['generated']}", flush=True)
    if state_digest(runner.agent.state_dict()) != actor_hash or screen.digest(checkpoint) != runner.checkpoint_hash:
        raise ValueError(f"Checkpoint or actor changed during {arm.name}")
    summary = screen.summarize(rows)
    screen.write_json(arm / "validation.json", {
        "status": "PASS", "evaluation_run_id": run_id, "main_to_route": coefficients[0],
        "route_to_main": coefficients[1], "scenes": SCENES, "new_episodes": len(rows),
        "optimizer_updates": 0, "actor_sha256": actor_hash, "episodes_sha256": screen.digest(path),
        "metrics": summary,
    })
    print(f"PASS {arm.name}: {summary['completed']} completed", flush=True)
    return rows


def paired_statistics(arms, historical):
    import numpy as np

    reference = arms[GRID[0]]
    generated = np.array([row["metrics"]["generated"] for row in reference])
    resamples = np.random.default_rng(20261123).integers(len(reference), size=(10000, len(reference)))
    completed = {arm_name(pair): np.array([row["metrics"]["completed"] for row in rows])
                 for pair, rows in arms.items()}
    completed.update({name: np.array([int(row["completed"]) for row in rows]) for name, rows in historical.items()})

    def contrast(diff):
        low, high = np.percentile(100 * diff[resamples].sum(axis=1) / generated[resamples].sum(axis=1), [2.5, 97.5])
        return {"completed_delta": int(diff.sum()), "completion_delta_pp": float(100 * diff.sum() / generated.sum()),
                "paired_scene_bootstrap_ci95_pp": [float(low), float(high)], "scene_wins": int((diff > 0).sum()),
                "scene_ties": int((diff == 0).sum()), "scene_losses": int((diff < 0).sum())}

    comparisons = []
    for coefficients in GRID:
        variant = arm_name(coefficients)
        references = list(HISTORICAL)
        if coefficients[1] != "0":
            references.insert(0, arm_name((coefficients[0], "0")))
        for baseline in references:
            comparisons.append({"variant": variant, "reference": baseline,
                                **contrast(completed[variant] - completed[baseline])})
    interaction = completed[arm_name(GRID[3])] - completed[arm_name(GRID[2])]
    interaction -= completed[arm_name(GRID[1])] - completed[arm_name(GRID[0])]
    return comparisons, contrast(interaction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    experiment = workspace / "logs" / EXPERIMENT
    runtime = experiment / "runtime"
    use_frozen_runtime(runtime)
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation.cfc_qmix_bifixed_eval import METHOD, SCENES, below
    from src.evaluation.development_bridge import read_rows, validate_rows

    prior = experiment / "reverse-coefficient-20261123"
    baseline_path = prior / "reverse-0/episodes.jsonl"
    historical_path = workspace / "logs/residual_bidirectional_scenes.csv"
    historical_receipt_path = workspace / "logs/residual_bidirectional_validation.json"
    manifest_path = runtime / "manifest.json"
    protocol = screen.read_json(prior / "protocol.json")
    prior_validation = screen.read_json(prior / "validation.json")
    baseline_validation = screen.read_json(baseline_path.with_name("validation.json"))
    historical_validation = screen.read_json(historical_receipt_path)
    manifest = screen.read_json(manifest_path)
    registered = manifest["stages"]["40000"]
    checkpoint = below(workspace, registered["checkpoint"])
    if (prior_validation["status"], baseline_validation["status"], historical_validation["status"],
            protocol["main_to_route"], baseline_validation["coefficient"], tuple(protocol["scenes"]),
            screen.digest(manifest_path), screen.digest(baseline_path), screen.digest(checkpoint)) != (
            "PASS", "PASS", "PASS", "0.10", "0", SCENES, protocol["runtime_manifest_sha256"],
            baseline_validation["episodes_sha256"], prior_validation["checkpoint_sha256"]):
        raise ValueError("The prior control or checkpoint failed preflight")
    for name in ("config", "env/environment", "evaluation/qmix_runner", "models/c_feature_qmix_bidirectional",
                 "models/c_feature_qmix_cross_residual"):
        relative = f"src/{name}.py"
        if screen.digest(runtime / relative) != manifest["files"][relative]:
            raise ValueError(f"Frozen runtime changed: {relative}")
    reference = read_rows(baseline_path)
    validate_rows(reference, SCENES, METHOD)
    immutable = (baseline_path, historical_path, historical_receipt_path, checkpoint)
    starting_hashes = {path: screen.digest(path) for path in immutable}
    with historical_path.open(encoding="utf-8", newline="") as stream:
        historical_rows = list(csv.DictReader(stream))
    metrics = {row["model"]: row for row in historical_validation["model_summary"]}
    historical = {name: [row for row in historical_rows if row["model"] == name] for name in HISTORICAL}
    for name, rows in historical.items():
        for row, paired in zip(rows, reference, strict=True):
            if (int(row["seed"]), row["external_trace_sha256"], int(row["generated"])) != (
                    paired["evaluation_seed"], paired["external_trace_sha256"], paired["metrics"]["generated"]):
                raise ValueError(f"Historical {name} scenes are not paired")
        for metric in ("generated", "completed", "expired", "truncated"):
            if sum(int(row[metric]) for row in rows) != metrics[name][metric]:
                raise ValueError(f"Historical {name} {metric} does not match its validation receipt")

    output = experiment / GRID_NAME
    dashboard = workspace / "dashboard_logs" / EXPERIMENT / GRID_NAME
    if output.exists() or dashboard.exists():
        raise FileExistsError("Grid output already exists")
    output.mkdir(parents=True)
    screen.write_json(output / "protocol.json", {
        "kind": "paired_frozen_development", "training_seed": 42, "checkpoint_steps": 40000,
        "training_config_hash": protocol["training_config_hash"], "actor_sha256": protocol["actor_sha256"],
        "checkpoint_sha256": protocol["checkpoint_sha256"], "runtime_manifest_sha256": screen.digest(manifest_path),
        "script_sha256": screen.digest(Path(__file__)), "scenes": SCENES, "reused_control": GRID[0],
        "new_arms": GRID[1:], "baseline_episodes_sha256": starting_hashes[baseline_path],
        "historical_models": HISTORICAL, "historical_csv_sha256": starting_hashes[historical_path],
        "frozen_decision_rule": "CPU float32 greedy", "bootstrap_unit": "paired_scene", "bootstrap_samples": 10000,
        "bootstrap_seed": 20261123,
    })
    print(f"PASS preflight: {len(reference)} reused control episodes, {output}", flush=True)
    arms = {GRID[0]: reference}
    with ProcessPoolExecutor(max_workers=len(GRID) - 1) as pool:
        work = {pair: pool.submit(evaluate_arm, runtime, checkpoint, protocol, output, pair, reference)
                for pair in GRID[1:]}
        for pair, result in work.items():
            arms[pair] = result.result()
    if any(screen.digest(path) != digest for path, digest in starting_hashes.items()):
        raise ValueError("An existing input artifact changed during evaluation")

    summary = [{"main_to_route": pair[0], "route_to_main": pair[1], "origin": "reused" if pair == GRID[0] else "new",
                **screen.summarize(rows)} for pair, rows in arms.items()]
    dashboard.mkdir(parents=True)
    screen.write_csv(dashboard / "model_summary.csv", summary)
    screen.write_csv(dashboard / "per_scene.csv", [
        {"main_to_route": pair[0], "route_to_main": pair[1], "scene": row["evaluation_seed"],
         "external_trace_sha256": row["external_trace_sha256"], **row["metrics"]}
        for pair, rows in arms.items() for row in rows
    ])
    comparisons, interaction = paired_statistics(arms, historical)
    screen.write_json(output / "validation.json", {
        "status": "PASS", "actual_evaluation_episodes": sum(len(arms[pair]) for pair in GRID[1:]),
        "reused_control_episodes": len(reference), "historical_reference_episodes": sum(map(len, historical.values())),
        "optimizer_updates": 0, "checkpoint_sha256": protocol["checkpoint_sha256"], "actor_sha256": protocol["actor_sha256"],
        "summary": summary, "paired_contrasts": comparisons, "interaction_difference_in_differences": interaction,
        "model_summary_sha256": screen.digest(dashboard / "model_summary.csv"),
        "per_scene_sha256": screen.digest(dashboard / "per_scene.csv"),
    })
    print(f"PASS: {output / 'validation.json'}", flush=True)


if __name__ == "__main__":
    main()
