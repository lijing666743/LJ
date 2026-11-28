"""Compare half-strength physical-relation projection in two frozen seed42 actors."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import replace
import math
from pathlib import Path
import sys
from unittest.mock import patch

from bifixed_reverse_diagnostic import write_line
from dfixed_coefficient_screen import digest, read_json


ROOT = Path(__file__).resolve().parents[2]
STEM = Path("ablations/physical-relation-projection/20261123")
SCENES = tuple(range(2026103100, 2026103120))
METHOD = "c_feature_credit_qmix"
SCALE = 0.5
COUNTS = ("generated", "completed", "expired", "truncated")
INVARIANTS = ("generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
              "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")


def read_rows(path):
    import json

    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        write_line(stream, record)


def csv_report(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    metrics = [row["metrics"] for row in rows]
    counts = {key: sum(row[key] for row in metrics) for key in COUNTS}
    delay = math.fsum((row["completed_task_e2e_delay_s"] or 0) * row["completed"] for row in metrics)
    energy = math.fsum(row["total_energy_j"] for row in metrics)
    return {**counts, "completion_ratio": counts["completed"] / counts["generated"],
            "completed_task_weighted_e2e_delay_s": delay / counts["completed"], "total_energy_j": energy}


def verify_pair(row, reference):
    if (row["evaluation_seed"], row["method_id"], row["episode_horizon"], row["external_trace_sha256"]) != (
            reference["evaluation_seed"], METHOD, 500, reference["external_trace_sha256"]):
        raise ValueError("The episode does not match its paired external trajectory")
    metrics = row["metrics"]
    if (metrics["generated"] != reference["metrics"]["generated"] or
            metrics["generated"] != sum(metrics[key] for key in COUNTS[1:])):
        raise ValueError("Paired generation or task conservation failed")
    if (any(row["invariants"].get(key) is not True for key in INVARIANTS) or len(row["hidden_trace_sha256"]) != 501 or
            not math.isclose(metrics["total_energy_j"], metrics["tx_energy_j"] + metrics["cpu_energy_j"], abs_tol=1e-9)):
        raise ValueError("Invalid frozen evaluation episode")


def transition(source, target):
    if source >= 3 and target >= 3:
        return "remote_to_other_remote"
    kinds = ("idle", "local", "defer")
    first = kinds[source] if source < 3 else "remote"
    second = kinds[target] if target < 3 else "remote"
    return f"{first}_to_{second}"


def evaluate(model, item, runtime, expected_eval_config, baseline_dir, references, output, expected_actor):
    sys.path.insert(0, str(runtime))
    import torch
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    torch.set_num_threads(1)
    checkpoint = ROOT / item["checkpoint"]
    source = load_run_config(ROOT / item["snapshot"])
    config = replace(source, mode="evaluation", launch_profile=None,
                     evaluation=replace(source.evaluation, evaluation_seeds=SCENES, update_network=False),
                     training=replace(source.training, formal_rl_enabled=False),
                     output=replace(source.output, logs_dir=str(baseline_dir)))
    if config.config_hash != expected_eval_config:
        raise ValueError(f"Evaluation configuration changed from the archived {model} run")
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40000)
    actor_hash = state_digest(runner.agent.state_dict())
    if (runner.source_seed, runner.source_config_hash, runner.checkpoint_hash) != (42, item["config_hash"], item["checkpoint_sha256"]):
        raise ValueError("Loaded actor does not match the accepted budget-end checkpoint")
    if expected_actor is not None and actor_hash != expected_actor:
        raise ValueError("Loaded D-Shared actor differs from its accepted evaluation")
    if runner.agent.training or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                                    for p in runner.agent.parameters()):
        raise ValueError("Expected frozen CPU float32 inference")

    arm = output / model
    arm.mkdir()
    evaluation_id = f"{runner.run_id}__physical-relation-projection-0.50"
    projection = runner.agent.backbone.route_decoder.physical_projection
    original_projection = projection.forward
    original_route_logits = runner.agent.backbone.route_logits
    original_environment = qmix_runner.U2UMECEnvironment
    current_scale = SCALE

    def scaled_projection(*args, **kwargs):
        return original_projection(*args, **kwargs) * current_scale

    def observe_route_logits(*args, **kwargs):
        nonlocal current_scale
        candidate = original_route_logits(*args, **kwargs)
        legal = kwargs["route_action_mask"]
        eligible = legal.sum(dim=-1) > 1
        if bool(eligible.any()):
            current_scale = 1.0
            try:
                control = original_route_logits(*args, **kwargs)
            finally:
                current_scale = SCALE
            before = control.masked_fill(~legal, -torch.inf).argmax(-1)[eligible]
            after = candidate.masked_fill(~legal, -torch.inf).argmax(-1)[eligible]
            counts["multi_option_slots"] += before.numel()
            different = before != after
            counts["changed_slots"] += int(different.sum())
            counts.update(transition(a, b) for a, b in zip(before[different].tolist(), after[different].tolist(), strict=True))
        return candidate

    def observe_environment(*args, **kwargs):
        environment = original_environment(*args, **kwargs)
        captured.append(environment)
        return environment

    episodes, total_flips, assigned_routes = [], Counter(), Counter()
    with ExitStack() as stack:
        stream = stack.enter_context((arm / "episodes.jsonl").open("x", encoding="utf-8"))
        behavior = stack.enter_context((arm / "route_sensitivity.jsonl").open("x", encoding="utf-8"))
        stack.enter_context(patch.object(torch.optim.Adam, "step", side_effect=AssertionError("No optimization")))
        stack.enter_context(patch.object(QMIXTrainer, "train", side_effect=AssertionError("No training")))
        stack.enter_context(patch.object(qmix_runner, "U2UMECEnvironment", observe_environment))
        stack.enter_context(patch.object(projection, "forward", scaled_projection))
        stack.enter_context(patch.object(runner.agent.backbone, "route_logits", observe_route_logits))
        for scene, baseline in zip(SCENES, references, strict=True):
            counts, captured = Counter(), []
            row = runner.episode(METHOD, scene).artifact_record(evaluation_id)
            verify_pair(row, baseline)
            environment, = captured
            routes = Counter()
            for task in environment.lifecycle.tasks.values():
                route = "unbound" if task.destination is None else "local" if task.destination == task.source_uav else "remote"
                routes[route] += 1
            if (sum(routes.values()) != row["metrics"]["generated"]
                    or sum(value for key, value in counts.items() if "_to_" in key) != counts["changed_slots"]):
                raise ValueError("Route telemetry counts did not reconcile")
            total_flips.update(counts)
            assigned_routes.update(routes)
            write_line(stream, row)
            write_line(behavior, {"scene": scene, "same_input_route_changes": dict(counts),
                                  "executed_task_destinations": dict(routes)})
            stream.flush()
            behavior.flush()
            episodes.append(row)
            metrics = row["metrics"]
            print(f"{model} half projection scene={scene} {metrics['completed']}/{metrics['generated']}", flush=True)
    if state_digest(runner.agent.state_dict()) != actor_hash:
        raise ValueError(f"Frozen actor weights changed for {model}")
    save(arm / "validation.json", {"status": "PASS", "episodes": len(episodes), "projection_scale": SCALE,
                                  "actor_sha256": actor_hash, "optimizer_updates": 0,
                                  "same_input_route_changes": dict(total_flips), "executed_task_destinations": dict(assigned_routes),
                                  "episodes_sha256": digest(arm / "episodes.jsonl"),
                                  "route_sensitivity_sha256": digest(arm / "route_sensitivity.jsonl"), "summary": summary(episodes)})
    return episodes


def contrasts(baselines, results):
    import numpy as np

    lengths = np.array([row["metrics"]["generated"] for row in baselines["D-Fixed"]])
    draw = np.random.default_rng(20261123).integers(len(SCENES), size=(10000, len(SCENES)))

    def complete(rows):
        return np.array([row["metrics"]["completed"] for row in rows])

    def interval(label, difference):
        low, high = np.percentile(100 * difference[draw].sum(axis=1) / lengths[draw].sum(axis=1), [2.5, 97.5])
        return {"contrast": label, "completed_delta": int(difference.sum()),
                "completion_delta_pp": float(100 * difference.sum() / lengths.sum()),
                "paired_scene_bootstrap_ci95_pp": [float(low), float(high)], "wins": int((difference > 0).sum()),
                "ties": int((difference == 0).sum()), "losses": int((difference < 0).sum())}

    fixed = complete(results["D-Fixed"]) - complete(baselines["D-Fixed"])
    shared = complete(results["D-Shared"]) - complete(baselines["D-Shared"])
    return [interval("D-Fixed: 0.50 minus 1.00", fixed), interval("D-Shared: 0.50 minus 1.00", shared),
            interval("change in D-Fixed minus D-Shared gap", fixed - shared),
            interval("D-Fixed 0.50 minus D-Shared 0.50", complete(results["D-Fixed"]) - complete(results["D-Shared"]))]


def main():
    logs = ROOT / "logs"
    index = read_json(logs / "experiment_batches.json")["runs"]
    items = {"D-Fixed": index["d_fixed_seed42"], "D-Shared": index["d_shared_seed42"]}
    fixed_receipt = read_json(logs / "residual_unidirectional_validation.json")
    fixed_source = fixed_receipt["sources"]["D-Fixed"]
    fixed_path = Path(fixed_source["episodes_path"])
    fixed_manifest = read_json(fixed_path.with_name("evaluation_manifest.json"))
    shared_directory = logs / "credit_evidence/20261031/independent_validation/responsibility42"
    shared_path = shared_directory / "episodes.jsonl"
    shared_manifest = read_json(shared_directory / "manifest.json")
    shared_receipt = read_json(shared_directory / "validation.json")
    shared_runtime = logs / ".repro/metadata/reference/frozen_runtime/d_shared40k_20261024"
    sources = {"D-Fixed": fixed_path, "D-Shared": shared_path}
    archived_hashes = {"D-Fixed": fixed_source["episodes_sha256"],
                       "D-Shared": shared_receipt["artifacts_sha256"][str(shared_path)]}
    for model, path in sources.items():
        if digest(path) != archived_hashes[model] or digest(ROOT / items[model]["checkpoint"]) != items[model]["checkpoint_sha256"]:
            raise ValueError(f"Archive identity differs for {model}")
    if fixed_receipt["status"] != "PASS" or shared_receipt["status"] != "PASS":
        raise ValueError("Expected accepted historical references")
    for name, expected in fixed_manifest["evaluation_source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"D-Fixed evaluation source changed: {name}")
    shared_runtime_manifest = shared_runtime / "manifest.json"
    if digest(shared_runtime_manifest) != shared_manifest["job"]["runtime_manifest_sha256"]:
        raise ValueError("D-Shared's archived runtime manifest differs")
    for name, expected in read_json(shared_runtime_manifest)["files"].items():
        if digest(shared_runtime / name) != expected:
            raise ValueError(f"D-Shared frozen runtime changed: {name}")

    references = {model: read_rows(path) for model, path in sources.items()}
    for model, expected in (("D-Fixed", 1765), ("D-Shared", 1784)):
        if [row["evaluation_seed"] for row in references[model]] != list(SCENES) or summary(references[model])["completed"] != expected:
            raise ValueError(f"Historical {model} summary differs")
    for fixed, shared in zip(references["D-Fixed"], references["D-Shared"], strict=True):
        verify_pair(fixed, shared)
    output, dashboard = logs / STEM, ROOT / "dashboard_logs" / STEM
    if output.exists() or dashboard.exists():
        raise FileExistsError("Physical-projection screen output already exists")
    output.mkdir(parents=True)
    save(output / "protocol.json", {"training_seed": 42, "checkpoint_steps": 40000, "projection_scale": SCALE,
                                   "scenes": SCENES, "script_sha256": digest(Path(__file__)),
                                   "baseline_episodes_sha256": archived_hashes,
                                   "checkpoint_sha256": {model: item["checkpoint_sha256"] for model, item in items.items()},
                                   "decision_rule": "greedy CPU float32", "bootstrap_unit": "paired_scene",
                                   "route_probe": "same observation, legal actions and recurrent features; only the 0.50 decision is executed"})
    print("PASS preflight: exact evaluated source runtimes, checkpoints and 40 reused reference episodes.", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        fixed = pool.submit(evaluate, "D-Fixed", items["D-Fixed"], ROOT, fixed_manifest["config_hash"],
                            fixed_path.parents[1], references["D-Fixed"], output, None)
        shared = pool.submit(evaluate, "D-Shared", items["D-Shared"], shared_runtime,
                             shared_manifest["evaluation_config_hash"], shared_directory, references["D-Shared"], output,
                             shared_manifest["agent_state_sha256_before_and_after"])
        results = {"D-Fixed": fixed.result(), "D-Shared": shared.result()}
    for model, path in sources.items():
        if digest(path) != archived_hashes[model] or digest(ROOT / items[model]["checkpoint"]) != items[model]["checkpoint_sha256"]:
            raise ValueError(f"Archived inputs changed during {model} screen")
    groups = {"1.00": references, "0.50": results}
    summaries = [{"model": model, "physical_scale": scale, **summary(rows)}
                 for scale, models in groups.items() for model, rows in models.items()]
    dashboard.mkdir(parents=True)
    csv_report(dashboard / "model_summary.csv", summaries)
    csv_report(dashboard / "per_scene.csv", [
        {"model": model, "physical_scale": scale, "scene": row["evaluation_seed"],
         "external_trace_sha256": row["external_trace_sha256"], **row["metrics"]}
        for scale, models in groups.items() for model, rows in models.items() for row in rows
    ])
    save(output / "validation.json", {"status": "PASS", "optimizer_updates": 0,
                                     "new_episodes": sum(map(len, results.values())),
                                     "reused_episode_count": sum(map(len, references.values())),
                                     "summaries": summaries, "paired_contrasts": contrasts(references, results),
                                     "arm_validation_sha256": {model: digest(output / model / "validation.json") for model in items},
                                     "model_summary_sha256": digest(dashboard / "model_summary.csv"),
                                     "per_scene_sha256": digest(dashboard / "per_scene.csv")})
    print(f"PASS: {output / 'validation.json'}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
