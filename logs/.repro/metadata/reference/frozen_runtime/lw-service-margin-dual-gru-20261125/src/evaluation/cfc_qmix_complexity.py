"""Run the approved 4-UAV CFC-QMIX frozen screening matrix."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
METHOD = "c_feature_credit_qmix"
MODEL_MODES = {
    "D-Shared": ("shared", "shared_single_v1"),
    "D": ("d", "dual_private_v1"),
    "D-Fixed": ("live", "dual_main_to_route_fixed_v1"),
}
BASE_ARRIVALS = (0.0467, 0.11, 0.02, 0.0633)
HIGH_ARRIVALS = [0.07005, 0.165, 0.03, 0.09495]
CONDITIONS = {
    "B": {},
    "L": {"arrival_probabilities": HIGH_ARRIVALS},
    "W": {"shadowing_correlation_distance_m": 10},
    "LW": {
        "arrival_probabilities": HIGH_ARRIVALS,
        "shadowing_correlation_distance_m": 10,
    },
}
SCREEN_SEEDS = tuple(range(2026112000, 2026112010))
ENGINEERING_SEEDS = tuple(range(2026111900, 2026111903))
COUNTS = ("generated", "completed", "expired", "truncated")
BORROWED_FIELDS = ("scenario_id", "environment", "action", "reward", "reproducibility")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def workspace_path(path):
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Path is outside the experiment workspace: {path}")
    return resolved


def load_plan(path):
    plan = read_json(path)
    expected = {
        "schema": "cfc_qmix_complexity_frozen_screen.v1",
        "method_id": METHOD,
        "training_seed": 42,
        "training_steps": 40000,
        "uav_count": 4,
        "episode_horizon": 500,
        "scenario_id": "remote_stress_v2",
        "bridge_seed": 2026103100,
        "screen_seeds": list(SCREEN_SEEDS),
        "engineering_seeds": list(ENGINEERING_SEEDS),
        "conditions": CONDITIONS,
    }
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Plan differs from the approved 4-UAV matrix")
    if set(plan["models"]) != set(MODEL_MODES):
        raise ValueError("The three approved models are required")
    for label, (runtime, mode) in MODEL_MODES.items():
        entry = plan["models"][label]
        if (entry["runtime"], entry["mode"]) != (runtime, mode):
            raise ValueError(f"Wrong source runtime or backbone for {label}")
        if workspace_path(entry["checkpoint"]).name != "final.pt":
            raise ValueError(f"Only the final checkpoint is permitted for {label}")
    return plan


def evaluation_config(source, seeds):
    return replace(
        source, mode="evaluation", launch_profile=None,
        evaluation=replace(source.evaluation, evaluation_seeds=tuple(seeds), update_network=False),
        training=replace(source.training, formal_rl_enabled=False),
    )


def target_config(base, condition, seeds):
    overrides = dict(CONDITIONS[condition])
    env = base.environment
    if (env.uav_count, env.episode_horizon, env.arrival_probabilities,
            env.shadowing_correlation_distance_m) != (4, 500, BASE_ARRIVALS, 50.0):
        raise ValueError("Source environment is not the registered B configuration")
    if "arrival_probabilities" in overrides:
        overrides["arrival_probabilities"] = tuple(overrides["arrival_probabilities"])
    target = evaluation_config(replace(base, environment=replace(env, **overrides)), seeds)
    target.validate()
    actual = {name for name, value in asdict(env).items()
              if asdict(target.environment)[name] != value}
    if actual != set(overrides):
        raise ValueError("Condition changed fields outside the registered overrides")
    return target


def environment_contract(config):
    return {
        name: asdict(value) if name != "scenario_id" else value
        for name in BORROWED_FIELDS
        for value in (getattr(config, name),)
    }


def record_metrics(row):
    metrics = row["metrics"]
    if any(type(metrics[key]) is not int or metrics[key] < 0 for key in COUNTS):
        raise ValueError("Invalid task counters")
    if metrics["generated"] != sum(metrics[k] for k in COUNTS[1:]):
        raise ValueError("Task conservation failed")
    for key in ("total_energy_j", "tx_energy_j", "cpu_energy_j"):
        if not math.isfinite(metrics[key]) or metrics[key] < 0:
            raise ValueError(f"Invalid energy metric: {key}")
    if not math.isclose(metrics["total_energy_j"], metrics["tx_energy_j"] + metrics["cpu_energy_j"],
                        rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Energy conservation failed")
    latency = metrics["completed_task_e2e_delay_s"]
    if metrics["completed"]:
        if latency is None or not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid completed-task latency")
    elif latency is not None:
        raise ValueError("Latency for zero completions must be null")
    return metrics


def reference_row(entry, seed):
    path = workspace_path(entry["reference"])
    if digest(path) != entry["reference_sha256"]:
        raise ValueError("Historical reference file changed")
    with path.open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream)
        match, = (row for row in rows if row["evaluation_seed"] == seed and row["method_id"] == METHOD)
    return match


def run_episode(runner, config, label, condition, seed, contract_hash):
    started = perf_counter()
    runner.config = config
    episode = runner.episode(METHOD, seed)
    if episode.episode_horizon != 500:
        raise ValueError("Episode did not cover the registered horizon")
    run_id = "complexity__" + identity({
        "checkpoint": runner.checkpoint_hash, "config": config.config_hash, "condition": condition,
    })[:16]
    row = episode.artifact_record(run_id)
    row.update(
        model=label, condition=condition, evaluation_config_hash=config.config_hash,
        environment_contract_sha256=contract_hash,
        arrival_trace_sha256=identity([slot["arrival"] for slot in episode.external_trace]),
        seconds=perf_counter() - started,
    )
    record_metrics(row)
    return row


def compare_bridge(row, reference):
    for key in ("evaluation_seed", "external_trace_sha256", "action_trace_sha256",
                "hidden_trace_sha256", "metrics"):
        if row.get(key) != reference.get(key):
            raise ValueError(f"Historical B bridge differs for {row['model']}: {key}")


def worker(plan_path, expected_plan_hash, label, phase, output, runtime):
    # Launch as a script so this process can import only the model's source runtime.
    if "src" in sys.modules or digest(plan_path) != expected_plan_hash:
        raise RuntimeError("The worker requires an isolated source and the pinned plan")
    sys.path.insert(0, str(runtime))
    import torch
    import src.config as config_module
    import src.evaluation.qmix_runner as runner_module
    import src.models.qmix_trainer as trainer_module
    from src.models.qmix_continuation import state_digest

    modules = (config_module, runner_module, trainer_module)
    imports = {module.__name__: Path(module.__file__).resolve() for module in modules}
    if any(not path.is_relative_to(runtime) for path in imports.values()):
        raise RuntimeError("Scientific imports escaped the source runtime")
    torch.set_num_threads(1)

    plan = load_plan(plan_path)
    entry = plan["models"][label]
    checkpoint = workspace_path(entry["checkpoint"])
    print(f"{phase} {label}: validating the source checkpoint", flush=True)
    if digest(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Unexpected checkpoint SHA-256 for {label}")
    source = config_module.load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
    # The archived original D has an implicit dual backbone.
    mode = getattr(source.training.qmix, "c_feature_backbone_mode", "dual_private_v1")
    if (source.config_hash != entry["config_hash"] or mode != entry["mode"]
            or source.method_id != METHOD or source.seed != 42 or source.scenario_id != "remote_stress_v2"):
        raise ValueError(f"Wrong checkpoint training identity for {label}")
    seeds = (plan["bridge_seed"],) if phase == "bridge" else SCREEN_SEEDS
    conditions = ("B",) if phase == "bridge" else tuple(CONDITIONS)
    baseline = target_config(source, "B", seeds)
    runner = runner_module.QMIXEvaluationRunner(
        baseline, checkpoint, device="cpu", expected_training_steps=40000,
    )
    if (runner.source_config_hash, runner.source_seed, runner.training_steps,
            getattr(runner, "backbone_mode", "dual_private_v1")) != (entry["config_hash"], 42, 40000, mode):
        raise ValueError(f"The checkpoint does not match its registered source snapshot: {label}")
    before = state_digest(runner.agent.state_dict())
    if runner.checkpoint_hash != entry["checkpoint_sha256"] or any(
        parameter.requires_grad or parameter.device.type != "cpu" or parameter.dtype != torch.float32
        for parameter in runner.agent.parameters()
    ):
        raise ValueError(f"Agent is not the registered frozen CPU float32 model: {label}")

    pinned_source = trainer_module.implementation_fingerprints()
    evaluation_source = runner_module.evaluation_fingerprints()
    contracts = {}
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "episodes.jsonl"
    reference = reference_row(entry, seeds[0]) if phase == "bridge" else None
    with (
        patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen worker cannot optimize")),
        patch.object(trainer_module.QMIXTrainer, "train", side_effect=AssertionError("Frozen worker cannot train")),
        raw.open("x", encoding="utf-8", newline="\n") as stream,
    ):
        for condition in conditions:
            target = target_config(source, condition, seeds)
            contracts[condition] = identity(environment_contract(target))
            for seed in seeds:
                row = run_episode(runner, target, label, condition, seed, contracts[condition])
                if reference is not None:
                    compare_bridge(row, reference)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                metrics = row["metrics"]
                print(f"{phase} {label} {condition} {seed} "
                      f"{metrics['completed']}/{metrics['generated']} {row['seconds']:.1f}s", flush=True)

    if (runner.agent.training or state_digest(runner.agent.state_dict()) != before
            or digest(checkpoint) != entry["checkpoint_sha256"]
            or trainer_module.implementation_fingerprints() != pinned_source
            or runner_module.evaluation_fingerprints() != evaluation_source):
        raise ValueError(f"Source, checkpoint or agent state changed: {label}")
    write_json(output / "validation.json", {
        "status": "PASS", "model": label, "phase": phase, "plan_sha256": expected_plan_hash,
        "device": "cpu", "dtype": "float32", "exploration": False,
        "training_calls": 0, "network_updates": 0,
        "checkpoint_sha256": runner.checkpoint_hash, "source_config_hash": runner.source_config_hash,
        "training_seed": runner.source_seed, "training_steps": runner.training_steps,
        "backbone_mode": mode, "agent_state_sha256": before,
        "actual_imports": {name: str(path) for name, path in imports.items()},
        "environment_contracts": contracts, "scientific_source_sha256": pinned_source,
        "evaluation_source_sha256": evaluation_source, "episodes_sha256": digest(raw),
        "episodes": len(conditions) * len(seeds),
    })


def lag_metrics(values, lag):
    import numpy as np

    centered = values - np.mean(values, axis=0)
    a, b = centered[:-lag].ravel(), centered[lag:].ravel()
    return {
        "autocorrelation": float(np.corrcoef(a, b)[0, 1]),
        "rms_difference_db": float(np.sqrt(np.mean((values[lag:] - values[:-lag]) ** 2))),
    }


def diagnose(plan, output):
    import numpy as np
    from src.config import load_run_config
    from src.env.environment import U2UMECEnvironment

    snapshot = workspace_path(plan["models"]["D-Fixed"]["checkpoint"]).parents[1] / "config_snapshot.yaml"
    source = load_run_config(snapshot)
    if source.config_hash != plan["models"]["D-Fixed"]["config_hash"]:
        raise ValueError("Engineering baseline configuration does not match D-Fixed")
    off_diagonal = ~np.eye(4, dtype=bool)
    rows = {}
    for seed in ENGINEERING_SEEDS:
        for condition in CONDITIONS:
            config = replace(target_config(source, condition, ENGINEERING_SEEDS), seed=seed)
            env = U2UMECEnvironment(config)
            env.reset()
            arrivals, shadows, gains, mobility = [], [], [], []
            for _ in range(config.environment.episode_horizon):
                channel = env.channel
                shadows.append(channel.shadowing_db[off_diagonal])
                gains.append(10 * np.log10(np.mean(np.abs(channel.channel[off_diagonal]) ** 2, axis=-1)))
                mobility.append(env.mobility.positions_m.tolist())
                step = env.step(env.canonical_proposals())
                arrivals.append(step.info["arrival"])
            env.assert_invariants()
            rows[condition, seed] = {
                "condition": condition, "seed": seed,
                "generated": env.metrics.snapshot()["generated_task_count"],
                "arrival_sha256": identity(arrivals), "mobility_sha256": identity(mobility),
                "shadowing": {str(lag): lag_metrics(np.stack(shadows), lag) for lag in (10, 50)},
                "ru_mean_power_gain": {str(lag): lag_metrics(np.stack(gains), lag) for lag in (10, 50)},
            }
        for base, altered in (("B", "W"), ("L", "LW")):
            b, w = rows[base, seed], rows[altered, seed]
            if (b["arrival_sha256"], b["mobility_sha256"]) != (w["arrival_sha256"], w["mobility_sha256"]):
                raise ValueError("Wireless stress changed task draws or mobility")
            if any(w["shadowing"][lag]["rms_difference_db"] <= b["shadowing"][lag]["rms_difference_db"]
                   for lag in ("10", "50")):
                raise ValueError("Engineering trace does not show increased shadowing variation")
        if rows["L", seed]["generated"] < rows["B", seed]["generated"]:
            raise ValueError("Load stress unexpectedly reduced task arrivals")
    write_json(output, {"status": "PASS", "engineering_only": True, "rows": list(rows.values())})


def validate_pairing(rows, conditions, seeds):
    by_key = {(row["condition"], row["model"], row["evaluation_seed"]): row for row in rows}
    required = {(condition, model, seed) for condition in conditions for model in MODEL_MODES for seed in seeds}
    if len(by_key) != len(rows) or set(by_key) != required:
        raise ValueError("Evaluation matrix has missing, repeated, or unexpected rows")
    pairs = []
    for condition in conditions:
        for seed in seeds:
            group = [by_key[condition, model, seed] for model in MODEL_MODES]
            fields = ("external_trace_sha256", "arrival_trace_sha256", "environment_contract_sha256")
            if any(len({row[field] for row in group}) != 1 for field in fields):
                raise ValueError(f"Unpaired external traces: {condition}/{seed}")
            generated = {record_metrics(row)["generated"] for row in group}
            if len(generated) != 1:
                raise ValueError(f"Unpaired task counts: {condition}/{seed}")
            pairs.append({
                "condition": condition, "scene": seed, "models": len(group),
                "generated": generated.pop(), **{key: group[0][key] for key in fields},
            })
    if set(conditions) == set(CONDITIONS):
        for seed in seeds:
            for base, wireless in (("B", "W"), ("L", "LW")):
                ref, stressed = (by_key[c, "D-Shared", seed] for c in (base, wireless))
                if ref["arrival_trace_sha256"] != stressed["arrival_trace_sha256"]:
                    raise ValueError(f"Wireless stress changed task draws at {seed}")
    return by_key, pairs


def summarize(rows):
    metrics = [record_metrics(row) for row in rows]
    counts = {key: sum(row[key] for row in metrics) for key in COUNTS}
    complete, generated = counts["completed"], counts["generated"]
    energy = math.fsum(row["total_energy_j"] for row in metrics)
    delay = math.fsum((row["completed_task_e2e_delay_s"] or 0) * row["completed"] for row in metrics)
    return {
        **counts, "completion_ratio": complete / generated if generated else None,
        "energy_per_completed_task_j": energy / complete if complete else None,
        "completed_task_weighted_e2e_delay_s": delay / complete if complete else None,
        "expiration_ratio": counts["expired"] / generated if generated else None,
        "truncation_ratio": counts["truncated"] / generated if generated else None,
        "total_energy_j": energy,
    }


def completion_contrasts(by_key, seeds):
    import numpy as np

    # Resample the same scene indices for each model and condition.
    bootstrap = np.random.default_rng(20261119).integers(len(seeds), size=(10000, len(seeds)))
    totals = {}
    for condition in CONDITIONS:
        for model in MODEL_MODES:
            metrics = [by_key[condition, model, seed]["metrics"] for seed in seeds]
            complete = np.array([record["completed"] for record in metrics])
            generated = np.array([record["generated"] for record in metrics])
            totals[condition, model] = (
                complete.sum() / generated.sum(),
                complete[bootstrap].sum(axis=1) / generated[bootstrap].sum(axis=1),
            )

    def result(comparison, condition, statistic, point, samples):
        low, high = np.quantile(samples, [0.025, 0.975])
        return {
            "comparison": comparison, "condition": condition, "statistic": statistic,
            "percentage_points": 100 * float(point), "ci95_low_pp": 100 * float(low),
            "ci95_high_pp": 100 * float(high),
        }

    rows = []
    for lhs, rhs in (("D", "D-Shared"), ("D-Fixed", "D-Shared"), ("D-Fixed", "D")):
        comparison = f"{lhs} minus {rhs}"
        base_point = totals["B", lhs][0] - totals["B", rhs][0]
        base_samples = totals["B", lhs][1] - totals["B", rhs][1]
        for condition in CONDITIONS:
            point = totals[condition, lhs][0] - totals[condition, rhs][0]
            samples = totals[condition, lhs][1] - totals[condition, rhs][1]
            rows.append(result(comparison, condition, "gap", point, samples))
            if condition != "B":
                rows.append(result(comparison, condition, "change_from_B",
                                   point - base_point, samples - base_samples))
    return rows

def source_runtimes():
    from src.frozen_runtime import verify_frozen_runtime as verify_d
    from src.frozen_d_shared_runtime import verify_frozen_runtime as verify_shared

    runtimes = {"shared": verify_shared(ROOT), "d": verify_d(ROOT), "live": ROOT}
    environment_files = {path.name: digest(path) for path in (ROOT / "src/env").glob("*.py")}
    for label, runtime in runtimes.items():
        actual = {path.name: digest(path) for path in (runtime / "src/env").glob("*.py")}
        if environment_files != actual:
            raise ValueError(f"Environment implementation differs in {label}")
    return runtimes, environment_files


def verified_workers(plan, plan_path, runtimes, output, phase):
    plan_hash = digest(plan_path)
    rows, receipts = [], {}
    for label, entry in plan["models"].items():
        dest = output / label
        child = [
            sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
            "--worker", label, "--plan", str(plan_path), "--plan-hash", plan_hash,
            "--phase", phase, "--output", str(dest), "--runtime", str(runtimes[entry["runtime"]]),
        ]
        subprocess.run(child, cwd=ROOT, check=True)
        receipt = read_json(dest / "validation.json")
        raw = dest / "episodes.jsonl"
        if ((receipt["status"], receipt["model"], receipt["phase"], receipt["training_calls"],
                receipt["network_updates"], receipt["plan_sha256"], receipt["checkpoint_sha256"])
                != ("PASS", label, phase, 0, 0, plan_hash, entry["checkpoint_sha256"])
                or receipt["episodes_sha256"] != digest(raw)):
            raise ValueError(f"Invalid worker receipt: {label}")
        with raw.open(encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream)
        receipts[label] = digest(dest / "validation.json")
    return rows, receipts


def preflight(plan, plan_path, runtimes, env_hashes, batch):
    target = batch / "preflight"
    target.mkdir(parents=True, exist_ok=False)
    rows, receipts = verified_workers(plan, plan_path, runtimes, target, "bridge")
    _, pairing = validate_pairing(rows, ("B",), (plan["bridge_seed"],))
    print("Historical B bridge passed for all three models", flush=True)
    diagnostic = target / "environment_diagnostics.json"
    diagnose(plan, diagnostic)
    write_json(target / "validation.json", {
        "status": "PASS", "plan_sha256": digest(plan_path),
        "entrypoint_sha256": digest(Path(__file__)), "environment_source_sha256": env_hashes,
        "bridge_episodes": len(rows), "engineering_scenarios": 12, "formal_screen_episodes": 0,
        "training_calls": 0, "network_updates": 0, "worker_receipts": receipts,
        "baseline_pairing": pairing, "diagnostics_sha256": digest(diagnostic),
    })
    print(f"Engineering diagnostics passed: {diagnostic}", flush=True)


def screen(plan, plan_path, runtimes, env_hashes, batch, dashboard):
    preflight_dir = batch / "preflight"
    receipt_path = preflight_dir / "validation.json"
    receipt = read_json(receipt_path)
    if (receipt["status"] != "PASS" or receipt["plan_sha256"] != digest(plan_path)
            or receipt["entrypoint_sha256"] != digest(Path(__file__))
            or receipt["environment_source_sha256"] != env_hashes
            or receipt["diagnostics_sha256"] != digest(preflight_dir / "environment_diagnostics.json")
            or any(expected != digest(preflight_dir / label / "validation.json")
                   for label, expected in receipt["worker_receipts"].items())):
        raise ValueError("Preflight approval evidence differs from this run")
    output = batch / "screen"
    if dashboard.exists():
        raise FileExistsError(f"Dashboard path already exists: {dashboard}")
    output.mkdir(exist_ok=False)
    rows, workers = verified_workers(plan, plan_path, runtimes, output, "screen")
    by_key, pairs = validate_pairing(rows, tuple(CONDITIONS), SCREEN_SEEDS)

    summaries = []
    for condition in CONDITIONS:
        for label in MODEL_MODES:
            group = [by_key[condition, label, seed] for seed in SCREEN_SEEDS]
            summaries.append({"condition": condition, "model": label, **summarize(group)})
    contrasts = completion_contrasts(by_key, SCREEN_SEEDS)
    dashboard.mkdir(parents=True, exist_ok=False)
    artifacts = {
        dashboard / "model_summary.csv": summaries,
        dashboard / "per_scene.csv": [{
            "condition": row["condition"], "model": row["model"], "scene": row["evaluation_seed"],
            "external_trace_sha256": row["external_trace_sha256"], **row["metrics"],
        } for row in rows],
        dashboard / "completion_contrasts.csv": contrasts,
        dashboard / "paired_scenarios.csv": pairs,
    }
    for path, records in artifacts.items():
        write_csv(path, records)
    write_json(output / "validation.json", {
        "status": "PASS", "plan_sha256": digest(plan_path),
        "preflight_sha256": digest(receipt_path), "worker_receipts": workers,
        "formal_screen_episodes": len(rows), "paired_scene_conditions": len(pairs),
        "network_updates": 0, "training_calls": 0, "training_steps": 0,
        "conditions": CONDITIONS, "screen_seeds": SCREEN_SEEDS, "model_summary": summaries,
        "completion_contrasts": contrasts, "bootstrap_scene_resamples": 10000,
        "dashboard_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in artifacts},
    })
    print(f"PASS: {len(rows)} frozen episodes, {len(pairs)} paired scene-conditions; {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--batch-id")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--preflight-only", action="store_true")
    modes.add_argument("--worker", choices=MODEL_MODES, help=argparse.SUPPRESS)
    parser.add_argument("--plan-hash", help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("bridge", "screen"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--runtime", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    path = workspace_path(args.plan)
    if args.worker:
        worker(path, args.plan_hash, args.worker, args.phase,
               workspace_path(args.output), workspace_path(args.runtime))
        return
    if not args.batch_id or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.batch_id):
        parser.error("--batch-id must be a lowercase name of at most 48 characters")

    plan = load_plan(path)
    runtimes, env_hashes = source_runtimes()
    batch = ROOT / "logs/complexity/cfc-qmix" / args.batch_id
    dashboard = ROOT / "dashboard_logs/complexity/cfc-qmix" / args.batch_id
    if args.check_only:
        for entry in plan["models"].values():
            if digest(workspace_path(entry["checkpoint"])) != entry["checkpoint_sha256"]:
                raise ValueError("Checkpoint SHA-256 differs from the approved plan")
            reference_row(entry, plan["bridge_seed"])
        print(f"PASS: pinned sources and checkpoints; plan sha256 {digest(path)}", flush=True)
    elif args.preflight_only:
        preflight(plan, path, runtimes, env_hashes, batch)
    else:
        screen(plan, path, runtimes, env_hashes, batch, dashboard)


if __name__ == "__main__":
    main()
