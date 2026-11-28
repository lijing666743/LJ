"""Run the manually started B dual-GRU campaign and its frozen comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
PREFIX = LOGS / "b_shared_graph_dual_gru_seed42_40k_20261126"
PLAN = PREFIX.with_name(PREFIX.name + "_preflight.json")
CANDIDATE = "B 无门控共享图编码双 GRU"
REFERENCES = {"D-Shared", "D", "D-Fixed", "D-BiFixed", "C"}
BOOTSTRAP_SEED = 20261119
BOOTSTRAP_SAMPLES = 10_000


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output_path(suffix):
    return PREFIX.with_name(f"{PREFIX.name}_{suffix}")


def comparison_paths():
    return {key: output_path(name) for key, name in {
        "training": "training_validation.json", "raw": "evaluation_episodes.jsonl",
        "summary": "evaluation_model_summary.csv", "scenes": "evaluation_paired_scenes.csv",
        "contrasts": "evaluation_contrasts.csv", "evaluation": "evaluation_validation.json",
    }.items()}


def validated_plan():
    plan = json.loads(PLAN.read_bytes())
    if (plan["status"], plan["condition"], plan["seed"], plan["training_environment_steps"]) != (
        "PASS", "B", 42, 40_000,
    ):
        raise ValueError("Unexpected B training preflight")
    runtime = (ROOT / plan["runtime"]).resolve(strict=True)
    for relative, expected in plan["runtime_source_hashes_verified"].items():
        if digest(runtime / relative) != expected:
            raise ValueError(f"Archived training source changed: {relative}")
    profile = ROOT / plan["configuration_file"]
    if digest(profile) != plan["configuration_sha256"]:
        raise ValueError("Training profile changed after preflight")
    evaluation = plan["evaluation_plan"]
    if not evaluation["frozen"] or evaluation["exploration"] or evaluation["device"] != "cpu":
        raise ValueError("The evaluation must run frozen on the CPU")
    if evaluation["evaluation_seeds"] != list(range(2026103100, 2026103120)):
        raise ValueError("Unexpected B evaluation scenarios")
    matches = evaluation["matches"]
    if [row["seed"] for row in matches] != evaluation["evaluation_seeds"]:
        raise ValueError("Invalid scene-pairing ledger")
    references = evaluation["existing_same_scenario_references"]
    if {entry["model"] for entry in references} != REFERENCES or len(references) != len(REFERENCES):
        raise ValueError("The five registered B references are required")
    return plan, runtime, profile


def check_pair(row, match):
    if (row["evaluation_seed"], row["external_trace_sha256"], row["metrics"]["generated"]) != (
        match["seed"], match["external_trace_sha256"], match["generated"],
    ):
        raise ValueError(f"B evaluation did not match the archived trajectory for {match['seed']}")
    if row["episode_horizon"] != 500:
        raise ValueError("B evaluation did not complete a 500-slot episode")


def reference_episodes(evaluation):
    batches = {}
    for entry in evaluation["existing_same_scenario_references"]:
        raw = ROOT / entry["raw"]
        if digest(raw) != entry["raw_sha256"]:
            raise ValueError(f"Historical episodes changed for {entry['model']}")
        episodes = [json.loads(line) for line in raw.read_text(encoding="utf-8-sig").splitlines()]
        for row, match in zip(episodes, evaluation["matches"], strict=True):
            check_pair(row, match)
        if sum(row["metrics"]["completed"] for row in episodes) != entry["completed"]:
            raise ValueError(f"Historical completion count changed for {entry['model']}")
        batches[entry["model"]] = episodes
    return batches


def csv_text(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def contrasts(summary, by_model, seeds):
    import numpy as np

    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_SAMPLES, len(seeds)))
    generated = np.array([row["metrics"]["generated"] for row in by_model[CANDIDATE]])
    completed = np.array([row["metrics"]["completed"] for row in by_model[CANDIDATE]])
    candidate = summary[CANDIDATE]
    results = []
    for label, rows in by_model.items():
        if label == CANDIDATE:
            continue
        ref = summary[label]
        delta = completed - np.array([row["metrics"]["completed"] for row in rows])
        draws = 100 * delta[indices].sum(axis=1) / generated[indices].sum(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        results.append({
            "candidate": CANDIDATE, "reference": label, "completed_difference": int(delta.sum()),
            "completion_difference_pp": 100 * (candidate["completion_ratio"] - ref["completion_ratio"]),
            "ci95_low_pp": float(low), "ci95_high_pp": float(high),
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum()),
            "completed_delay_difference_ms": 1000 * (
                candidate["completed_task_weighted_e2e_delay_s"] - ref["completed_task_weighted_e2e_delay_s"]
            ) if candidate["completed"] and ref["completed"] else None,
            "energy_per_completion_difference_j": (
                candidate["energy_per_completed_task_j"] - ref["energy_per_completed_task_j"]
            ) if candidate["completed"] and ref["completed"] else None,
        })
    return results


def run_training(plan, runtime, profile):
    cmd = plan["manual_training_command"]
    executable = Path(cmd["executable"])
    arguments = ["-B", "-u", "-X", "utf8", str(runtime / "main.py"), "--config", str(profile)]
    if cmd["arguments"] != arguments or Path(cmd["working_directory"]) != ROOT:
        raise ValueError("Training command differs from the preflight")
    if any(Path(path).exists() for path in plan["checkpoints"]):
        raise FileExistsError("This B campaign already has a training checkpoint")
    stdout, stderr = (Path(plan[key]) for key in ("training_stdout", "training_stderr"))
    if stdout.exists() or stderr.exists():
        raise FileExistsError("This B campaign already has a training console log")
    with stdout.open("xb") as out, stderr.open("xb") as err:
        print(f"Starting B training. Progress: {stdout}", flush=True)
        subprocess.run([str(executable), *arguments], cwd=ROOT, stdout=out, stderr=err, check=True)


def evaluate(plan, cfg, references, result_paths):
    import torch
    from src.artifacts import atomic_write_text_group
    from src.config import load_run_config
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation.qmix_runner import QMIXEvaluationRunner, evaluation_fingerprints
    from src.models.qmix_continuation import state_digest
    from src.training.d_main_to_route_campaign import validate_stage

    artifacts = plan["artifact_paths"]
    checkpoint = Path(artifacts["final_checkpoint"])
    snapshot = load_run_config(artifacts["config_snapshot"])
    if snapshot.config_hash != plan["config_hash"]:
        raise ValueError("Training snapshot differs from the registered B profile")
    torch.set_num_threads(1)
    training = validate_stage(cfg, checkpoint, 40_000, None)
    if training["run_id"] != plan["run_id"] or training["optimizer_updates"] != 1249:
        raise ValueError("The candidate did not finish the expected 40k training run")
    print(f"B 40k training validated. Checkpoint: {checkpoint}", flush=True)

    eval_plan = plan["evaluation_plan"]
    seeds = eval_plan["evaluation_seeds"]
    eval_cfg = screen.target_config(snapshot, "B", seeds)
    eval_runner = QMIXEvaluationRunner(eval_cfg, checkpoint, device="cpu", expected_training_steps=40_000)
    if eval_runner.agent.training or any(p.requires_grad for p in eval_runner.agent.parameters()):
        raise ValueError("The checkpoint network is not frozen")
    before = state_digest(eval_runner.agent.state_dict())
    contract = screen.identity(screen.environment_contract(eval_cfg))
    episodes = []
    for match in eval_plan["matches"]:
        row = screen.run_episode(eval_runner, eval_cfg, CANDIDATE, "B", match["seed"], contract)
        check_pair(row, match)
        episodes.append(row)
        print(f"B frozen evaluation {match['seed']}: {row['metrics']['completed']}/{match['generated']}", flush=True)
    if (eval_runner.agent.training or before != state_digest(eval_runner.agent.state_dict())
            or eval_runner.checkpoint_hash != training["checkpoint_sha256"] or digest(checkpoint) != eval_runner.checkpoint_hash):
        raise ValueError("The frozen actor or source checkpoint changed")

    by_model = {CANDIDATE: episodes, **references}
    models = {model: screen.summarize(rows) for model, rows in by_model.items()}
    scenes = [{"model": model, "scene_seed": row["evaluation_seed"],
              "external_trace_sha256": row["external_trace_sha256"], **screen.record_metrics(row)}
              for model, rows in by_model.items() for row in rows]
    paired = contrasts(models, by_model, seeds)
    raw = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in episodes)
    proof = {
        "status": "PASS", "condition": "B", "training_seed": 42, "training_steps": 40_000,
        "source_run_id": plan["run_id"], "checkpoint_sha256": eval_runner.checkpoint_hash,
        "evaluation_seeds": seeds, "new_frozen_episodes": len(episodes),
        "reused_frozen_episodes": sum(map(len, references.values())),
        "network_updates": 0, "exploration": False, "actor_sha256": before,
        "evaluation_source_sha256": evaluation_fingerprints(),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "scope": "Single training seed and paired development scenarios",
        "summary": models, "contrasts": paired,
    }
    output = {
        "training": json.dumps(training, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "raw": raw,
        "summary": csv_text([{"model": model, **metrics} for model, metrics in models.items()]),
        "scenes": csv_text(scenes), "contrasts": csv_text(paired),
    }
    proof["files_sha256"] = {result_paths[key].name: hashlib.sha256(value.encode()).hexdigest()
                             for key, value in output.items()}
    output["evaluation"] = json.dumps(proof, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write_text_group(((result_paths[key], value) for key, value in output.items()),
                            group_name="B shared-graph dual-GRU comparison")
    print(f"B frozen comparison validated. Results: {result_paths['evaluation']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train-and-evaluate", "evaluate"))
    args = parser.parse_args()
    plan, runtime, profile = validated_plan()
    references = reference_episodes(plan["evaluation_plan"])
    sys.path.insert(0, str(runtime))
    from src.artifacts import preflight_formal_training_artifacts, require_artifact_targets_absent
    from src.config import load_run_config

    cfg = load_run_config(profile)
    if cfg.run_id != plan["run_id"] or cfg.artifact_paths() != plan["artifact_paths"]:
        raise ValueError("Resolved training identity or output paths changed")
    result_paths = comparison_paths()
    require_artifact_targets_absent(result_paths.values(), group_name="B shared-graph dual-GRU comparison")
    if args.action in ("check", "train-and-evaluate"):
        preflight_formal_training_artifacts(plan["artifact_paths"], resume=False, flat_output=True)
    if args.action == "check":
        print(f"Ready: {cfg.run_id}, {len(references)} validated references")
        return
    if args.action == "train-and-evaluate":
        run_training(plan, runtime, profile)
    evaluate(plan, cfg, references, result_paths)


if __name__ == "__main__":
    main()
