"""Validate the isolated BiFixed checkpoints and compare paired development episodes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from . import cfc_qmix_complexity as screen
from .development_bridge import read_rows, validate_pair, validate_rows
from ..models.c_feature_qmix_bidirectional import BIDIRECTIONAL_MODE
from ..training.cfc_qmix_bifixed import EXPERIMENT, STAGES, output_stem


METHOD = "c_feature_credit_qmix"
SCENES = tuple(range(2026103100, 2026103120))


def below(workspace, path):
    resolved = (workspace / path).resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError(f"Artifact path escapes project: {path}")
    return resolved


def checkpoint_receipt(workspace, runtime, steps):
    from ..config import load_run_config
    from ..training.d_main_to_route_campaign import validate_stage

    plan = screen.read_json(runtime / "manifest.json")
    stage = plan["stages"][str(steps)]
    checkpoint = below(workspace, stage["checkpoint"])
    config = load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
    if config.config_hash != stage["config_hash"] or config.training.qmix.c_feature_backbone_mode != BIDIRECTIONAL_MODE:
        raise ValueError("Stage snapshot differs from the registered BiFixed configuration")
    prior = None
    if steps != STAGES[0]:
        previous_steps = STAGES[STAGES.index(steps) - 1]
        prior = screen.read_json(workspace / "logs" / output_stem(previous_steps) / "validation.json")
        if prior["status"] != "PASS":
            raise ValueError("Preceding stage was not accepted")
    os.chdir(workspace)
    receipt = validate_stage(config, checkpoint, steps, prior)
    screen.write_json(workspace / "logs" / output_stem(steps) / "validation.json", receipt)
    print(f"D-BiFixed {steps}: PASS", flush=True)


def archived_references(workspace):
    path = workspace / "experiments/complexity/cfc-qmix/frozen-screen-v1.json"
    plan = screen.read_json(path)
    reference = {}
    for label in ("D-Shared", "D", "D-Fixed"):
        model = plan["models"][label]
        records = below(workspace, model["reference"])
        if screen.digest(records) != model["reference_sha256"]:
            raise ValueError(f"Archived development evidence differs: {label}")
        reference[label] = read_rows(records)
        validate_rows(reference[label], SCENES, METHOD)
    for label in ("D", "D-Fixed"):
        validate_pair(reference[label], reference["D-Shared"])
    return reference


def evaluate(workspace, runtime):
    import torch
    from ..config import load_run_config
    from ..models.qmix_continuation import state_digest
    from ..models.qmix_trainer import QMIXTrainer
    from .qmix_runner import QMIXEvaluationRunner

    torch.set_num_threads(1)
    established = archived_references(workspace)
    final = screen.read_json(workspace / "logs" / output_stem(40000) / "validation.json")
    plan = screen.read_json(runtime / "manifest.json")
    registered = plan["stages"]["40000"]
    checkpoint = below(workspace, registered["checkpoint"])
    if ((final["status"], final["seed"], final["factual_steps"], final["optimizer_updates"],
         final["config_hash"], below(workspace, final["checkpoint_path"]))
            != ("PASS", 42, 40000, 1249, registered["config_hash"], checkpoint)
            or screen.digest(checkpoint) != final["checkpoint_sha256"] or tuple(plan["evaluation_scenes"]) != SCENES):
        raise ValueError("The budget-end BiFixed checkpoint was not accepted")
    source = load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
    config = screen.evaluation_config(source, SCENES)
    runner = QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40000)
    if (runner.source_seed, runner.backbone_mode, runner.source_config_hash, runner.checkpoint_hash) != (
        42, BIDIRECTIONAL_MODE, final["config_hash"], final["checkpoint_sha256"],
    ):
        raise ValueError("Evaluation loaded the wrong BiFixed model")
    if any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
           for p in runner.agent.parameters()):
        raise ValueError("Evaluation agent is outside the CPU float32 freeze contract")
    before = state_digest(runner.agent.state_dict())
    output = workspace / EXPERIMENT / "development20"
    dashboard = workspace / "dashboard_logs" / EXPERIMENT.relative_to("logs") / "development20"
    if dashboard.exists():
        raise FileExistsError(dashboard)
    output.mkdir(exist_ok=False)
    raw = output / "episodes.jsonl"
    rows = []
    with (
        raw.open("x", encoding="utf-8", newline="\n") as stream,
        patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
        patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
    ):
        for seed in SCENES:
            episode = runner.episode(METHOD, seed)
            row = episode.artifact_record(runner.run_id)
            screen.record_metrics(row)
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"D-BiFixed {seed}: {row['metrics']['completed']}/{row['metrics']['generated']}", flush=True)
    if (runner.agent.training or state_digest(runner.agent.state_dict()) != before
            or screen.digest(checkpoint) != final["checkpoint_sha256"]):
        raise ValueError("BiFixed checkpoint or frozen policy changed")
    validate_rows(rows, SCENES, METHOD)
    validate_pair(rows, established["D-Shared"])
    metrics = [
        {"model": model, "training_seed": 42, "scene_count": len(SCENES), **screen.summarize(records)}
        for model, records in {**established, "D-BiFixed": rows}.items()
    ]
    rate = {row["model"]: row["completion_ratio"] for row in metrics}
    dashboard.mkdir(parents=True, exist_ok=False)
    summary = dashboard / "model_summary.csv"
    screen.write_csv(summary, metrics)
    screen.write_csv(dashboard / "per_scene.csv", [
        {"model": model, "seed": row["evaluation_seed"],
         "external_trace_sha256": row["external_trace_sha256"], **row["metrics"]}
        for model, records in {**established, "D-BiFixed": rows}.items() for row in records
    ])
    screen.write_json(output / "comparison.json", {
        "status": "PASS", "development_scenes": SCENES, "new_evaluation_episodes": len(rows),
        "reused_evaluation_episodes": sum(map(len, established.values())), "evaluation_updates": 0,
        "checkpoint_sha256": runner.checkpoint_hash, "actor_sha256": before, "raw_sha256": screen.digest(raw),
        "model_summary": metrics, "completion_gap_pp": {
            model: 100 * (rate["D-BiFixed"] - rate[model]) for model in established
        },
        "summary_sha256": screen.digest(summary),
    })
    print(f"PASS: {output / 'comparison.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--validate-stage", type=int, choices=STAGES)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    runtime = Path(__file__).resolve().parents[2]
    if runtime != workspace / EXPERIMENT / "runtime":
        raise ValueError("Use the isolated runtime entrypoint")
    if args.validate_stage:
        checkpoint_receipt(workspace, runtime, args.validate_stage)
    else:
        evaluate(workspace, runtime)


if __name__ == "__main__":
    main()
