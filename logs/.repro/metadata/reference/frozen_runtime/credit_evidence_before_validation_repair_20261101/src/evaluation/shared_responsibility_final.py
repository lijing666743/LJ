"""Evaluate only the final shared responsibility checkpoint and report four cells."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch

from .d_lr_progress import (ROOT, METHOD, SEEDS, read_json, file_sha256, _relative, _json_text, _csv_text,
                            _publish, _load_records, summarize, validate_records, compare_records)
from .d_responsibility_progress import fingerprints as prior_fingerprints, validate_saved_telemetry
from .qmix_checkpoint_progress import QMIXCheckpointProgressRunner, _read_completed, _validate_records
from .qmix_runner import QMIXEvaluationRunner
from ..models.qmix_trainer import QMIXTrainer
from ..training.shared_responsibility_campaign import ARM, AUDIT, validate_config

REFERENCE_NAME = "original_four_cell_reference.json"
CELLS = {"D": ("dual_private_v1", "responsibility_td_on_v1"),
         "D−Responsibility": ("dual_private_v1", "responsibility_td_off_v1"),
         "D-Shared": ("shared_single_v1", "responsibility_td_on_v1")}


def build_reference(entries, *, step=40000, horizon=500, seeds=SEEDS, production=True):
    if set(entries) != set(CELLS):
        raise ValueError("Four-cell reference needs the three actual existing cells")
    result, hashes, baseline = {}, {}, None
    for label, item in entries.items():
        raw = ROOT / item["records_path"]
        manifest_path = ROOT / item["manifest_path"]
        records, manifest = _load_records(raw), read_json(manifest_path)
        validate_records(records, seeds, horizon)
        backbone, responsibility = CELLS[label]
        if (manifest["training_seed"] != 42 or manifest["training_steps"] != step
                or manifest["network_updates"] != 0 or manifest["device"] != "cpu"
                or manifest.get("c_feature_backbone_mode", "dual_private_v1") != backbone
                or manifest.get("responsibility_td_supervision_mode", "responsibility_td_on_v1") != responsibility
                or manifest.get("route_event_supervision_mode", "event_q_on_v1") != "event_q_on_v1"
                or manifest.get("tx_pair_supervision_mode", "paired_q_on_v1") != "paired_q_on_v1"):
            raise ValueError("Original cell source/budget/structure/credit identity differs")
        actual = summarize(records)
        if actual != item["summary"] or (production and actual["generated"] != 605):
            raise ValueError("Reference summary differs from actual saved scenes")
        if baseline is not None:
            compare_records(records, baseline)
        baseline = records
        result[label] = {"records_path": _relative(raw), "manifest_path": _relative(manifest_path), "summary": actual}
        for path in (raw, manifest_path, raw.parent / "aggregate_metrics.json"):
            hashes[_relative(path)] = file_sha256(path)
    return {"schema": "shared_responsibility_reference.v1", "status": "PASS", "training_seed": 42,
            "checkpoint_steps": step, "episode_horizon": horizon, "evaluation_seeds": list(seeds),
            "production_protocol": production, "cells": result, "source_files_sha256": hashes,
            "boundary": "Saved original cells only; no old model loads or reruns"}


def prepare_reference(path):
    prior = read_json(ROOT / "metadata/audits/ablations/20261024_d_route_encoder_lr/original_D_DShared_reference.json")
    original = prior["points"]["40000"]
    off = read_json(ROOT / "metadata/audits/ablations/20261027_d_responsibility/d-responsibility-off/points/step_040000.json")
    if off["status"] != "PASS" or off["network_updates"] != 0 or off["training_calls"] != 0:
        raise ValueError("Original responsibility-off point is not accepted frozen evidence")
    reference = build_reference({"D": original["D"], "D-Shared": original["D-Shared"], "D−Responsibility": off})
    _publish([(path, _json_text(reference))])
    return reference


def load_reference(path):
    reference = read_json(path)
    if reference.get("status") != "PASS" or reference.get("schema") != "shared_responsibility_reference.v1":
        raise ValueError("Shared four-cell reference not PASS")
    for relative, expected in reference["source_files_sha256"].items():
        if file_sha256(ROOT / relative) != expected:
            raise ValueError("Original cell artifact changed: " + relative)
    for item in reference["cells"].values():
        records = _load_records(ROOT / item["records_path"])
        validate_records(records, reference["evaluation_seeds"], reference["episode_horizon"])
        if summarize(records) != item["summary"]:
            raise ValueError("Reference actual episodes and summary differ")
    return reference


def four_cell_contrast(rows):
    cells = {row["variant"]: row for row in rows}
    if len(cells) != len(rows) or set(cells) != {*CELLS, "Shared−Responsibility"}:
        raise ValueError("Exactly four cells are required")
    if len({row["generated"] for row in rows}) != 1:
        raise ValueError("Four-cell denominators differ")
    fields = ("completed", "completion_ratio", "total_energy_j", "energy_per_completed_task_j",
              "completed_task_weighted_e2e_delay_s")
    result = {}
    for field in fields:
        d, do, s, so = (cells[name][field] for name in ("D", "D−Responsibility", "D-Shared", "Shared−Responsibility"))
        result[field] = None if None in (d, do, s, so) else {
            "responsibility_on_minus_off_dual": d - do,
            "responsibility_on_minus_off_shared": s - so,
            "dual_benefit_minus_shared_benefit": (d - do) - (s - so)}
    return {"metrics": result, "claim_boundary": "Single seed descriptive interaction; positive interaction is not absolute superiority"}


def evaluate_final(config, audit, *, production=True, reference_path=None):
    validate_config(config, production=production)
    audit = Path(audit)
    reference_path = Path(reference_path or audit / REFERENCE_NAME)
    reference = load_reference(reference_path)
    step = config.training.qmix.max_training_environment_steps
    if (reference["checkpoint_steps"] != step or reference["production_protocol"] != production
            or reference["episode_horizon"] != config.environment.episode_horizon
            or reference["evaluation_seeds"] != list(config.evaluation.evaluation_seeds)
            or (production and step != 40000)):
        raise ValueError("Final-only budget/reference protocol differs")
    checkpoint = Path(config.artifact_paths()["checkpoint_directory"]) / "final.pt"
    before = file_sha256(checkpoint)
    evaluator = {**prior_fingerprints(), _relative(Path(__file__)): file_sha256(Path(__file__))}
    receipt_path = audit / ARM / "points" / f"step_{step:06d}.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if (receipt.get("status") != "PASS" or receipt.get("config_hash") != config.config_hash
                or receipt.get("checkpoint_sha256") != before
                or receipt.get("reference_sha256") != file_sha256(reference_path)
                or receipt.get("evaluation_source_sha256") != evaluator):
            raise ValueError("Cached final source/config/reference identity differs")
        for relative, expected in receipt["artifact_sha256"].items():
            if file_sha256(ROOT / relative) != expected:
                raise ValueError("Cached final artifact changed")
        records = _load_records(ROOT / receipt["records_path"])
        validate_records(records, config.evaluation.evaluation_seeds, config.environment.episode_horizon)
        if summarize(records) != receipt["summary"]:
            raise ValueError("Cached actual final records differ")
        stage = audit / ARM / f"stage_{step:06d}"
        validation, comparison = read_json(stage / "03_evaluation_validation.json"), read_json(stage / "04_comparison.json")
        if (validation["status"] != "PASS" or validation["network_updates"] != 0 or validation["training_calls"] != 0
                or validation["new_checkpoint_steps"] != [step]
                or Path(comparison["comparison_csv"]).read_bytes().decode("utf-8") != _csv_text(comparison["rows"])
                or comparison["interaction"] != four_cell_contrast(comparison["rows"])):
            raise ValueError("Cached comparison/CSV differs")
        return {"validation": validation, "comparison": comparison, "cached_without_model_loading": True}
    QMIXCheckpointProgressRunner(config)._validate_source(checkpoint, step, step)
    output = replace(config.output, logs_dir=str(Path(config.output.logs_dir) / config.run_id / "final_frozen"))
    evaluation = replace(config, mode="evaluation", launch_profile=None,
        training=replace(config.training, formal_rl_enabled=False), output=output)
    with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("frozen final evaluation cannot optimize")), \
         patch.object(QMIXTrainer, "train", side_effect=AssertionError("frozen final evaluation cannot train")):
        runner = QMIXEvaluationRunner(evaluation, checkpoint, device="cpu", checkpoint_purpose="development_checkpoint", expected_training_steps=step)
        flags = [Path(path).exists() for path in runner.artifact_paths().values()]
        if any(flags) and not all(flags):
            raise FileExistsError("Partial frozen artifact set retained; no automatic replay")
        if all(flags):
            records = _read_completed(runner)
        else:
            result = runner.run(progress=lambda row: print(json.dumps(row), flush=True))
            records = [item.artifact_record(runner.run_id) for item in result["episodes"]]
            _validate_records(evaluation, records, result["aggregate"])
    manifest = read_json(runner.artifact_paths()["manifest"])
    if (manifest.get("c_feature_backbone_mode") != "shared_single_v1"
            or manifest.get("responsibility_td_supervision_mode") != "responsibility_td_off_v1"
            or manifest["network_updates"] != 0):
        raise ValueError("Shared final frozen manifest identity differs")
    telemetry = validate_saved_telemetry(manifest, records)
    validate_records(records, config.evaluation.evaluation_seeds, config.environment.episode_horizon)
    for item in reference["cells"].values():
        compare_records(records, _load_records(ROOT / item["records_path"]))
    if file_sha256(checkpoint) != before:
        raise ValueError("Final checkpoint changed during frozen evaluation")
    rows = [{"variant": label, "training_seed": 42, "training_steps": step, **item["summary"]}
            for label, item in reference["cells"].items()]
    rows.append({"variant": "Shared−Responsibility", "training_seed": 42, "training_steps": step, **summarize(records)})
    stage = audit / ARM / f"stage_{step:06d}"
    csv_path = Path(config.output.dashboard_logs_dir) / "comparison" / f"D_Shared_Responsibility_seed42_final_{step}.csv"
    receipt = {"schema": "shared_responsibility_final_point.v1", "status": "PASS", "checkpoint_steps": step,
               "config_hash": config.config_hash, "checkpoint_path": _relative(checkpoint), "checkpoint_sha256": before,
               "records_path": _relative(runner.artifact_paths()["episodes"]), "manifest_path": _relative(runner.artifact_paths()["manifest"]),
               "summary": summarize(records), "telemetry_validation": telemetry,
               "reference_sha256": file_sha256(reference_path), "evaluation_source_sha256": evaluator,
               "artifact_sha256": {_relative(path): file_sha256(path) for path in runner.artifact_paths().values()}}
    validation = {"status": "PASS", "network_updates": 0, "training_calls": 0, "device": "cpu", "total_records": len(records),
                  "new_checkpoint_steps": [step], "intermediate_frozen_evaluation": False,
                  "all_checkpoints_unchanged": True, "reference_sha256": file_sha256(reference_path), "evaluation_source_sha256": evaluator}
    comparison = {"schema": "shared_responsibility_four_cell_comparison.v1", "status": "PASS", "primary_report_step": step,
                  "training_seed": 42, "rows": rows, "interaction": four_cell_contrast(rows), "comparison_csv": str(csv_path.resolve())}
    _publish([(audit / ARM / "points" / f"step_{step:06d}.json", _json_text(receipt)),
              (stage / "03_evaluation_validation.json", _json_text(validation)),
              (stage / "04_comparison.json", _json_text(comparison)), (csv_path, _csv_text(rows))])
    return {"validation": validation, "comparison": comparison}


def main():
    from ..config import load_run_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--audit-directory", default=str(AUDIT))
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate_final(load_run_config(args.config), Path(args.audit_directory))
    print(json.dumps({"status": "completed", "records": result["validation"]["total_records"],
                      "comparison_csv": result["comparison"]["comparison_csv"]}), flush=True)


if __name__ == "__main__":
    main()
