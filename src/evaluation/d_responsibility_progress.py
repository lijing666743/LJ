"""Frozen responsibility-TD supervision ablation against immutable original D records.

Only new checkpoints are evaluated. Cached points are checked from saved files
without loading replay or models; fixed40k is the preselected primary result.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ..artifacts import _path_entry_exists
from ..config import load_run_config
from ..models.qmix_continuation import source_config, validate_budget_extension
from ..models.qmix_trainer import load_checkpoint
from .d_lr_progress import (ROOT, METHOD, SEEDS, STAGES, read_json, file_sha256,
    workspace_path, _relative, _json_text, _csv_text, _publish, _load_records, summarize,
    validate_records, compare_records, load_reference as load_prior_reference, fingerprints as prior_fingerprints)
from .qmix_checkpoint_progress import QMIXCheckpointProgressRunner, _read_completed, _validate_records
from .qmix_runner import QMIXEvaluationRunner, method_suite

EVENT_MODE = "event_q_on_v1"
RESPONSIBILITY_MODE = "responsibility_td_off_v1"
REFERENCE_NAME = "original_D_reference.json"
VARIANTS = {"d-responsibility-off": ("dual_private_v1", "D−Responsibility")}
PRIOR_REFERENCE = ROOT / "metadata/audits/ablations/20261025_d_route_event/original_D_DShared_reference.json"


def fingerprints():
    result = prior_fingerprints()
    for path in (Path(__file__).resolve(), ROOT / "src/evaluation/qmix_event_telemetry.py",
                 ROOT / "src/evaluation/qmix_responsibility_telemetry.py"):
        if path.exists():
            result[_relative(path)] = file_sha256(path)
    return result


def validate_responsibility_config(config, variant, *, production=True):
    q = config.training.qmix
    if (variant not in VARIANTS or config.mode != "rl" or config.method_id != METHOD or config.seed != 42
            or q.c_feature_backbone_mode != VARIANTS[variant][0]
            or q.c_feature_optimizer_mode != "legacy_route_scaled_v1"
            or q.route_event_supervision_mode != EVENT_MODE
            or q.tx_pair_supervision_mode != "paired_q_on_v1"
            or q.responsibility_td_supervision_mode != RESPONSIBILITY_MODE):
        raise ValueError("responsibility-TD-off requires its own structure and original optimizer, seed42")
    if production and (q.max_training_environment_steps not in STAGES or q.checkpoint_interval_steps != 4000
            or config.environment.episode_horizon != 500 or tuple(config.evaluation.evaluation_seeds) != SEEDS):
        raise ValueError("responsibility-TD-off production budgets/scenes/interval differ")


def build_reference(points, *, seeds=SEEDS, horizon=500, production=True, extra_sources=()):
    """Pin actual original D evaluation records, never loading an old model."""
    sources = {_relative(path): file_sha256(path) for path in extra_sources}
    result, baseline = {}, None
    for step, item in sorted(points.items()):
        raw, manifest_path = Path(item["episode_metrics"]), Path(item["manifest"])
        aggregate_path = raw.parent / "aggregate_metrics.json"
        records, manifest = _load_records(raw), read_json(manifest_path)
        validate_records(records, seeds, horizon)
        if (manifest["training_seed"] != 42 or manifest["training_steps"] != step
                or manifest["network_updates"] != 0 or manifest["device"] != "cpu"
                or manifest["evaluation_purpose"] != "development_checkpoint" or manifest["exploration"]
                or manifest.get("c_feature_backbone_mode", "dual_private_v1") != "dual_private_v1"
                or manifest.get("route_event_supervision_mode", "event_q_on_v1") != "event_q_on_v1"
                or manifest.get("responsibility_td_supervision_mode", "responsibility_td_on_v1") != "responsibility_td_on_v1"
                or manifest.get("tx_pair_supervision_mode", "paired_q_on_v1") != "paired_q_on_v1"
                or manifest["evaluation_seeds"] != list(seeds)
                or any(row["evaluation_run_id"] != manifest["evaluation_run_id"] for row in records)):
            raise ValueError("original full D reference protocol differs")
        summary = summarize(records)
        pooled = read_json(aggregate_path)["methods"][METHOD]["pooled"]
        if any(pooled[key] != summary[key] for key in ("generated", "completed", "expired", "truncated")):
            raise ValueError("D reference aggregate differs from actual raw records")
        if production and summary["generated"] != 605:
            raise ValueError("D reference denominator differs from605")
        if baseline is not None:
            compare_records(records, baseline)
        baseline = records
        for path in (raw, manifest_path, aggregate_path):
            sources[_relative(path)] = file_sha256(path)
        result[str(step)] = {"D": {"records_path": _relative(raw), "manifest_path": _relative(manifest_path),
            "evaluation_run_id": manifest["evaluation_run_id"], "summary": summary}}
    return {"schema": "d_responsibility_original_reference.v1", "status": "PASS", "training_seed": 42,
        "evaluation_seeds": list(seeds), "episode_horizon": horizon, "production_protocol": production,
        "points": result, "source_files_sha256": sources,
        "source_boundary": "Original full D saved records only; no old checkpoint loads or reruns"}


def prepare_reference(path):
    prior = load_prior_reference(PRIOR_REFERENCE)
    points = {int(step): {"episode_metrics": ROOT / item["D"]["records_path"],
                         "manifest": ROOT / item["D"]["manifest_path"]}
              for step, item in prior["points"].items()}
    if sorted(points) != list(range(4000, 40001, 4000)):
        raise ValueError("original D reference milestone coverage differs")
    reference = build_reference(points, extra_sources=(PRIOR_REFERENCE,))
    _publish([(path, _json_text(reference))])
    return reference


def load_reference(path):
    reference = read_json(path)
    if reference.get("schema") != "d_responsibility_original_reference.v1" or reference.get("status") != "PASS":
        raise ValueError("invalid original full D reference")
    for relative, expected in reference["source_files_sha256"].items():
        if file_sha256(workspace_path(ROOT / relative)) != expected:
            raise ValueError("pinned D artifact changed: " + relative)
    for point in reference["points"].values():
        records = _load_records(ROOT / point["D"]["records_path"])
        validate_records(records, reference["evaluation_seeds"], reference["episode_horizon"])
        if summarize(records) != point["D"]["summary"]:
            raise ValueError("D reference summary differs from actual episodes")
    return reference


def paired_difference_at_step(rows, step):
    cells = [row for row in rows if row["training_steps"] == step]
    names = [row["variant"] for row in cells]
    required = ("D", "D−Responsibility")
    if len(names) != len(set(names)) or set(names) != set(required):
        raise ValueError("paired comparison requires one original D and one D−Responsibility cell")
    on, off = ({row["variant"]: row for row in cells}[name] for name in required)
    if on["generated"] != off["generated"]:
        raise ValueError("paired comparison arrival denominators differ")
    fields = ("completed", "completion_ratio", "total_energy_j", "energy_per_completed_task_j",
              "completed_task_weighted_e2e_delay_s")
    difference = {key: None if off[key] is None or on[key] is None else off[key] - on[key]
                  for key in fields}
    return {"training_steps": step, "direction": "D−Responsibility minus D", "off_minus_on": difference,
            "claim_boundary": "Single training seed; descriptive comparison, no significance claim"}


def validate_saved_telemetry(manifest, records):
    from .qmix_responsibility_telemetry import validate_responsibility_telemetry
    metadata = manifest.get("responsibility_telemetry", {})
    if (metadata.get("scope") != "learned_policy_only_passive_existing_forward_and_environment_state"
            or metadata.get("episode_count") != sum(row["method_id"] == METHOD for row in records)):
        raise ValueError("event telemetry manifest scope/episode coverage differs")
    path = workspace_path(metadata["path"])
    if file_sha256(path) != metadata.get("sha256"):
        raise ValueError("event telemetry manifest hash differs from actual saved records")
    return validate_responsibility_telemetry(_load_records(path), records)


class DResponsibilityProgressRunner:
    def __init__(self, config, audit_directory, variant="d-responsibility-off", *, reference_path=None, production=True):
        config.validate()
        validate_responsibility_config(config, variant, production=production)
        self.config, self.variant, self.production = config, variant, production
        self.audit = workspace_path(audit_directory)
        self.arm_audit = self.audit / variant
        self.reference_path = workspace_path(reference_path or self.audit / REFERENCE_NAME)
        self.checkpoints = workspace_path(config.artifact_paths()["checkpoint_directory"])
        self.output = workspace_path(Path(config.output.logs_dir) / config.run_id / "checkpoint_progress")

    def _reuse_point(self, receipt_path, step, reference, evaluator, variant):
        receipt = read_json(receipt_path)
        source = source_config({"config_snapshot": receipt["training_config_snapshot"], "config_hash": receipt["config_hash"]})
        validate_responsibility_config(source, variant, production=self.production)
        if variant == self.variant and source.config_hash != self.config.config_hash:
            validate_budget_extension(source, self.config)
        if (receipt.get("schema") != "d_responsibility_frozen_point.v1" or receipt["status"] != "PASS"
                or receipt["variant"] != variant or receipt["checkpoint_steps"] != step
                or receipt["event_mode"] != EVENT_MODE or receipt["responsibility_mode"] != RESPONSIBILITY_MODE or receipt["network_updates"] != 0
                or receipt["backbone_mode"] != VARIANTS[variant][0]
                or receipt["optimizer_mode"] != "legacy_route_scaled_v1"
                or receipt["training_calls"] != 0 or receipt["evaluation_source_sha256"] != evaluator
                or receipt["reference_sha256"] != file_sha256(self.reference_path)):
            raise ValueError("cached responsibility-TD-off point source/mode/identity differs")
        if file_sha256(ROOT / receipt["checkpoint_path"]) != receipt["checkpoint_sha256"]:
            raise ValueError("cached responsibility-TD-off checkpoint changed")
        for relative, expected in receipt["artifact_sha256"].items():
            if file_sha256(ROOT / relative) != expected:
                raise ValueError("cached responsibility-TD-off evaluation artifact changed")
        records = _load_records(ROOT / receipt["records_path"])
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        if summarize(records) != receipt["summary"]:
            raise ValueError("cached responsibility-TD-off summary differs from actual records")
        manifest = read_json(ROOT / receipt["manifest_path"])
        if (manifest.get("route_event_supervision_mode") != EVENT_MODE
                or manifest.get("responsibility_td_supervision_mode") != RESPONSIBILITY_MODE
                or manifest.get("tx_pair_supervision_mode") != "paired_q_on_v1"
                or validate_saved_telemetry(manifest, records) != receipt["telemetry_validation"]):
            raise ValueError("cached responsibility-TD-off telemetry validation differs")
        for original in ("D",):
            compare_records(records, _load_records(ROOT / reference["points"][str(step)][original]["records_path"]))
        return receipt, records

    def _new_point(self, step, reference, evaluator):
        budget = self.config.training.qmix.max_training_environment_steps
        checkpoint = self.checkpoints / ("final.pt" if step == budget else f"step_{step:06d}.pt")
        before = file_sha256(checkpoint)
        QMIXCheckpointProgressRunner(self.config)._validate_source(checkpoint, step, budget)
        payload = load_checkpoint(checkpoint)
        source = source_config(payload)
        validate_responsibility_config(source, self.variant, production=self.production)
        del payload
        output = replace(self.config.output, logs_dir=str(self.output / f"step_{step:06d}"))
        evaluation = replace(self.config, mode="evaluation", launch_profile=None,
            training=replace(self.config.training, formal_rl_enabled=False), output=output)
        with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("frozen responsibility-TD evaluation updated parameters")):
            runner = QMIXEvaluationRunner(evaluation, checkpoint, device="cpu",
                checkpoint_purpose="development_checkpoint", expected_training_steps=step)
            flags = [_path_entry_exists(path) for path in runner.artifact_paths().values()]
            if any(flags) and not all(flags):
                raise FileExistsError("incomplete frozen responsibility-TD artifact group; preserve and inspect")
            if all(flags):
                records = _read_completed(runner)
            else:
                result = runner.run(progress=lambda row: print(json.dumps(row), flush=True))
                records = [episode.artifact_record(runner.run_id) for episode in result["episodes"]]
                _validate_records(evaluation, records, result["aggregate"])
        manifest = read_json(runner.artifact_paths()["manifest"])
        if (manifest.get("route_event_supervision_mode") != EVENT_MODE
                or manifest.get("responsibility_td_supervision_mode") != RESPONSIBILITY_MODE
                or manifest.get("tx_pair_supervision_mode") != "paired_q_on_v1"):
            raise ValueError("frozen responsibility-TD manifest mode differs")
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        telemetry = validate_saved_telemetry(manifest, records)
        for original in ("D",):
            compare_records(records, _load_records(ROOT / reference["points"][str(step)][original]["records_path"]))
        if file_sha256(checkpoint) != before:
            raise ValueError("checkpoint changed during frozen responsibility-TD evaluation")
        receipt = {"schema": "d_responsibility_frozen_point.v1", "status": "PASS", "variant": self.variant,
            "checkpoint_steps": step, "config_hash": self.config.config_hash,
            "training_config_snapshot": self.config.resolved_dict(), "event_mode": EVENT_MODE, "responsibility_mode": RESPONSIBILITY_MODE,
            "backbone_mode": VARIANTS[self.variant][0], "optimizer_mode": "legacy_route_scaled_v1",
            "network_updates": 0, "training_calls": 0, "device": "cpu",
            "checkpoint_path": _relative(checkpoint), "checkpoint_sha256": before,
            "reference_sha256": file_sha256(self.reference_path), "evaluation_source_sha256": evaluator,
            "records_path": _relative(runner.artifact_paths()["episodes"]),
            "manifest_path": _relative(runner.artifact_paths()["manifest"]),
            "telemetry_validation": telemetry,
            "artifact_sha256": {_relative(path): file_sha256(path) for path in runner.artifact_paths().values()},
            "summary": summarize(records)}
        return receipt, records

    def run_stage(self, until_step):
        q = self.config.training.qmix
        if type(until_step) is not int or until_step != q.max_training_environment_steps or until_step % q.checkpoint_interval_steps:
            raise ValueError("responsibility-TD stage must equal the current full checkpoint budget")
        reference = load_reference(self.reference_path)
        if (reference["production_protocol"] != self.production
                or reference["episode_horizon"] != self.config.environment.episode_horizon
                or reference["evaluation_seeds"] != list(self.config.evaluation.evaluation_seeds)):
            raise ValueError("responsibility-TD reference protocol differs")
        evaluator = fingerprints()
        steps = list(range(q.checkpoint_interval_steps, until_step + 1, q.checkpoint_interval_steps))
        previous_budget = until_step - 2 * q.checkpoint_interval_steps
        receipts, groups, new, reused = [], [], [], []
        for step in steps:
            path = self.arm_audit / "points" / f"step_{step:06d}.json"
            if _path_entry_exists(path):
                receipt, records = self._reuse_point(path, step, reference, evaluator, self.variant)
                reused.append(step)
            else:
                if step <= previous_budget:
                    raise FileNotFoundError("earlier responsibility-TD stage must be verified before continuation")
                receipt, records = self._new_point(step, reference, evaluator)
                _publish([(path, _json_text(receipt))])
                new.append(step)
            receipts.append(receipt)
            groups.append(records)
        rows = []
        for step, receipt in zip(steps, receipts):
            rows.extend([
                {"variant": "D", "training_seed": 42, "training_steps": step,
                 **reference["points"][str(step)]["D"]["summary"]},
                {"variant": VARIANTS[self.variant][1], "training_seed": 42,
                 "training_steps": step, **receipt["summary"]},
            ])
        csv_path = workspace_path(Path(self.config.output.dashboard_logs_dir) / "comparison" /
            f"D_DResponsibility_seed42_through_{until_step}.csv")
        validation = {"schema": "d_responsibility_stage_evaluation.v1", "status": "PASS", "variant": self.variant,
            "config_hash": self.config.config_hash, "network_updates": 0, "training_calls": 0, "device": "cpu",
            "event_mode": EVENT_MODE, "responsibility_mode": RESPONSIBILITY_MODE, "total_records": sum(map(len, groups)),
            "new_records": 2 * len(self.config.evaluation.evaluation_seeds) * len(method_suite(self.config)),
            "new_checkpoint_steps": [step for step in steps if step > previous_budget],
            "inherited_checkpoint_steps": [step for step in steps if step <= previous_budget],
            "fixed_baseline_repeat_matches": sum(compare_records(group, groups[0]) for group in groups[1:]),
            "reference_sha256": file_sha256(self.reference_path), "evaluation_source_sha256": evaluator,
            "point_receipt_sha256": {_relative(self.arm_audit / "points" / f"step_{step:06d}.json"):
                file_sha256(self.arm_audit / "points" / f"step_{step:06d}.json") for step in steps},
            "all_checkpoints_unchanged": True}
        comparison = {"schema": "d_responsibility_comparison.v1", "status": "PASS", "variant": self.variant,
            "stage_report_step": until_step, "primary_report_step": 40000, "training_seed": 42,
            "rows": rows, "comparison_csv": str(csv_path), "missing_variants": [],
            "paired_differences": [paired_difference_at_step(rows, step) for step in steps],
            "reference_sha256": file_sha256(self.reference_path),
            "claim_boundary": "Single training seed; descriptive off-minus-on differences; fixed40k primary; shadow collection retained; new off-only telemetry cannot recover old on behavior"}
        stage = self.arm_audit / f"stage_{until_step:06d}"
        _publish([(stage / "03_evaluation_validation.json", _json_text(validation)),
                  (stage / "04_comparison.json", _json_text(comparison)), (csv_path, _csv_text(rows))])
        return {"validation": validation, "comparison": comparison,
                "new_checkpoints": len(new), "reused_checkpoints": len(reused)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--variant", choices=tuple(VARIANTS))
    parser.add_argument("--audit-directory", required=True)
    parser.add_argument("--until-step", type=int)
    parser.add_argument("--prepare-reference", "--capture-reference", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        audit = workspace_path(args.audit_directory)
        if args.prepare_reference:
            prepare_reference(audit / REFERENCE_NAME)
            print(json.dumps({"status": "PASS", "reference": str(audit / REFERENCE_NAME)}), flush=True)
            return 0
        if not args.config or not args.variant or args.until_step is None:
            parser.error("--config, --variant and --until-step required")
        result = DResponsibilityProgressRunner(load_run_config(args.config), audit, args.variant).run_stage(args.until_step)
        print(json.dumps({"status": "completed", "network_updates": 0,
            "episode_count": result["validation"]["total_records"],
            "comparison_csv": result["comparison"]["comparison_csv"]}), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print("responsibility-TD-off frozen evaluation failed: " + str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
