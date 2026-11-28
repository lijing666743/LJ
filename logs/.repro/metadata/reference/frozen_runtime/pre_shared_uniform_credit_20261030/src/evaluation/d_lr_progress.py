"""Frozen staged D-LR evaluation against immutable D and D-Shared records.

Only new points load model payloads or run environments. Earlier D-LR points
reuse their original episode files after checking pinned identities. The old
QMIX evaluator and checkpoint-series implementation are deliberately unchanged.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from ..artifacts import _filesystem_path, _path_entry_exists, atomic_write_text_group
from ..config import load_run_config
from ..models.qmix_continuation import source_config, validate_budget_extension
from ..models.qmix_trainer import load_checkpoint
from .actor_loader import checkpoint_sha256
from .qmix_checkpoint_progress import QMIXCheckpointProgressRunner, _read_completed, _validate_records
from .qmix_runner import QMIXEvaluationRunner, evaluation_fingerprints as original_fingerprints, method_suite

ROOT = Path(__file__).resolve().parents[2]
METHOD = "c_feature_credit_qmix"
SEEDS = (1042, 1043, 1044, 1045, 1046)
STAGES = (8000, 16000, 24000, 32000, 40000)
REFERENCE_NAME = "original_D_DShared_reference.json"
MODE = "route_encoder_base_v1"


def read_json(path):
    return json.loads(_filesystem_path(Path(path)).read_text(encoding="utf-8-sig"))


def file_sha256(path):
    return checkpoint_sha256(_filesystem_path(Path(path)))


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or any(part.lower() in {".agents", "knowledge", ".git"} for part in path.parts):
        raise ValueError("D-LR paths must stay inside the unprotected workspace")
    return path


def _relative(path):
    return workspace_path(path).relative_to(ROOT).as_posix()


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _csv_text(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _publish(payloads):
    payloads = [(workspace_path(path), text) for path, text in payloads]
    flags = [_path_entry_exists(path) for path, _ in payloads]
    if any(flags):
        if not all(flags) or any(_filesystem_path(path).read_bytes() != text.encode("utf-8") for path, text in payloads):
            raise FileExistsError("existing D-LR output differs or is incomplete; refusing overwrite")
        return
    atomic_write_text_group(payloads, group_name="D-LR frozen evaluation receipts")


def _load_records(path):
    return [json.loads(line) for line in _filesystem_path(Path(path)).read_text(encoding="utf-8").splitlines() if line.strip()]


def fingerprints():
    paths = {ROOT / relative for relative in original_fingerprints()}
    paths |= {Path(__file__).resolve(), ROOT / "src/config.py"}
    for directory in ("models", "env"):
        paths.update((ROOT / "src" / directory).glob("*.py"))
    return {_relative(path): file_sha256(path) for path in sorted(paths)}


def summarize(records):
    metrics = [row["metrics"] for row in records if row["method_id"] == METHOD]
    if not metrics:
        raise ValueError("missing D learned-policy records")
    counts = {key: sum(row[key] for row in metrics) for key in ("generated", "completed", "expired", "truncated")}
    done, generated = counts["completed"], counts["generated"]
    energy = math.fsum(row["total_energy_j"] for row in metrics)
    return {**counts, "completion_ratio": done / generated if generated else None,
        "total_energy_j": energy, "cpu_energy_j": math.fsum(row["cpu_energy_j"] for row in metrics),
        "tx_energy_j": math.fsum(row["tx_energy_j"] for row in metrics),
        "energy_per_completed_task_j": energy / done if done else None,
        "completed_task_weighted_e2e_delay_s": math.fsum(
            (row["completed_task_e2e_delay_s"] or 0) * row["completed"] for row in metrics) / done if done else None,
        "total_reward": math.fsum(row["total_reward"] for row in metrics)}


def validate_records(records, seeds, horizon):
    expected = [(method, int(seed)) for seed in seeds for method in (METHOD, "local_only", "heuristic", "random")]
    if [(row["method_id"], row["evaluation_seed"]) for row in records] != expected:
        raise ValueError("method/scene coverage differs")
    for row in records:
        m = row["metrics"]
        if row["episode_horizon"] != horizon or any(v is not None and not math.isfinite(float(v)) for v in m.values()):
            raise ValueError("evaluation horizon or finite metric contract differs")
        if m["generated"] != sum(m[key] for key in ("completed", "expired", "truncated")):
            raise ValueError("task conservation failed")
        if not math.isclose(m["total_energy_j"], m["cpu_energy_j"] + m["tx_energy_j"], abs_tol=1e-9):
            raise ValueError("energy conservation failed")
        if any(not row["invariants"][key] for key in (
                "generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
                "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")):
            raise ValueError("evaluation invariant failed")
    for seed in seeds:
        if len({r["external_trace_sha256"] for r in records if r["evaluation_seed"] == seed}) != 1:
            raise ValueError("external process differs across methods")


def compare_records(records, original):
    lookup = {(r["method_id"], r["evaluation_seed"]): r for r in original}
    if len(lookup) != len(original) or set(lookup) != {(r["method_id"], r["evaluation_seed"]) for r in records}:
        raise ValueError("comparison scene coverage differs")
    matches = 0
    for row in records:
        old = lookup[row["method_id"], row["evaluation_seed"]]
        if row["external_trace_sha256"] != old["external_trace_sha256"] or row["metrics"]["generated"] != old["metrics"]["generated"]:
            raise ValueError("comparison external trace/arrivals differ")
        if row["method_id"] != METHOD:
            if any(row[key] != old[key] for key in ("metrics", "action_trace_sha256", "external_trace_sha256")):
                raise ValueError("fixed baseline differs")
            matches += 1
    return matches


def build_reference(points_by_variant, *, seeds=SEEDS, horizon=500, production=True, extra_sources=()):
    """Read existing records only; small genuine engineering fixtures may opt out of605."""
    if set(points_by_variant) != {"D", "D-Shared"}:
        raise ValueError("reference requires both D and D-Shared")
    if set(points_by_variant["D"]) != set(points_by_variant["D-Shared"]):
        raise ValueError("reference point coverage differs")
    sources = {_relative(p): file_sha256(p) for p in extra_sources}
    points, baseline = {}, None
    for step in sorted(points_by_variant["D"]):
        points[str(step)] = {}
        for variant in ("D", "D-Shared"):
            item = points_by_variant[variant][step]
            raw, manifest_path = Path(item["episode_metrics"]), Path(item["manifest"])
            aggregate_path = raw.parent / "aggregate_metrics.json"
            records, manifest, aggregate = _load_records(raw), read_json(manifest_path), read_json(aggregate_path)
            validate_records(records, seeds, horizon)
            expected_mode = "dual_private_v1" if variant == "D" else "shared_single_v1"
            if (manifest["training_seed"] != 42 or manifest["training_steps"] != step
                    or manifest["network_updates"] != 0 or manifest["device"] != "cpu"
                    or manifest["evaluation_purpose"] != "development_checkpoint" or manifest["exploration"]
                    # Original D points predate this optional field; absence is
                    # the legacy dual contract, never inferred from MAPPO.
                    or manifest.get("c_feature_backbone_mode", "dual_private_v1") != expected_mode
                    or manifest["evaluation_seeds"] != list(seeds)
                    or any(row["evaluation_run_id"] != manifest["evaluation_run_id"] for row in records)):
                raise ValueError("original frozen reference protocol differs")
            pooled = aggregate["methods"][METHOD]["pooled"]
            summary = summarize(records)
            if any(pooled[key] != summary[key] for key in ("generated", "completed", "expired", "truncated")):
                raise ValueError("reference aggregate differs from raw records")
            if production and summary["generated"] != 605:
                raise ValueError("production reference denominator differs from605")
            if baseline is not None:
                compare_records(records, baseline)
            baseline = records
            for path in (raw, manifest_path, aggregate_path):
                sources[_relative(path)] = file_sha256(path)
            points[str(step)][variant] = {"records_path": _relative(raw), "manifest_path": _relative(manifest_path),
                "evaluation_run_id": manifest["evaluation_run_id"], "summary": summary}
    return {"schema": "d_lr_original_reference.v1", "status": "PASS", "training_seed": 42,
        "evaluation_seeds": list(seeds), "episode_horizon": horizon, "production_protocol": production,
        "points": points, "source_files_sha256": sources,
        "source_boundary": "Existing D and D-Shared small artifacts only; no checkpoint loads or reruns"}


def prepare_reference(path):
    roots = {"D": ROOT / "logs/strong_baselines/development/c_feature_credit_qmix/seed42/40k",
             "D-Shared": ROOT / "logs/ablations/d_shared_backbone/seed42/40k"}
    points, extras = {}, []
    for variant, root in roots.items():
        manifests = list(root.glob("*/checkpoint_progress/series_manifest.json"))
        if len(manifests) != 1:
            raise ValueError("original reference must have one unambiguous40k series")
        manifest_path = manifests[0]
        manifest = read_json(manifest_path)
        if manifest["training_seed"] != 42 or manifest["episode_count"] != 200 or manifest["network_updates"] != 0:
            raise ValueError("original series protocol differs")
        inventory = manifest["checkpoints"]
        if [p["training_steps"] for p in inventory] != list(range(4000, 40001, 4000)):
            raise ValueError("original series milestone coverage differs")
        points[variant] = {}
        for item in inventory:
            step = item["training_steps"]
            directory = Path(item["path"]).parent.parent / "checkpoint_progress" / f"step_{step:06d}" / item["evaluation_run_id"]
            points[variant][step] = {"episode_metrics": directory / "episode_metrics.jsonl",
                "manifest": directory / "evaluation_manifest.json"}
        extras += [manifest_path, manifest_path.parent / "summary.json"]
    reference = build_reference(points, extra_sources=extras)
    _publish([(path, _json_text(reference))])
    return reference


def load_reference(path):
    reference = read_json(path)
    if reference.get("schema") != "d_lr_original_reference.v1" or reference.get("status") != "PASS":
        raise ValueError("invalid D/D-Shared reference")
    for relative, expected in reference["source_files_sha256"].items():
        if file_sha256(workspace_path(ROOT / relative)) != expected:
            raise ValueError("pinned original artifact changed: " + relative)
    for point in reference["points"].values():
        for variant in ("D", "D-Shared"):
            records = _load_records(ROOT / point[variant]["records_path"])
            validate_records(records, reference["evaluation_seeds"], reference["episode_horizon"])
            if summarize(records) != point[variant]["summary"]:
                raise ValueError("reference summary differs from actual episodes")
    return reference


class DLRProgressRunner:
    def __init__(self, config, audit_directory, *, reference_path=None, device="cpu", production=True):
        config.validate()
        q = config.training.qmix
        if config.mode != "rl" or config.method_id != METHOD or config.seed != 42 or device != "cpu":
            raise ValueError("D-LR requires seed42 training config and CPU frozen evaluation")
        if (q.c_feature_backbone_mode != "dual_private_v1" or getattr(q, "c_feature_optimizer_mode", None) != MODE):
            raise ValueError("D-LR requires explicit dual backbone and Route encoder optimizer mode")
        if production and (q.max_training_environment_steps not in STAGES or q.checkpoint_interval_steps != 4000
                or config.environment.episode_horizon != 500 or tuple(config.evaluation.evaluation_seeds) != SEEDS):
            raise ValueError("D-LR production budget/scenes/interval contract differs")
        self.config, self.production = config, production
        self.audit = workspace_path(audit_directory)
        self.reference_path = workspace_path(reference_path or self.audit / REFERENCE_NAME)
        self.checkpoints = workspace_path(config.artifact_paths()["checkpoint_directory"])
        self.output = workspace_path(Path(config.output.logs_dir) / config.run_id / "checkpoint_progress")

    def _reuse_point(self, receipt_path, step, reference, evaluator):
        receipt = read_json(receipt_path)
        source = source_config({"config_snapshot": receipt["training_config_snapshot"], "config_hash": receipt["config_hash"]})
        if source.config_hash != self.config.config_hash:
            validate_budget_extension(source, self.config)
        if (receipt["status"] != "PASS" or receipt["checkpoint_steps"] != step or receipt["network_updates"] != 0
                or receipt["training_calls"] != 0 or receipt["evaluation_source_sha256"] != evaluator
                or receipt["reference_sha256"] != file_sha256(self.reference_path)
                or receipt["optimizer_mode"] != MODE or receipt["backbone_mode"] != "dual_private_v1"):
            raise ValueError("cached D-LR point source/identity differs")
        # Hash the old checkpoint bytes, but never deserialize its replay/optimizer/model.
        if file_sha256(ROOT / receipt["checkpoint_path"]) != receipt["checkpoint_sha256"]:
            raise ValueError("cached D-LR checkpoint changed")
        for relative, expected in receipt["artifact_sha256"].items():
            if file_sha256(ROOT / relative) != expected:
                raise ValueError("cached D-LR evaluation artifact changed")
        records = _load_records(ROOT / receipt["records_path"])
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        if summarize(records) != receipt["summary"]:
            raise ValueError("cached D-LR summary differs from actual episodes")
        for variant in ("D", "D-Shared"):
            compare_records(records, _load_records(ROOT / reference["points"][str(step)][variant]["records_path"]))
        return receipt, records

    def _new_point(self, step, reference, evaluator):
        q = self.config.training.qmix
        budget = q.max_training_environment_steps
        checkpoint = self.checkpoints / ("final.pt" if step == budget else f"step_{step:06d}.pt")
        before = file_sha256(checkpoint)
        # Preserve the existing series source/counter validation, adding optimizer identity.
        QMIXCheckpointProgressRunner(self.config)._validate_source(checkpoint, step, budget)
        payload = load_checkpoint(checkpoint)
        source = source_config(payload)
        if (source.training.qmix.c_feature_optimizer_mode != MODE
                or source.training.qmix.c_feature_backbone_mode != "dual_private_v1"):
            raise ValueError("checkpoint optimizer/backbone source differs")
        del payload
        output = replace(self.config.output, logs_dir=str(self.output / f"step_{step:06d}"))
        evaluation = replace(self.config, mode="evaluation", launch_profile=None,
            training=replace(self.config.training, formal_rl_enabled=False), output=output)
        with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("frozen evaluation updated parameters")):
            runner = QMIXEvaluationRunner(evaluation, checkpoint, device="cpu",
                checkpoint_purpose="development_checkpoint", expected_training_steps=step)
            flags = [_path_entry_exists(path) for path in runner.artifact_paths().values()]
            if any(flags) and not all(flags):
                raise FileExistsError("incomplete frozen episode group; preserve and inspect")
            if all(flags):
                records = _read_completed(runner)
            else:
                result = runner.run(progress=lambda row: print(json.dumps(row), flush=True))
                records = [episode.artifact_record(runner.run_id) for episode in result["episodes"]]
                _validate_records(evaluation, records, result["aggregate"])
        if read_json(runner.artifact_paths()["manifest"]).get("c_feature_optimizer_mode") != MODE:
            raise ValueError("frozen evaluation optimizer mode differs")
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        for variant in ("D", "D-Shared"):
            compare_records(records, _load_records(ROOT / reference["points"][str(step)][variant]["records_path"]))
        if file_sha256(checkpoint) != before:
            raise ValueError("checkpoint changed during frozen evaluation")
        receipt = {"schema": "d_lr_frozen_point.v1", "status": "PASS", "checkpoint_steps": step,
            "config_hash": self.config.config_hash, "training_config_snapshot": self.config.resolved_dict(),
            "optimizer_mode": MODE, "backbone_mode": "dual_private_v1", "device": "cpu",
            "network_updates": 0, "training_calls": 0, "checkpoint_path": _relative(checkpoint),
            "checkpoint_sha256": before, "reference_sha256": file_sha256(self.reference_path),
            "evaluation_source_sha256": evaluator, "records_path": _relative(runner.artifact_paths()["episodes"]),
            "artifact_sha256": {_relative(p): file_sha256(p) for p in runner.artifact_paths().values()},
            "summary": summarize(records)}
        return receipt, records

    def run_stage(self, until_step):
        q = self.config.training.qmix
        if type(until_step) is not int or until_step != q.max_training_environment_steps:
            raise ValueError("stage endpoint must equal the current training budget")
        if until_step % q.checkpoint_interval_steps:
            raise ValueError("stage endpoint must align with checkpoints")
        reference = load_reference(self.reference_path)
        if (reference["production_protocol"] != self.production or reference["episode_horizon"] != self.config.environment.episode_horizon
                or reference["evaluation_seeds"] != list(self.config.evaluation.evaluation_seeds)):
            raise ValueError("reference protocol differs from current stage")
        evaluator = fingerprints()
        steps = list(range(q.checkpoint_interval_steps, until_step + 1, q.checkpoint_interval_steps))
        previous_budget = until_step - 2 * q.checkpoint_interval_steps
        receipts, record_groups, new, inherited = [], [], [], []
        for step in steps:
            receipt_path = self.audit / "points" / f"step_{step:06d}.json"
            if _path_entry_exists(receipt_path):
                receipt, records = self._reuse_point(receipt_path, step, reference, evaluator)
                inherited.append(step)
            else:
                if step <= previous_budget:
                    raise FileNotFoundError("previous-stage point must be verified before continuation")
                receipt, records = self._new_point(step, reference, evaluator)
                _publish([(receipt_path, _json_text(receipt))])
                new.append(step)
            receipts.append(receipt)
            record_groups.append(records)
        baseline_matches = sum(compare_records(group, record_groups[0]) for group in record_groups[1:])
        rows = []
        for step, receipt in zip(steps, receipts):
            for variant in ("D", "D-Shared", "D-LR"):
                summary = receipt["summary"] if variant == "D-LR" else reference["points"][str(step)][variant]["summary"]
                rows.append({"variant": variant, "training_seed": 42, "training_steps": step, **summary})
        csv_path = workspace_path(Path(self.config.output.dashboard_logs_dir) / "comparison" /
            f"D_DShared_DLR_seed42_through_{until_step}.csv")
        total = sum(len(group) for group in record_groups)
        validation = {"schema": "d_lr_stage_evaluation_validation.v1", "status": "PASS",
            "config_hash": self.config.config_hash, "stage_report_step": until_step, "primary_report_step": 40000,
            "network_updates": 0, "training_calls": 0, "device": "cpu", "total_records": total, "episode_count": total,
            # Logical stage sizes stay stable on a fully cached verification rerun.
            "new_records": 2 * len(self.config.evaluation.evaluation_seeds) * len(method_suite(self.config)),
            "new_checkpoint_steps": [step for step in steps if step > previous_budget],
            "inherited_checkpoint_steps": [step for step in steps if step <= previous_budget],
            "fixed_baseline_repeat_matches": baseline_matches,
            "original_D_fixed_baseline_matches": len(steps) * len(self.config.evaluation.evaluation_seeds) * (len(method_suite(self.config)) - 1),
            "original_DShared_fixed_baseline_matches": len(steps) * len(self.config.evaluation.evaluation_seeds) * (len(method_suite(self.config)) - 1),
            "reference_sha256": file_sha256(self.reference_path),
            "point_receipt_sha256": {_relative(self.audit/"points"/f"step_{step:06d}.json"):
                file_sha256(self.audit/"points"/f"step_{step:06d}.json") for step in steps},
            "evaluation_source_sha256": evaluator, "all_checkpoints_unchanged": True}
        comparison = {"schema": "d_lr_matched_comparison.v1", "status": "PASS", "training_seed": 42,
            "stage_report_step": until_step, "primary_report_step": 40000, "comparison_csv": str(csv_path),
            "rows": rows, "reference_sha256": file_sha256(self.reference_path),
            "claim_boundary": "Single-seed development; fixed40k primary; no best-checkpoint selection or significance claim"}
        stage = self.audit / f"stage_{until_step:06d}"
        _publish([(stage / "03_evaluation_validation.json", _json_text(validation)),
            (stage / "04_comparison.json", _json_text(comparison)), (csv_path, _csv_text(rows))])
        return {"validation": validation, "comparison": comparison, "comparison_csv": str(csv_path),
            "new_checkpoints": len(new), "reused_checkpoints": len(inherited)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--audit-directory", required=True)
    parser.add_argument("--until-step", type=int)
    parser.add_argument("--prepare-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        audit = workspace_path(args.audit_directory)
        if args.prepare_reference:
            prepare_reference(audit / REFERENCE_NAME)
            print(json.dumps({"status": "PASS", "reference": str(audit / REFERENCE_NAME)}), flush=True)
            return 0
        if not args.config or args.until_step is None:
            parser.error("--config and --until-step are required for evaluation")
        result = DLRProgressRunner(load_run_config(args.config), audit).run_stage(args.until_step)
        print(json.dumps({"status": "completed", "network_updates": 0,
            "episode_count": result["validation"]["episode_count"], "comparison_csv": result["comparison_csv"]}), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"D-LR frozen evaluation failed: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
