"""Strict staged C-Shared evaluation and comparison with immutable C records.

Only new checkpoint points construct a frozen actor. Cached points are checked
from their pinned files and checkpoint identity without loading old actors.
This module never constructs a trainer or executes training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from ..artifacts import atomic_write_text_group, _path_entry_exists, _filesystem_path
from ..config import load_run_config, CHECKPOINT_KIND_FINAL_COMPLETED, CHECKPOINT_KIND_PERIODIC_RESUME
from ..models.ca_gat_mappo_checkpoint import load_checkpoint_payload
from ..models.ca_gat_mappo_trainer import CAGATMAPPOTrainer
from .actor_loader import checkpoint_sha256
from .runner import FormalEvaluationRunner, FORMAL_METHOD_SUITE

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (1042, 1043, 1044, 1045, 1046)
STAGES = (8000, 16000, 24000, 32000, 40000)


def read_json(path):
    return json.loads(_filesystem_path(Path(path)).read_text(encoding="utf-8-sig"))


def replace_config(config, **changes):
    """Retain real parsed provenance that dataclasses.replace otherwise drops."""
    result = replace(config, **changes)
    for name in ("source_config_path", "cli_overrides", "interactive_overrides", "git_branch", "git_commit", "git_dirty"):
        object.__setattr__(result, name, getattr(config, name))
    return result


def file_sha256(path):
    with _filesystem_path(Path(path)).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or any(p.lower() in {".agents", "knowledge", ".git"} for p in path.parts):
        raise ValueError("C shared progress paths must stay inside the unprotected workspace")
    return path


def _publish(payloads):
    """Publish once; allow only byte-identical reruns of an entire group."""
    payloads = [(workspace_path(path), text) for path, text in payloads]
    exists = [_path_entry_exists(path) for path, _ in payloads]
    if any(exists):
        if not all(exists) or any(_filesystem_path(path).read_bytes() != text.encode("utf-8") for path, text in payloads):
            raise FileExistsError("existing C shared progress output differs or is incomplete")
        return
    atomic_write_text_group(payloads, group_name="C shared frozen progress")


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _csv_text(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def evaluation_fingerprints():
    names = ("c_shared_progress.py", "runner.py", "actor_loader.py", "metrics.py", "service_telemetry.py")
    paths = [ROOT / "src/evaluation" / name for name in names]
    paths += sorted((ROOT / "src/policies").glob("*.py"))
    paths += sorted((ROOT / "src/env").glob("*.py"))
    paths += sorted((ROOT / "src/models").glob("*.py"))
    paths += [ROOT / "src/config.py"]
    return {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in sorted(set(paths))}


def validate_records(records, seeds, horizon):
    expected = [(method, seed) for seed in seeds for method in FORMAL_METHOD_SUITE]
    if [(row["method_id"], row["evaluation_seed"]) for row in records] != expected:
        raise ValueError("missing, duplicate or reordered method/scene records")
    for row in records:
        m = row["metrics"]
        if row["episode_horizon"] != horizon or any(x is not None and not math.isfinite(float(x)) for x in m.values()):
            raise ValueError("invalid evaluation horizon or nonfinite metric")
        if m["generated"] != sum(m[k] for k in ("completed", "expired", "truncated")):
            raise ValueError("evaluation task conservation failed")
        if not math.isclose(m["total_energy_j"], m["cpu_energy_j"] + m["tx_energy_j"], abs_tol=1e-9):
            raise ValueError("evaluation energy conservation failed")
        if any(not row["invariants"][k] for k in (
            "generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
            "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")):
            raise ValueError("evaluation invariant failed")
    for seed in seeds:
        if len({r["external_trace_sha256"] for r in records if r["evaluation_seed"] == seed}) != 1:
            raise ValueError("method external traces differ")


def summarize(records):
    metrics = [r["metrics"] for r in records if r["method_id"] == "ca_gat_mappo"]
    if not metrics:
        raise ValueError("no learned-policy scene records")
    counts = {k: sum(m[k] for m in metrics) for k in ("generated", "completed", "expired", "truncated")}
    energy = math.fsum(m["total_energy_j"] for m in metrics)
    done = counts["completed"]
    return {**counts, "completion_ratio": done / counts["generated"] if counts["generated"] else None,
        "total_energy_j": energy, "cpu_energy_j": math.fsum(m["cpu_energy_j"] for m in metrics),
        "tx_energy_j": math.fsum(m["tx_energy_j"] for m in metrics),
        "energy_per_completed_task_j": energy / done if done else None,
        "completed_task_weighted_e2e_delay_s": math.fsum(
            (m["completed_task_e2e_delay_s"] or 0) * m["completed"] for m in metrics) / done if done else None,
        "total_reward": math.fsum(m["total_reward"] for m in metrics)}


def compare_records(records, original):
    lookup = {(r["method_id"], r["evaluation_seed"]): r for r in original}
    if len(lookup) != len(original) or set(lookup) != {(r["method_id"], r["evaluation_seed"]) for r in records}:
        raise ValueError("comparison method/scene coverage differs")
    matched = 0
    for row in records:
        old = lookup[row["method_id"], row["evaluation_seed"]]
        if (row["external_trace_sha256"] != old["external_trace_sha256"]
                or row["metrics"]["generated"] != old["metrics"]["generated"]):
            raise ValueError("original C external trace/arrivals differ")
        if row["method_id"] != "ca_gat_mappo":
            if any(row[k] != old[k] for k in ("metrics", "action_trace_sha256", "external_trace_sha256")):
                raise ValueError("original C fixed baseline differs")
            matched += 1
    return matched


def _load_records(path):
    return [json.loads(line) for line in _filesystem_path(Path(path)).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_reference(points, *, seeds=SEEDS, horizon=500, production=True, extra_sources=()):
    """Pin existing episode/manifest/aggregate files, never a model payload."""
    sources = {str(workspace_path(p).relative_to(ROOT).as_posix()): file_sha256(p) for p in extra_sources}
    result = {}
    baseline = None
    for step, point in sorted(points.items()):
        raw, manifest_path = Path(point["episode_metrics"]), Path(point["manifest"])
        records, manifest = _load_records(raw), read_json(manifest_path)
        validate_records(records, seeds, horizon)
        if (manifest["evaluation_run_id"] != records[0]["evaluation_run_id"]
                or manifest["evaluation_seeds"] != list(seeds)
                or manifest["evaluation_device"] != "cpu" or not manifest["masked_argmax"]):
            raise ValueError("original C evaluation protocol differs")
        if baseline is not None:
            compare_records(records, baseline)
        baseline = records
        paths = [raw, manifest_path, raw.parent / "aggregate_metrics.json"]
        for path in paths:
            path = workspace_path(path)
            sources[path.relative_to(ROOT).as_posix()] = file_sha256(path)
        result[str(step)] = {"records_path": raw.resolve().relative_to(ROOT).as_posix(),
            "manifest_path": manifest_path.resolve().relative_to(ROOT).as_posix(),
            "evaluation_run_id": manifest["evaluation_run_id"], "summary": summarize(records)}
        if production and result[str(step)]["summary"]["generated"] != 605:
            raise ValueError("original C production denominator differs from605")
    return {"schema": "c_shared_original_reference.v1", "status": "PASS", "training_seed": 42,
        "evaluation_seeds": list(seeds), "episode_horizon": horizon, "production_protocol": production,
        "points": result, "source_files_sha256": sources,
        "source_boundary": "Existing immutable original-C records only; no checkpoint loading or rerunning"}


def prepare_reference(path):
    from .group_meeting_figures import load_meeting_data
    meeting = load_meeting_data(ROOT)
    points = {r["step"]: r for r in meeting["source_runs"]}
    extra = [ROOT / p for p in meeting["source_hashes"]]
    for step in (36000, 40000):
        receipt_path = ROOT / f"metadata/audits/c40k_progress/20261014_32k40k/C_{step//1000}k_run.json"
        receipt = read_json(receipt_path)
        if receipt["network_updates"] != 0 or receipt["new_episode_count"] != 20:
            raise ValueError("original C evaluation receipt differs")
        artifacts = receipt["evaluation_artifacts"]
        points[step] = {"episode_metrics": next(p for p in artifacts if p.endswith("episode_metrics.jsonl")),
                        "manifest": next(p for p in artifacts if p.endswith("evaluation_manifest.json"))}
        extra.append(receipt_path)
    reference = build_reference(points, extra_sources=extra)
    _publish([(path, _json_text(reference))])
    return reference


def load_reference(path):
    reference = read_json(path)
    if reference.get("schema") != "c_shared_original_reference.v1" or reference.get("status") != "PASS":
        raise ValueError("invalid original C reference")
    for relative, expected in reference["source_files_sha256"].items():
        if file_sha256(workspace_path(ROOT / relative)) != expected:
            raise ValueError("original C pinned artifact changed: " + relative)
    for point in reference["points"].values():
        records = _load_records(ROOT / point["records_path"])
        validate_records(records, reference["evaluation_seeds"], reference["episode_horizon"])
        if summarize(records) != point["summary"]:
            raise ValueError("original C cached summary differs from raw records")
    return reference


class ProgressRunner(FormalEvaluationRunner):
    checkpoint_step = None

    def _run_episode(self, method_id, evaluation_seed, **kwargs):
        result = super()._run_episode(method_id, evaluation_seed, **kwargs)
        print(json.dumps({"checkpoint_steps": self.checkpoint_step, "method_id": method_id,
            "evaluation_seed": evaluation_seed, "completed": result.metrics["completed"],
            "generated": result.metrics["generated"]}), flush=True)
        return result


class CSharedProgressRunner:
    def __init__(self, config, audit_directory, *, reference_path=None, device="cpu"):
        config.validate()
        if config.mode != "rl" or config.method_id != "ca_gat_mappo" or device != "cpu":
            raise ValueError("C shared progress requires training config and CPU frozen evaluation")
        if getattr(config.training.mappo, "c_feature_backbone_mode", None) != "shared_single_v1":
            raise ValueError("C shared progress requires explicit shared backbone mode")
        self.config = config
        self.audit = workspace_path(audit_directory)
        self.reference_path = workspace_path(reference_path or self.audit / "original_C_reference.json")
        self.checkpoints = workspace_path(config.artifact_paths()["checkpoint_directory"])
        self.output = workspace_path(Path(config.output.logs_dir) / config.run_id / "checkpoint_progress")

    def _reuse_point(self, receipt_path, checkpoint, step, fingerprints, reference):
        receipt = read_json(receipt_path)
        if (receipt["status"] != "PASS" or receipt["config_hash"] != self.config.config_hash
                or receipt["checkpoint_steps"] != step or receipt["network_updates"] != 0
                or receipt["training_calls"] != 0 or receipt["evaluation_source_sha256"] != fingerprints
                or receipt["source_checkpoint_sha256"] != checkpoint_sha256(checkpoint)
                or receipt["original_reference_sha256"] != file_sha256(self.reference_path)):
            raise ValueError("cached shared point source/identity differs")
        for relative, expected in receipt["artifact_sha256"].items():
            if file_sha256(workspace_path(ROOT / relative)) != expected:
                raise ValueError("cached shared evaluation artifact changed")
        records = _load_records(ROOT / receipt["records_path"])
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        if summarize(records) != receipt["summary"]:
            raise ValueError("cached shared summary differs from raw records")
        compare_records(records, _load_records(ROOT / reference["points"][str(step)]["records_path"]))
        return receipt, records

    def _new_point(self, checkpoint, step, fingerprints, reference):
        print(json.dumps({"phase": "checkpoint_preflight", "checkpoint_steps": step}), flush=True)
        source_hash = checkpoint_sha256(checkpoint)
        payload = load_checkpoint_payload(checkpoint)
        state = payload["training_state"]
        budget = self.config.training.mappo.max_environment_transitions
        kind = CHECKPOINT_KIND_FINAL_COMPLETED if step == budget else CHECKPOINT_KIND_PERIODIC_RESUME
        if (payload["config_hash"] != self.config.config_hash or payload["checkpoint_kind"] != kind
                or state["collected_environment_transitions"] != step):
            raise ValueError("shared checkpoint budget/config/kind differs")
        del payload
        evaluation = replace_config(self.config, mode="evaluation", launch_profile=None,
            output=replace(self.config.output, logs_dir=str(self.output / f"step_{step:06d}")))
        runner = ProgressRunner(evaluation, checkpoint, evaluation_device="cpu", collect_route_telemetry=False,
            collect_service_telemetry=True, development_checkpoint=True)
        runner.checkpoint_step = step
        if runner.loaded_actor.source_checkpoint_sha256 != source_hash:
            raise ValueError("shared checkpoint changed during preflight")
        with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("frozen evaluation attempted update")) as adam, \
                patch.object(CAGATMAPPOTrainer, "_run", side_effect=AssertionError("frozen evaluation attempted training")) as train:
            result = runner.run()
        records = [e.artifact_record(result.evaluation_run_id) for e in result.episodes]
        validate_records(records, self.config.evaluation.evaluation_seeds, self.config.environment.episode_horizon)
        matches = compare_records(records, _load_records(ROOT / reference["points"][str(step)]["records_path"]))
        if checkpoint_sha256(checkpoint) != source_hash or evaluation_fingerprints() != fingerprints:
            raise ValueError("shared checkpoint/evaluator changed during evaluation")
        artifacts = [*result.artifacts, *result.service_diagnostic_artifacts]
        records_path = next(p for p in result.artifacts if p.endswith("episode_metrics.jsonl"))
        receipt = {"schema": "c_shared_frozen_point.v1", "status": "PASS", "checkpoint_steps": step,
            "training_seed": self.config.seed, "config_hash": self.config.config_hash,
            "source_checkpoint_path": str(checkpoint), "source_checkpoint_sha256": source_hash,
            "source_checkpoint_kind": kind, "evaluation_run_id": result.evaluation_run_id,
            "evaluation_config_sha256": runner.evaluation_config_sha256, "evaluation_device": "cpu",
            "evaluation_purpose": "development_service_diagnostic", "network_updates": adam.call_count,
            "training_calls": train.call_count, "new_episode_count": len(records), "original_C_fixed_baseline_matches": matches,
            "evaluation_source_sha256": fingerprints, "original_reference_sha256": file_sha256(self.reference_path),
            "records_path": workspace_path(records_path).relative_to(ROOT).as_posix(), "summary": summarize(records),
            "artifact_sha256": {workspace_path(p).relative_to(ROOT).as_posix(): file_sha256(p) for p in artifacts}}
        return receipt, records

    def run_stage(self, until_step, *, reuse_completed=True):
        config = self.config
        interval = config.training.mappo.checkpoint_interval_steps
        budget = config.training.mappo.max_environment_transitions
        if type(until_step) is not int or until_step <= 0 or until_step > budget or until_step % interval:
            raise ValueError("stage endpoint must be an available checkpoint interval within budget")
        reference = load_reference(self.reference_path)
        if (reference["training_seed"] != config.seed or reference["evaluation_seeds"] != list(config.evaluation.evaluation_seeds)
                or reference["episode_horizon"] != config.environment.episode_horizon):
            raise ValueError("reference and shared evaluation protocol differ")
        steps = list(range(interval, until_step + 1, interval))
        if any(str(step) not in reference["points"] for step in steps):
            raise ValueError("original C reference is missing a checkpoint point")
        fingerprints = evaluation_fingerprints()
        receipts, rows, baseline = [], [], None
        reused = baseline_repeats = 0
        for step in steps:
            checkpoint = self.checkpoints / ("final.pt" if step == budget else f"step_{step}.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError("finish the requested shared training stage first: " + str(checkpoint))
            receipt_path = self.audit / "points" / f"step_{step:06d}.json"
            if receipt_path.exists():
                if not reuse_completed:
                    raise FileExistsError("shared point already evaluated; explicit reuse is required")
                receipt, records = self._reuse_point(receipt_path, checkpoint, step, fingerprints, reference)
                reused += 1
                reused_point = True
            else:
                receipt, records = self._new_point(checkpoint, step, fingerprints, reference)
                _publish([(receipt_path, _json_text(receipt))])
                reused_point = False
            if baseline is not None:
                baseline_repeats += compare_records(records, baseline)
            baseline = records
            receipts.append(receipt)
            rows.extend([{"variant": "C", "training_seed": config.seed, "training_steps": step,
                **reference["points"][str(step)]["summary"]},
                {"variant": "C-Shared", "training_seed": config.seed, "training_steps": step, **receipt["summary"]}])
            print(json.dumps({"checkpoint_finished": step, "reused": reused_point}), flush=True)
        load_reference(self.reference_path)
        if evaluation_fingerprints() != fingerprints:
            raise ValueError("C shared evaluator changed during stage")
        stage = self.audit / f"stage_{until_step:06d}"
        csv_path = Path(config.output.dashboard_logs_dir) / "comparison" / f"C_vs_CShared_seed{config.seed}_through_{until_step}.csv"
        validation = {"schema": "c_shared_stage_validation.v1", "status": "PASS", "until_step": until_step,
            "config_hash": config.config_hash, "evaluation_source_sha256": fingerprints,
            "checkpoint_count": len(steps), "episode_count": len(steps) * len(FORMAL_METHOD_SUITE) * len(config.evaluation.evaluation_seeds),
            "network_updates": 0, "training_calls": 0, "fixed_baseline_repeat_matches": baseline_repeats,
            "original_C_fixed_baseline_matches": sum(r["original_C_fixed_baseline_matches"] for r in receipts),
            "source_checkpoint_unchanged": True, "point_receipt_sha256": {
                str(step): file_sha256(self.audit / "points" / f"step_{step:06d}.json") for step in steps}}
        comparison = {"schema": "c_shared_matched_comparison.v1", "status": "PASS", "training_seed": config.seed,
            "until_step": until_step, "primary_endpoint": budget, "evaluation_seeds": list(config.evaluation.evaluation_seeds),
            "rows": rows, "original_reference_sha256": file_sha256(self.reference_path),
            "claim_boundary": "Single-seed development; fixed40k primary endpoint; no best-checkpoint selection"}
        _publish([(stage / "evaluation_validation.json", _json_text(validation)),
                  (stage / "comparison.json", _json_text(comparison)), (csv_path, _csv_text(rows))])
        return {"status": "PASS", "until_step": until_step, "reused_checkpoints": reused,
            "new_checkpoints": len(steps) - reused, "validation": validation, "comparison": comparison,
            "comparison_csv": str(workspace_path(csv_path)), "stage_directory": str(stage)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--audit-directory", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--prepare-reference", action="store_true")
    parser.add_argument("--until-step", type=int)
    parser.add_argument("--reuse-completed", action="store_true")
    args = parser.parse_args(argv)
    reference = Path(args.reference) if args.reference else Path(args.audit_directory) / "original_C_reference.json"
    torch.set_num_threads(1)
    try:
        if args.prepare_reference:
            result = prepare_reference(reference)
            print(json.dumps({"status": result["status"], "reference_points": len(result["points"]),
                "reference": str(reference)}, ensure_ascii=False), flush=True)
            return 0
        if not args.config or args.until_step not in STAGES:
            parser.error("production evaluation requires --config and a stage8k/16k/24k/32k/40k --until-step")
        result = CSharedProgressRunner(load_run_config(args.config), args.audit_directory, reference_path=reference).run_stage(
            args.until_step, reuse_completed=args.reuse_completed)
        print(json.dumps({k: result[k] for k in ("status", "until_step", "new_checkpoints", "reused_checkpoints", "comparison_csv", "stage_directory")}), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
