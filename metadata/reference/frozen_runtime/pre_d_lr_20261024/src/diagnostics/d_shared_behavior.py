"""Offline comparison of saved D / D-Shared frozen evaluation summaries.

No environment, network, checkpoint, optimizer, or random stream is imported.
The persisted QMIX schema omits action and service payloads: their hashes are
identities, never sufficient input for recovering Route or CPU decisions.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
METHOD = "c_feature_credit_qmix"
SCENES = (1042, 1043, 1044, 1045, 1046)
SUITE = (METHOD, "local_only", "heuristic", "random")
ORIGINAL = ("logs/strong_baselines/development/c_feature_credit_qmix/seed42/40k/"
    "c_feature_credit_qmix__remote_stress_v2__seed-42__cfg-c3a332b8ec5f__git-eb1140cefc4a/"
    "checkpoint_progress/step_040000/qmix-eval__f07f3863cc75d1d6")
SHARED = ("logs/ablations/d_shared_backbone/seed42/40k/"
    "c_feature_credit_qmix__remote_stress_v2__seed-42__cfg-0802d2bc56e6__git-eb1140cefc4a/"
    "checkpoint_progress/step_040000/qmix-eval__3ec84f9d644e8fa0")
COUNT_FIELDS = ("generated", "completed", "expired", "truncated", "outage_numerator",
    "outage_denominator", "executor_rejection", "executor_downgrade")
ADD_FIELDS = (*COUNT_FIELDS, "tx_energy_j", "cpu_energy_j", "total_energy_j",
    "completion_component", "expiration_penalty", "workload_penalty", "energy_penalty", "total_reward")
INVARIANTS = ("generated_equals_completed_plus_expired_plus_truncated",
    "total_energy_equals_tx_plus_cpu", "reward_equals_component_identity",
    "workload_bit_conservation", "workload_cycle_conservation")


def _path(path: Path) -> Path:
    """Support existing long Windows source paths without rewriting them."""
    path = path.resolve()
    return Path("\\\\?\\" + str(path)) if path.drive and not str(path).startswith("\\\\?\\") else path


def sha256(path: Path) -> str:
    with _path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(_path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path):
    """Stream existing rows; this function never reconstructs a rollout."""
    with _path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def close(actual, expected, name):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f"{name} differs: {actual!r} / {expected!r}")


def validate_episode(row: dict, manifest: dict) -> None:
    if row.get("evaluation_schema_version") != "formal_evaluation.v1":
        raise ValueError("Unexpected saved episode schema")
    if row.get("evaluation_run_id") != manifest["evaluation_run_id"]:
        raise ValueError("Episode / manifest identity differs")
    if row.get("episode_horizon") != 500:
        raise ValueError("Expected the original 500-slot frozen episode")
    if not all(row.get("invariants", {}).get(name) is True for name in INVARIANTS):
        raise ValueError("Saved episode invariant failed or missing")
    metric = row["metrics"]
    if any(value is not None and (type(value) not in (int, float)
            or not math.isfinite(value)) for value in metric.values()):
        raise ValueError("Nonfinite or nonnumeric metric")
    if any(type(metric[key]) is not int or metric[key] < 0 for key in COUNT_FIELDS):
        raise ValueError("Invalid count metric")
    if metric["generated"] != sum(metric[key] for key in ("completed", "expired", "truncated")):
        raise ValueError("Task outcome conservation differs")
    close(metric["total_energy_j"], metric["cpu_energy_j"] + metric["tx_energy_j"], "energy")
    close(metric["total_reward"], metric["completion_component"] - metric["expiration_penalty"]
        - metric["workload_penalty"] - metric["energy_penalty"], "reward")
    for count_name, ratio_name in (("completed", "completion_ratio"), ("expired", "expiration_ratio"),
                                 ("truncated", "truncation_ratio")):
        close(metric[ratio_name], metric[count_name] / metric["generated"], ratio_name)
    completed = metric["completed"]
    if row["metric_valid_sample_counts"]["completed_task_e2e_delay_s"] != completed:
        raise ValueError("Delay valid count differs")
    if completed:
        close(metric["energy_per_completed_task_j"], metric["total_energy_j"] / completed, "unit energy")
        if metric["completed_task_e2e_delay_s"] is None:
            raise ValueError("Missing completed-task delay")
    elif any(metric[name] is not None for name in ("energy_per_completed_task_j", "completed_task_e2e_delay_s")):
        raise ValueError("Zero-completion energy/delay must be null")


def load_saved_evaluation(directory: Path, *, backbone_mode: str) -> dict:
    manifest = read_json(directory / "evaluation_manifest.json")
    snapshot = read_json(directory.parents[2] / "config_snapshot.yaml")
    if snapshot["_metadata"]["config_hash"] != manifest["source_training_config_hash"]:
        raise ValueError("Training snapshot / evaluation source hash differs")
    # Historical D predates the explicit ablation key. Accept that exact saved
    # default identity only with its actual private-backbone training snapshot.
    source_mode = manifest.get("c_feature_backbone_mode")
    if source_mode is None:
        if (manifest["source_training_config_hash"] != "c3a332b8ec5f7ebb5ef644c9d3cd69f25cca461fcaae794c56e8ab70cb8a8ed3"
                or snapshot["training"]["mappo"]["route_private_backbone"] is not True
                or "c_feature_backbone_mode" in snapshot["training"]["qmix"]):
            raise ValueError("Unknown legacy backbone identity")
        source_mode = "dual_private_v1"
    if (manifest.get("schema") != "qmix_frozen_evaluation.v1"
            or manifest.get("training_steps") != 40000 or manifest.get("training_seed") != 42
            or manifest.get("network_updates") != 0 or manifest.get("exploration") is not False
            or manifest.get("evaluation_purpose") != "development_checkpoint"
            or source_mode != backbone_mode
            or tuple(manifest.get("evaluation_seeds", ())) != SCENES
            or tuple(manifest.get("method_suite", ())) != SUITE):
        raise ValueError("Frozen source identity / budget / backbone / no-update contract differs")
    rows = {}
    for row in read_jsonl(directory / "episode_metrics.jsonl"):
        validate_episode(row, manifest)
        key = (row["evaluation_seed"], row["method_id"])
        if key in rows:
            raise ValueError("Duplicated scene / method identity")
        rows[key] = row
    if set(rows) != {(seed, method) for seed in SCENES for method in SUITE}:
        raise ValueError("Frozen source has missing or extra scene / method rows")
    aggregate = read_json(directory / "aggregate_metrics.json")
    for method in SUITE:
        group = [rows[seed, method] for seed in SCENES]
        pooled = aggregate["methods"][method]["pooled"]
        for name in ("generated", "completed", "expired", "truncated"):
            close(pooled[name], sum(row["metrics"][name] for row in group), "aggregate " + name)
    return {"manifest": manifest, "rows": rows, "aggregate": aggregate,
        "backbone_identity": {"resolved": source_mode, "manifest_value": manifest.get("c_feature_backbone_mode"),
            "source_training_config_hash": manifest["source_training_config_hash"],
            "legacy_private_backbone": snapshot["training"]["mappo"]["route_private_backbone"]}}


def pool_metrics(rows: list[dict]) -> dict:
    result = {name: math.fsum(row["metrics"][name] for row in rows) for name in ADD_FIELDS}
    for name in COUNT_FIELDS:
        result[name] = int(result[name])
    completed = result["completed"]
    result["completion_ratio"] = completed / result["generated"]
    result["energy_per_completed_task_j"] = result["total_energy_j"] / completed if completed else None
    result["completed_task_weighted_e2e_delay_s"] = (math.fsum(
        row["metrics"]["completed"] * row["metrics"]["completed_task_e2e_delay_s"]
        for row in rows if row["metrics"]["completed"]) / completed if completed else None)
    total_slots = sum(row["episode_horizon"] for row in rows)
    result["slot_weighted_backlog_mean_tasks"] = math.fsum(
        row["metrics"]["backlog_mean_tasks"] * row["episode_horizon"] for row in rows) / total_slots
    return result


def compare_saved(original: dict, shared: dict) -> dict:
    """Reduce saved aggregate observations, refusing task-paired inference."""
    scene_rows, delta_rows = [], []
    baseline_matches = 0
    for seed in SCENES:
        left = original["rows"][seed, METHOD]
        right = shared["rows"][seed, METHOD]
        if left["external_trace_sha256"] != right["external_trace_sha256"]:
            raise ValueError("External scenes differ across structures")
        for method in SUITE[1:]:
            old, new = original["rows"][seed, method], shared["rows"][seed, method]
            if any(old[key] != new[key] for key in ("metrics", "action_trace_sha256", "external_trace_sha256")):
                raise ValueError("Fixed baseline differs across structures")
            baseline_matches += 1
        for label, row in (("D", left), ("D-Shared", right)):
            scene_rows.append({"variant": label, "training_seed": 42, "training_steps": 40000,
                "evaluation_seed": seed, "episode_horizon": row["episode_horizon"],
                "external_trace_sha256": row["external_trace_sha256"], **row["metrics"]})
        delta_rows.append({"evaluation_seed": seed, "delta_definition": "D-Shared minus D",
            **{name: (right["metrics"][name] - left["metrics"][name]) for name in left["metrics"]
               if right["metrics"][name] is not None and left["metrics"][name] is not None}})
    pooled = {label: pool_metrics([source["rows"][seed, METHOD] for seed in SCENES])
        for label, source in (("D", original), ("D-Shared", shared))}
    if pooled["D"]["generated"] != 605 or pooled["D-Shared"]["generated"] != 605:
        raise ValueError("Unexpected generated task total")
    return {"scene_rows": scene_rows, "scene_delta_rows": delta_rows, "pooled": pooled,
        "focus_scenes": [row for row in scene_rows if row["evaluation_seed"] in (1044, 1046)],
        "checks": {"episode_records_per_source": 20, "trained_method_scenes_per_source": 5,
            "matching_fixed_baselines": baseline_matches, "matching_external_scenes": 5,
            "task_count_conservation": True, "energy_reward_ratios": True},
        "unavailable": {
            "route_local_remote_defer_counts": "No action payload or Route telemetry persisted; action_trace_sha256 is not a trajectory.",
            "expiration_stages": "No lifecycle rows or terminal_stage persisted.",
            "cpu_busy_idle_and_backlogged_idle_slots": "No CPU slot or served-cycle payload persisted; CPU energy does not identify busy duration.",
            "queue_time_series_or_per_task_waiting": "Only backlog mean / max / final statistics persisted.",
            "rejection_reason_and_affected_task": "Only aggregate executor_rejection count persisted.",
            "matched_task_outcomes": "No task IDs or lifecycle records persisted; matching external hashes cannot recover task outcomes.",
            "task_event_causal_effect": "No credit-disabled or learning-rate-matched frozen counterpart; observational summaries do not identify this effect."},
        "claim_boundary": "Single training seed, five dependent scene trajectories. No new environment steps, evaluation, optimization, or task-paired causal conclusions. Delay compares each policy's completed-task set."}


def csv_text(rows: list[dict]) -> str:
    output = io.StringIO(newline="")
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def analyze_sources(root: Path = ROOT) -> tuple[dict, dict]:
    original_dir, shared_dir = root / ORIGINAL, root / SHARED
    source_paths = [directory / filename for directory in (original_dir, shared_dir)
        for filename in ("evaluation_manifest.json", "episode_metrics.jsonl", "aggregate_metrics.json")]
    source_paths.extend(directory.parents[2] / "config_snapshot.yaml" for directory in (original_dir, shared_dir))
    before = {path.relative_to(root).as_posix(): sha256(path) for path in source_paths}
    original = load_saved_evaluation(original_dir, backbone_mode="dual_private_v1")
    shared = load_saved_evaluation(shared_dir, backbone_mode="shared_single_v1")
    result = compare_saved(original, shared)
    # The historical writer deliberately excludes bulky slot payloads. Preserve
    # this evidence boundary rather than guessing from hashes or energy totals.
    all_rows = [*original["rows"].values(), *shared["rows"].values()]
    unexpected_payloads = {key for row in all_rows for key in row
        if key in {"action_trace", "external_trace", "task_lifecycle", "cpu_slots", "tx_slots", "route_records"}}
    if unexpected_payloads:
        raise ValueError("Source has payloads requiring explicit analysis: " + repr(unexpected_payloads))
    after = {path.relative_to(root).as_posix(): sha256(path) for path in source_paths}
    if before != after:
        raise ValueError("Saved evaluation sources changed while being read")
    evidence = {"schema": "d_shared_saved_behavior_diagnostic.v1", "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "training_steps": 40000,
        "training_seed": 42, "evaluation_seeds": list(SCENES), "source_files_sha256": before,
        "source_files_unchanged_after_read": True, "new_environment_steps": 0,
        "new_evaluation_episodes": 0, "optimizer_updates": 0,
        "backbone_identity": {"D": original["backbone_identity"], "D-Shared": shared["backbone_identity"]},
        "persisted_episode_keys": sorted(set.intersection(*(set(row) for row in all_rows))),
        "evaluation_directory_inventory": {
            "D": sorted(path.name for path in _path(original_dir).iterdir()),
            "D-Shared": sorted(path.name for path in _path(shared_dir).iterdir())},
        "result": result}
    return result, evidence


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-directory", type=Path,
        default=ROOT / "dashboard_logs/diagnostics/d_shared_20261024")
    parser.add_argument("--evidence", type=Path,
        default=ROOT / "metadata/audits/ablations/20261024_d_shared_diagnostics/behavior_validation.json")
    args = parser.parse_args(argv)
    paths = {"scenes": args.output_directory / "D_vs_DShared_40k_scenes.csv",
        "deltas": args.output_directory / "DShared_minus_D_40k_scene_deltas.csv",
        "availability": args.output_directory / "D_40k_behavior_field_availability.csv"}
    for path in (*paths.values(), args.evidence):
        if any(part.lower() in {".agents", "knowledge"} for part in path.resolve().parts):
            raise ValueError("Protected output directory")
        if _path(path).exists():
            raise FileExistsError(f"Preserve existing diagnostic output: {path}")
    result, evidence = analyze_sources(args.root.resolve())
    rows = {"scenes": result["scene_rows"], "deltas": result["scene_delta_rows"],
        "availability": [{"metric": name, "available": False, "value": None, "reason": reason}
            for name, reason in result["unavailable"].items()]}
    for name, path in paths.items():
        _path(path).parent.mkdir(parents=True, exist_ok=True)
        _path(path).write_text(csv_text(rows[name]), encoding="utf-8-sig", newline="")
    evidence["output_files_sha256"] = {str(path.resolve()): sha256(path) for path in paths.values()}
    evidence["diagnostic_source_sha256"] = sha256(Path(__file__))
    _path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
    _path(args.evidence).write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "evidence": str(args.evidence.resolve()),
        "new_environment_steps": 0, "new_evaluation_episodes": 0,
        "pooled": result["pooled"], "unavailable_fields": len(result["unavailable"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
