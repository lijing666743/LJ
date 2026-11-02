"""Saved TX cache invariants and source identity, with test-only fixtures."""
from dataclasses import replace
import json
from unittest.mock import patch
import pytest
from src.config import load_run_config
from src.evaluation import d_responsibility_progress as progress
PROFILES=progress.ROOT/"experiments/ablations/d-responsibility/configs"

def fixture_records(config):
    # Isolated invariant fixtures, never used as experiment output or results.
    invariant_keys = ("generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
        "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")
    return [{"method_id": method, "evaluation_seed": seed, "evaluation_run_id": "test-only-id",
        "episode_horizon": config.environment.episode_horizon,
        "external_trace_sha256": str(seed), "action_trace_sha256": "test-only", "hidden_trace_sha256": "test-only-hidden",
        "invariants": dict.fromkeys(invariant_keys, True),
        "metrics": {"generated": 0, "completed": 0, "expired": 0, "truncated": 0, "total_energy_j": 0.0,
                    "cpu_energy_j": 0.0, "tx_energy_j": 0.0, "completed_task_e2e_delay_s": None, "total_reward": 0.0}}
        for seed in config.evaluation.evaluation_seeds for method in (progress.METHOD, "local_only", "heuristic", "random")]


def test_cached_points_check_files_and_records_without_model_deserialization(tmp_path):
    config = load_run_config(PROFILES / "engineering-256.json")
    runner = progress.DResponsibilityProgressRunner(config, tmp_path, "d-responsibility-off", production=False)
    reference_path = tmp_path / progress.REFERENCE_NAME
    reference_path.write_text("test-only reference fixture\n", encoding="utf8")
    checkpoint, raw = tmp_path / "cached_fixture.pt", tmp_path / "fixture_records.jsonl"
    checkpoint.write_bytes(b"test-only bytes; never a real model")
    records = fixture_records(config)
    raw.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
    telemetry = tmp_path / "fixture_telemetry.jsonl"
    passive = [{"schema": "qmix_responsibility_off_factual_telemetry.v1", "method_id": progress.METHOD,
        "evaluation_seed": seed, "evaluation_run_id": "test-only-id", "route_event_supervision_mode": "event_q_on_v1", "responsibility_td_supervision_mode": "responsibility_td_off_v1", "tx_pair_supervision_mode": "paired_q_on_v1",
        "external_trace_sha256": str(seed), "action_trace_sha256": "test-only", "hidden_trace_sha256": "test-only-hidden",
        "network_updates": 0, "slots": config.environment.episode_horizon, "generated": 0, "tasks": [],
        "outcomes": {"DONE": 0, "EXPIRED": 0, "TRUNCATED": 0}, "cpu_energy_j": 0.0, "tx_energy_j": 0.0,
        "route_active_decisions": 0, "route_decisions": [], "unique_route_tasks": 0,
        "local_bindings": 0, "defer_decisions": 0, "remote_bindings": 0, "cpu_slots": [], "tx_slots": []}
        for seed in config.evaluation.evaluation_seeds]
    telemetry.write_text("".join(json.dumps(row) + "\n" for row in passive), encoding="utf8")
    manifest_path = tmp_path / "fixture_manifest.json"
    manifest = {"route_event_supervision_mode": "event_q_on_v1", "responsibility_td_supervision_mode": "responsibility_td_off_v1", "tx_pair_supervision_mode": "paired_q_on_v1", "responsibility_telemetry": {
        "scope": "learned_policy_only_passive_existing_forward_and_environment_state",
        "path": str(telemetry), "sha256": progress.file_sha256(telemetry), "episode_count": 5}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    source = progress._relative(raw)
    reference = {"points": {"128": {name: {"records_path": source} for name in ("D",)}}}
    evaluator = {"test-only": "identity"}
    receipt = {"schema": "d_responsibility_frozen_point.v1", "status": "PASS", "variant": "d-responsibility-off",
        "checkpoint_steps": 128, "config_hash": config.config_hash, "training_config_snapshot": config.resolved_dict(),
        "event_mode": "event_q_on_v1", "responsibility_mode": "responsibility_td_off_v1", "network_updates": 0, "training_calls": 0,
        "backbone_mode": "dual_private_v1", "optimizer_mode": "legacy_route_scaled_v1",
        "evaluation_source_sha256": evaluator, "reference_sha256": progress.file_sha256(reference_path),
        "checkpoint_path": progress._relative(checkpoint), "checkpoint_sha256": progress.file_sha256(checkpoint),
        "artifact_sha256": {source: progress.file_sha256(raw), progress._relative(telemetry): progress.file_sha256(telemetry),
                            progress._relative(manifest_path): progress.file_sha256(manifest_path)},
        "records_path": source, "manifest_path": progress._relative(manifest_path),
        "telemetry_validation": progress.validate_saved_telemetry(manifest, records),
        "summary": progress.summarize(records)}
    receipt_path = tmp_path / "point_fixture.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf8")
    with patch("torch.load", side_effect=AssertionError("cached replay/model must not load")), \
         patch.object(progress, "QMIXEvaluationRunner", side_effect=AssertionError("cached environment must not run")):
        actual, loaded = runner._reuse_point(receipt_path, 128, reference, evaluator, "d-responsibility-off")
    assert actual["summary"] == receipt["summary"]
    assert loaded == records
    checkpoint.write_bytes(b"changed test-only bytes")
    with pytest.raises(ValueError, match="checkpoint changed"):
        runner._reuse_point(receipt_path, 128, reference, evaluator, "d-responsibility-off")


def test_pooled_pair_difference_and_missing_cells():
    rows=[{"variant":name,"training_steps":40000,"generated":605,"completed":done,"completion_ratio":done/605,"total_energy_j":energy,"energy_per_completed_task_j":energy/done,"completed_task_weighted_e2e_delay_s":delay} for name,done,energy,delay in [("D",400,180.,.4),("D−Responsibility",390,175.,.42)]]
    result=progress.paired_difference_at_step(rows,40000)["off_minus_on"]
    assert result["completed"]==-10 and result["total_energy_j"]==-5
    assert result["energy_per_completed_task_j"]==pytest.approx(175/390-180/400)
    with pytest.raises(ValueError):progress.paired_difference_at_step(rows[:1],40000)
    with pytest.raises(ValueError):progress.paired_difference_at_step(rows+[rows[0]],40000)
