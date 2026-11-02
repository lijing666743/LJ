"""Four-cell arithmetic, explicit missingness and no-payload cache reuse."""
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from src.config import load_run_config
from src.evaluation import d_route_event_progress as progress

PROFILES = progress.ROOT / "experiments/ablations/d-route-event/configs"


def test_four_cell_interaction_and_missing_values_are_not_predictions():
    rows = [{"variant": name, "training_steps": 40000, "completed": count}
            for name, count in [("D", 10), ("D-Shared", 15), ("D−Event", 8), ("Shared−Event", 11)]]
    result = progress.interaction_at_step(rows, 40000)
    assert result["event_benefit_D_completed"] == 2
    assert result["event_benefit_Shared_completed"] == 4
    assert result["shared_minus_dual_event_benefit_interaction_completed"] == 2
    incomplete = progress.interaction_at_step(rows[:-1], 40000)
    assert incomplete == {"status": "incomplete", "training_steps": 40000, "missing_variants": ["Shared−Event"]}


@pytest.mark.parametrize("variant", ["d-event-off", "shared-event-off"])
def test_event_evaluation_rejects_on_and_lr_control(variant):
    config = load_run_config(PROFILES / f"{variant}-seed42-8k.json")
    progress.validate_event_config(config, variant)
    with pytest.raises(ValueError, match="event-off"):
        progress.validate_event_config(replace(config, training=replace(config.training,
            qmix=replace(config.training.qmix, route_event_supervision_mode="event_q_on_v1"))), variant)
    with pytest.raises(ValueError, match="event-off"):
        progress.validate_event_config(replace(config, training=replace(config.training,
            qmix=replace(config.training.qmix, c_feature_optimizer_mode="route_encoder_base_v1"))), variant)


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
    config = load_run_config(PROFILES / "d-event-off-seed42-engineering-256.json")
    runner = progress.DRouteEventProgressRunner(config, tmp_path, "d-event-off", production=False)
    reference_path = tmp_path / progress.REFERENCE_NAME
    reference_path.write_text("test-only reference fixture\n", encoding="utf8")
    checkpoint, raw = tmp_path / "cached_fixture.pt", tmp_path / "fixture_records.jsonl"
    checkpoint.write_bytes(b"test-only bytes; never a real model")
    records = fixture_records(config)
    raw.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
    telemetry = tmp_path / "fixture_telemetry.jsonl"
    passive = [{"schema": "qmix_event_off_factual_telemetry.v1", "method_id": progress.METHOD,
        "evaluation_seed": seed, "evaluation_run_id": "test-only-id", "route_event_supervision_mode": "event_q_off_v1",
        "external_trace_sha256": str(seed), "action_trace_sha256": "test-only", "hidden_trace_sha256": "test-only-hidden",
        "network_updates": 0, "slots": config.environment.episode_horizon, "generated": 0, "tasks": [],
        "outcomes": {"DONE": 0, "EXPIRED": 0, "TRUNCATED": 0}, "cpu_energy_j": 0.0, "tx_energy_j": 0.0,
        "route_active_decisions": 0, "route_decisions": [], "unique_route_tasks": 0,
        "local_bindings": 0, "defer_decisions": 0, "remote_bindings": 0, "cpu_slots": [], "tx_slots": []}
        for seed in config.evaluation.evaluation_seeds]
    telemetry.write_text("".join(json.dumps(row) + "\n" for row in passive), encoding="utf8")
    manifest_path = tmp_path / "fixture_manifest.json"
    manifest = {"route_event_supervision_mode": "event_q_off_v1", "event_telemetry": {
        "scope": "learned_policy_only_passive_existing_forward_and_environment_state",
        "path": str(telemetry), "sha256": progress.file_sha256(telemetry), "episode_count": 5}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    source = progress._relative(raw)
    reference = {"points": {"128": {name: {"records_path": source} for name in ("D", "D-Shared")}}}
    evaluator = {"test-only": "identity"}
    receipt = {"schema": "d_route_event_frozen_point.v1", "status": "PASS", "variant": "d-event-off",
        "checkpoint_steps": 128, "config_hash": config.config_hash, "training_config_snapshot": config.resolved_dict(),
        "event_mode": "event_q_off_v1", "network_updates": 0, "training_calls": 0,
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
        actual, loaded = runner._reuse_point(receipt_path, 128, reference, evaluator, "d-event-off")
    assert actual["summary"] == receipt["summary"]
    assert loaded == records
    checkpoint.write_bytes(b"changed test-only bytes")
    with pytest.raises(ValueError, match="checkpoint changed"):
        runner._reuse_point(receipt_path, 128, reference, evaluator, "d-event-off")


def test_stage_endpoint_cannot_expand_budget_or_skip_previous_points(tmp_path):
    config = load_run_config(PROFILES / "shared-event-off-seed42-8k.json")
    runner = progress.DRouteEventProgressRunner(config, tmp_path, "shared-event-off")
    with pytest.raises(ValueError, match="current full checkpoint budget"):
        runner.run_stage(16000)


def test_missing_prior_stage_never_loads_an_actor_or_runs_environment(tmp_path):
    config = load_run_config(PROFILES / "shared-event-off-seed42-16k.json")
    runner = progress.DRouteEventProgressRunner(config, tmp_path, "shared-event-off")
    reference = {"production_protocol": True, "episode_horizon": 500,
                 "evaluation_seeds": list(config.evaluation.evaluation_seeds)}
    with patch.object(progress, "load_reference", return_value=reference), \
         patch.object(progress, "fingerprints", return_value={}), \
         patch.object(runner, "_new_point", side_effect=AssertionError("must not run an earlier point")):
        with pytest.raises(FileNotFoundError, match="earlier event stage"):
            runner.run_stage(16000)
