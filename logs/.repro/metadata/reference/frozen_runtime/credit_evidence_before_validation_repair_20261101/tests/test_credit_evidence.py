"""Identity, pairing, immutable caching and no-retry tests for the evidence wave."""
import copy
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import load_run_config
from src.training import credit_evidence_protocol as protocol
from src.training import credit_evidence_campaign as campaign
from src.training.credit_evidence_validation import validate_history
from src.training.d_lr_campaign import digest, publish


def record(seed=7, trace="exogenous", done=3, energy=2.):
    return {"evaluation_seed": seed, "method_id": "c_feature_credit_qmix", "episode_horizon": 500,
            "external_trace_sha256": trace, "invariants": {**{key: True for key in (
                "generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
                "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")},
                "energy_identity_error": 0., "reward_identity_error": 0.},
            "metrics": {"generated": 5, "completed": done, "expired": 1, "truncated": 4-done,
                        "total_energy_j": energy, "cpu_energy_j": energy-0.1, "tx_energy_j": 0.1,
                        "completed_task_e2e_delay_s": 0.4}}


def test_scene_preregistration_is_disjoint():
    protocol.validate_scenes(protocol.SCENES, {42, 43, 1042, 1046})
    with pytest.raises(ValueError, match="overlaps"):
        protocol.validate_scenes(protocol.SCENES, {protocol.SCENES[0]})


@pytest.mark.parametrize("scenes", [list(range(19)), [1]*20, [False, *range(1,20)]])
def test_invalid_scene_sets_rejected(scenes):
    with pytest.raises(ValueError):
        protocol.validate_scenes(scenes, set())


@pytest.mark.parametrize("arm", list(protocol.MODES))
def test_actual_production_single_intervention(arm):
    c = load_run_config(protocol.PROFILES / f"{arm}-seed43-40k.json")
    protocol.validate_config(c, arm)
    for wrong in (replace(c, seed=42), replace(c, training=replace(c.training,
            qmix=replace(c.training.qmix, route_event_supervision_mode="event_q_off_v1"))),
            replace(c, environment=replace(c.environment, fixed_csi_aoi_slots=0))):
        with pytest.raises(ValueError):
            protocol.validate_config(wrong, arm)


def test_actual_trace_pairing_required_even_when_counts_equal():
    protocol.validate_pair_records({"a": [record()], "b": [record(done=2)]}, [7], 500)
    with pytest.raises(ValueError, match="exogenous"):
        protocol.validate_pair_records({"a": [record()], "b": [record(trace="different")]}, [7], 500)


def test_metric_conservation_and_coverage():
    broken = record()
    broken["metrics"]["generated"] += 1
    with pytest.raises(ValueError, match="conservation"):
        protocol.validate_pair_records({"a": [broken]}, [7], 500)
    with pytest.raises(ValueError, match="coverage"):
        protocol.validate_pair_records({"a": [record(), record()]}, [7], 500)


def test_pooled_energy_and_completion_weighted_delay():
    a, b = record(done=3, energy=9), record(seed=8, done=1, energy=1)
    b["metrics"]["completed_task_e2e_delay_s"] = 2.
    summary = protocol.summarize([a, b])
    assert summary["energy_per_completed_task_j"] == 2.5
    assert summary["completed_task_weighted_e2e_delay_s"] == pytest.approx(0.8)
    assert summary["completion_ratio"] == 0.4


@pytest.mark.parametrize("status", ["running", "failed", "completed", "implementing"])
def test_no_duplicate_or_failure_restart(tmp_path, status):
    publish(tmp_path / "run_state.json", {"status": status, "campaign_started": True})
    with patch.object(campaign, "check_preflight"), patch.object(campaign, "run_logged", side_effect=AssertionError("No restart")):
        with pytest.raises(ValueError, match="already started"):
            campaign.run_campaign(tmp_path)


def test_cache_rechecks_saved_records_without_model_loading(tmp_path):
    checkpoint = tmp_path / "explicit_test_checkpoint.bin"
    checkpoint.write_bytes(b"test fixture, not a model")
    output = tmp_path / "evaluation"
    output.mkdir()
    rows = [record()]
    raw = output / "episodes.jsonl"
    raw.write_text(json.dumps(rows[0])+"\n", encoding="utf-8")
    job_path = tmp_path / "job.json"
    job = {"label": "test", "output": str(output), "job_path": str(job_path), "checkpoint": str(checkpoint), "scenes": [7], "horizon": 500}
    publish(job_path, job)
    receipt = {"status": "PASS", "job_sha256": digest(job_path), "checkpoint_sha256": digest(checkpoint),
        "network_updates": 0, "training_calls": 0, "summary": protocol.summarize(rows), "artifacts_sha256": {str(raw): digest(raw)}}
    publish(output / "validation.json", receipt)
    with patch("torch.load", side_effect=AssertionError("Cache loaded a model")), patch.object(campaign, "run_logged", side_effect=AssertionError("Cache simulated")):
        assert campaign.run_job(job_path, None, None)[0] == rows
    raw.write_text(raw.read_text(encoding="utf-8")+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed"):
        protocol.read_verified_result(job)


def test_wrong_training_seed_detected_in_actual_history():
    c = load_run_config(protocol.PROFILES / "engineering-responsibility-cpu-64.json")
    from src.env.randomness import derive_training_episode_seed
    # Zero-update warmup boundary exercises identity without inventing a training result.
    c = replace(c, training=replace(c.training, qmix=replace(c.training.qmix, sequence_batch_size=100)))
    episodes = [{"episode": i, "epoch": i+1, "seed": 43, "environment_steps": (i+1)*16,
                 "environment_seed": derive_training_episode_seed(43, i), "c_feature_backbone_mode": "shared_single_v1"} for i in range(4)]
    validate_history({"episodes": episodes, "updates": []}, c, 64)
    episodes[0]["seed"] = 42
    with pytest.raises(ValueError, match="seed"):
        validate_history({"episodes": episodes, "updates": []}, c, 64)


def test_original_on_missing_new_telemetry_stays_missing():
    import torch
    from src.training.credit_evidence_validation import validate_credit
    c = load_run_config(protocol.PROFILES / "engineering-responsibility-cpu-64.json")
    sequence = {"hidden": torch.zeros(1, 128), "target_hidden": torch.zeros(1, 128),
                "reward": torch.zeros(4), "state": torch.zeros(1)}
    records = [{"slot": i, "global_step": i, "agent_reward": [0.]*4, "team_reward": 0.} for i in range(16)]
    data = {"replay": {"capacity": c.training.qmix.replay_capacity_sequences, "cursor": 4,
        "sequences": [sequence]*4, "credit_records": {0: records}},
        "updates": [{"route_credit_samples": 0, "task_value_samples": 0, "tx_pair_samples": 0}],
        "credit_collection_state": {"pair_count": 0, "total_shadow_steps": 0}}
    result = validate_credit(data, c, 16)
    assert result["sample_uses_in_updates_not_unique_labels"]["responsibility_label_samples"] is None
