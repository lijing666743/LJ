"""Budget, ownership, restoration and artifact guards for the D LR campaign."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.training import d_lr_campaign as campaign

# Use the existing immutable configuration snapshot for this retired campaign.
FROZEN_PROFILES = (campaign.ROOT / 'metadata/reference/frozen_runtime/credit_evidence_20261031'
                   / campaign.PROFILE_DIRECTORY)


@pytest.fixture(scope="module")
def configurations():
    return campaign.load_campaign_configs(FROZEN_PROFILES)


def test_five_stages_are_only_budget_and_output_extensions(configurations):
    from src.models.qmix_continuation import validate_budget_extension
    assert list(configurations) == [8000, 16000, 24000, 32000, 40000]
    previous = None
    for step, (_, config) in configurations.items():
        campaign.validate_campaign_config(config, step)
        if previous is not None:
            validate_budget_extension(previous, config)
        previous = config
    assert campaign.expected_updates(previous, 40000) == 1249
    assert [campaign.expected_updates(previous, step) for step in campaign.STAGES] == [225, 481, 737, 993, 1249]


@pytest.mark.parametrize("field,value", [("max_training_environment_steps", 48000),
    ("c_feature_backbone_mode", "shared_single_v1"), ("c_feature_optimizer_mode", "legacy_route_scaled_v1"),
    ("sequence_batch_size", 16)])
def test_changed_budget_structure_optimizer_or_collection_is_rejected(configurations, field, value):
    config = configurations[8000][1]
    altered = replace(config, training=replace(config.training, qmix=replace(config.training.qmix, **{field: value})))
    with pytest.raises(ValueError, match="authorized"):
        campaign.validate_campaign_config(altered, 8000)


def test_additional_seed_cpu_or_unisolated_path_are_rejected(configurations):
    config = configurations[8000][1]
    alternatives = [replace(config, seed=43),
        replace(config, training=replace(config.training, mappo=replace(config.training.mappo, training_device="cpu"))),
        replace(config, output=replace(config.output, logs_dir="logs/original_D"))]
    for altered in alternatives:
        with pytest.raises(ValueError):
            campaign.validate_campaign_config(altered, 8000)


def test_preflight_failure_never_starts_a_child(configurations, tmp_path):
    (tmp_path / "01_preflight.json").write_text(json.dumps({"status": "FAIL"}), encoding="utf-8")
    with patch("subprocess.Popen", side_effect=AssertionError("must not launch")):
        with pytest.raises(ValueError, match="preflight"):
            campaign.check_preflight(configurations, tmp_path)


def test_protected_paths_and_nonfinite_tensor_are_rejected():
    for path in (campaign.ROOT / ".agents/forbidden", campaign.ROOT / "knowledge/forbidden", campaign.ROOT.parent / "outside"):
        with pytest.raises(ValueError, match="workspace"):
            campaign.workspace_path(path)
    with pytest.raises(ValueError, match="nonfinite"):
        campaign.finite_tensors({"online": torch.tensor([float("nan")])})
    assert campaign.finite_tensors({"online": torch.ones(3)}) == 1


@pytest.mark.parametrize("status", ["completed", "failed", "running"])
def test_previously_started_campaign_is_not_overwritten(configurations, tmp_path, status):
    state = tmp_path / "run_state.json"
    state.write_text(json.dumps({"status": status, "phase": status}), encoding="utf-8")
    original = state.read_bytes()
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "workspace_path", side_effect=lambda p: Path(p).resolve()), \
         patch.object(campaign, "run_logged", side_effect=AssertionError("duplicate training")):
        with pytest.raises(ValueError, match="already started"):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    assert state.read_bytes() == original
    assert not (tmp_path / "campaign.lock").exists()


def test_live_unique_lock_is_preserved(configurations, tmp_path):
    lock = tmp_path / "campaign.lock"
    lock.write_text("owned by existing supervisor", encoding="utf-8")
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "workspace_path", side_effect=lambda p: Path(p).resolve()):
        with pytest.raises(FileExistsError):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    assert lock.read_text(encoding="utf-8") == "owned by existing supervisor"


def resume_proof(**changes):
    result = {"source_steps": 8000, "source_optimizer_updates": 225, "target_steps": 16000,
        "environment_steps_executed": 0, "optimizer_updates_executed": 0,
        "replayed_environment_steps": 0, "full_state_sha256": "a" * 64}
    result.update(changes)
    return "status=completed\nQMIX resume_check_passed: " + json.dumps(result) + "\n"


@pytest.mark.parametrize("changes", [{"replayed_environment_steps": 1}, {"optimizer_updates_executed": 1},
    {"environment_steps_executed": 1}, {"source_optimizer_updates": 224}, {"full_state_sha256": "missing"}])
def test_resume_requires_exact_zero_replay_and_complete_state(changes):
    with pytest.raises(ValueError, match="restoration"):
        campaign.parse_resume_check(resume_proof(**changes), source_steps=8000, source_updates=225, target_steps=16000)
    assert campaign.parse_resume_check(resume_proof(), source_steps=8000, source_updates=225, target_steps=16000)["status"] == "PASS"


def test_missing_resume_verification_is_rejected():
    with pytest.raises(ValueError, match="success verification"):
        campaign.parse_resume_check("status=completed\n", source_steps=8000, source_updates=225, target_steps=16000)


def test_csv_jsonl_and_checkpoint_must_match(tmp_path):
    rows = [{"epoch": 1, "loss": None, "reward": -1.5}, {"epoch": 2, "loss": 0.2, "reward": 1.0}]
    csv_path, raw = tmp_path / "metrics.csv", tmp_path / "metrics.jsonl"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert campaign.validate_training_csv(csv_path, raw, rows)["json_csv_checkpoint_history_match"]
    raw.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row count"):
        campaign.validate_training_csv(csv_path, raw, rows)


def test_saved_adam_rates_and_parameter_membership_are_checked():
    from src.models.qmix_trainer import QMIXTrainer
    config = load_run_config(FROZEN_PROFILES / "d-lr-seed42-engineering-256.json")
    trainer = QMIXTrainer(config)
    # Synthetic test-only gradients create genuine Adam moments without any
    # environmental rollout or claim of scientific training performance.
    for parameter in trainer.learner.online.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.learner.optimizer.step()
    trainer.learner.updates = 1
    data = trainer.payload("periodic")
    manifest = campaign.validate_optimizer(data, config)
    assert manifest[0]["lr"] == 0.0003
    assert manifest[1]["lr"] == pytest.approx(0.00003)
    data["optimizer"]["param_groups"][0]["lr"] = 0.00003
    with pytest.raises(ValueError, match="rate"):
        campaign.validate_optimizer(data, config)


def test_stage_pipeline_orders_evaluation_before_next_continuation(configurations, tmp_path):
    audit = tmp_path / "audit"
    audit.mkdir()
    state_path = audit / "run_state.json"
    state_path.write_text(json.dumps({"status": "ready"}), encoding="utf-8")
    calls = []

    def fake_run(arguments, log, state, *, config=None):
        if "--check-resume" in arguments:
            assert "--extend-training-budget" in arguments
            step = int(configurations_by_path[arguments[2]])
            calls.append(("resume", step))
            proof = {"source_steps": step - 8000, "source_optimizer_updates": campaign.expected_updates(configurations[step][1], step - 8000),
                "target_steps": step, "environment_steps_executed": 0, "optimizer_updates_executed": 0,
                "replayed_environment_steps": 0, "full_state_sha256": "a" * 64}
            return "QMIX resume_check_passed: " + json.dumps(proof) + "\n"
        if config is not None:
            step = config.training.qmix.max_training_environment_steps
            calls.append(("train", step))
            if step != 8000:
                assert "--extend-training-budget" in arguments
            return "status=completed"
        step = int(arguments[-1])
        calls.append(("evaluate", step))
        stage = audit / f"stage_{step:06d}"
        csv_file = tmp_path / f"comparison_{step}.csv"
        csv_file.write_text("test fixture,not performance\n", encoding="utf-8")
        (stage / "03_evaluation_validation.json").write_text(json.dumps({"status": "PASS", "network_updates": 0,
            "total_records": step // 4000 * 20, "new_records": 40}), encoding="utf-8")
        (stage / "04_comparison.json").write_text(json.dumps({"status": "PASS", "comparison_csv": str(csv_file)}), encoding="utf-8")
        return "evaluation completed"

    def fake_training(config, step, *, previous=None, restore_verification=None):
        checkpoint = tmp_path / f"fixture_{step}.pt"
        checkpoint.write_bytes(b"test-only checkpoint identity fixture")
        return {"status": "PASS", "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": campaign.digest(checkpoint),
                "optimizer_updates": campaign.expected_updates(config, step)}

    configurations_by_path = {str(path): step for step, (path, _) in configurations.items()}
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "workspace_path", side_effect=lambda p: Path(p).resolve()), \
         patch.object(campaign, "run_logged", side_effect=fake_run), \
         patch.object(campaign, "validate_training_stage", side_effect=fake_training), \
         patch.object(campaign, "record_completed_docs"):
        campaign.run_campaign(campaign.PROFILE_DIRECTORY, audit)
    expected = []
    for step in campaign.STAGES:
        if step > 8000:
            expected.append(("resume", step))
        expected.extend([("train", step), ("evaluate", step)])
    assert calls == expected
    result = json.loads(state_path.read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert result["known_completed_steps"] == 40000
    assert result["optimizer_updates"] == 1249
    assert not (audit / "campaign.lock").exists()


def test_failed_first_stage_keeps_state_and_never_evaluates_or_restarts(configurations, tmp_path):
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps({"status": "ready"}), encoding="utf-8")
    calls = []

    def fail_run(arguments, log, state, **kwargs):
        calls.append(arguments)
        raise RuntimeError("test injected training failure")

    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "workspace_path", side_effect=lambda p: Path(p).resolve()), \
         patch.object(campaign, "run_logged", side_effect=fail_run):
        with pytest.raises(RuntimeError, match="injected"):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    result = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(calls) == 1
    assert result["status"] == "failed"
    assert result["failed_phase"] == "CUDA_training"
    assert result["development_training_started"]
    assert (tmp_path / "stage_008000").is_dir()
