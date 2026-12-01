"""Isolation, finite-state accounting and strict single-arm 40k campaign guards."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.training import d_responsibility_campaign as campaign


@pytest.fixture(scope="module")
def configurations():
    return campaign.load_campaign_configs(campaign.PROFILE_DIRECTORY)


def test_single_original_D_arm_has_only_TX_supervision_intervention(configurations):
    from src.models.qmix_continuation import validate_budget_extension
    assert list(configurations) == ["d-responsibility-off"]
    for variant, stages in configurations.items():
        assert list(stages) == [8000, 16000, 24000, 32000, 40000]
        previous = None
        for step, (path, config) in stages.items():
            campaign.validate_campaign_config(config, variant, step)
            old = campaign.read_json(campaign.ROOT / campaign.TEMPLATES[variant].format(budget=step // 1000))
            current = campaign.read_json(path)
            assert current["training"]["qmix"].pop("responsibility_td_supervision_mode") == "responsibility_td_off_v1"
            current["output"] = old["output"]
            assert current == old
            if previous is not None:
                validate_budget_extension(previous, config)
            previous = config
        assert campaign.expected_updates(previous, 40000) == 1249


@pytest.mark.parametrize("field,value", [("max_training_environment_steps", 48000),
    ("c_feature_backbone_mode", "shared_single_v1"), ("responsibility_td_supervision_mode", "responsibility_td_on_v1"),
    ("c_feature_optimizer_mode", "route_encoder_base_v1"), ("sequence_batch_size", 16)])
def test_extra_budget_or_changed_science_rejected(configurations, field, value):
    config = configurations["d-responsibility-off"][8000][1]
    altered = replace(config, training=replace(config.training, qmix=replace(config.training.qmix, **{field: value})))
    with pytest.raises(ValueError):
        campaign.validate_campaign_config(altered, "d-responsibility-off", 8000)


def test_seed_device_and_old_output_are_rejected(configurations):
    config = configurations["d-responsibility-off"][8000][1]
    for altered in [replace(config, seed=43),
        replace(config, training=replace(config.training, mappo=replace(config.training.mappo, training_device="cpu"))),
        replace(config, output=replace(config.output, logs_dir="logs/strong_baselines/original_D"))]:
        with pytest.raises(ValueError):
            campaign.validate_campaign_config(altered, "d-responsibility-off", 8000)


@pytest.mark.parametrize("status", ["running", "failed", "completed"])
def test_started_campaign_is_preserved_without_relaunch(configurations, tmp_path, status):
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps({"status": status, "phase": status}), encoding="utf8")
    before = path.read_bytes()
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "run_logged", side_effect=AssertionError("duplicate child")):
        with pytest.raises(ValueError, match="already started"):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    assert path.read_bytes() == before
    assert not (tmp_path / "campaign.lock").exists()


def test_existing_supervisor_lock_is_never_deleted(configurations, tmp_path):
    path = tmp_path / "campaign.lock"
    path.write_text("existing owner", encoding="utf8")
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}):
        with pytest.raises(FileExistsError):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    assert path.read_text(encoding="utf8") == "existing owner"


@pytest.mark.parametrize("variant", ["d-responsibility-off"])
def test_actual_legacy_adam_rates_preserved(variant):
    from src.models.qmix_trainer import QMIXTrainer
    path = campaign.ROOT / campaign.PROFILE_DIRECTORY / "engineering-256.json"
    config = load_run_config(path)
    trainer = QMIXTrainer(config)
    # A synthetic test update only, not an environmental or experiment result.
    for parameter in trainer.learner.online.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.learner.optimizer.step()
    trainer.learner.updates = 1
    data = trainer.payload("periodic")
    groups = campaign.validate_optimizer(data, config)
    assert groups[0]["lr"] == 0.0003
    assert groups[1]["lr"] == pytest.approx(0.00003)
    names = groups[1]["parameter_names"]
    assert any("route_gru." in name for name in names) == (variant == "d-responsibility-off")
    data["optimizer"]["param_groups"][0]["lr"] = 0.00003
    with pytest.raises(ValueError, match="optimizer"):
        campaign.validate_optimizer(data, config)


def test_failed_gate_launches_nothing(configurations, tmp_path):
    (tmp_path / "01_preflight.json").write_text(json.dumps({"status": "FAIL"}), encoding="utf8")
    with patch("subprocess.Popen", side_effect=AssertionError("must not launch")):
        with pytest.raises(ValueError, match="preflight"):
            campaign.check_preflight(configurations, tmp_path)


def test_arms_are_serial_and_each_stage_evaluates_before_next(configurations, tmp_path):
    # Mocked orchestration must never inspect real completed experiment outputs.
    configurations = {variant: {step: (path, replace(config, output=replace(config.output,
        logs_dir=str(tmp_path / variant / str(step) / "logs"),
        plots_dir=str(tmp_path / variant / str(step) / "plots"),
        dashboard_logs_dir=str(tmp_path / variant / str(step) / "dashboard"))))
        for step, (path, config) in stages.items()} for variant, stages in configurations.items()}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps({"status": "ready"}), encoding="utf8")
    by_path = {str(path): (variant, step, config) for variant, stages in configurations.items() for step, (path, config) in stages.items()}
    calls = []

    def execute(arguments, log, state, *, config=None):
        if arguments[0] == "main.py":
            variant, step, source = by_path[arguments[2]]
            if "--check-resume" in arguments:
                assert "--extend-training-budget" in arguments
                calls.append((variant, step, "restore"))
                return "QMIX resume_check_passed: " + json.dumps({"source_steps": step - 8000,
                    "source_optimizer_updates": campaign.expected_updates(source, step - 8000), "target_steps": step,
                    "environment_steps_executed": 0, "optimizer_updates_executed": 0,
                    "replayed_environment_steps": 0, "full_state_sha256": "a" * 64})
            calls.append((variant, step, "train"))
            if step == 8000:
                assert "--resume-from" not in arguments
            return "status=completed"
        variant, step = arguments[arguments.index("--variant") + 1], int(arguments[-1])
        calls.append((variant, step, "evaluate"))
        stage = tmp_path / variant / f"stage_{step:06d}"
        csv_path = tmp_path / f"fixture_{variant}_{step}.csv"
        csv_path.write_text("test fixture,not measured performance\n", encoding="utf8")
        (stage / "03_evaluation_validation.json").write_text(json.dumps({"status": "PASS", "network_updates": 0,
            "new_records": 40, "total_records": step // 4000 * 20}), encoding="utf8")
        (stage / "04_comparison.json").write_text(json.dumps({"status": "PASS", "comparison_csv": str(csv_path)}), encoding="utf8")
        return "evaluation completed"

    def validate(config, step, **kwargs):
        variant = "d-responsibility-off"
        path = tmp_path / f"fixture_{variant}_{step}.pt"
        path.write_bytes(b"test-only checkpoint hash fixture")
        return {"status": "PASS", "source_checkpoint": str(path), "source_checkpoint_sha256": campaign.digest(path),
                "optimizer_updates": campaign.expected_updates(config, step)}

    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "run_logged", side_effect=execute), \
         patch.object(campaign, "validate_training_stage", side_effect=validate), \
         patch.object(campaign, "record_completed_docs"):
        campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    expected = []
    for variant in configurations:
        for step in campaign.STAGES:
            if step != 8000:
                expected.append((variant, step, "restore"))
            expected.extend([(variant, step, "train"), (variant, step, "evaluate")])
    assert calls == expected
    result = campaign.read_json(state_path)
    assert result["status"] == "completed"
    assert result["factual_steps_total"] == 40000
    assert result["no_more_training_authorized"]


def test_training_failure_keeps_scene_and_does_not_start_next_stage(configurations, tmp_path):
    # Mocked orchestration must never inspect real completed experiment outputs.
    configurations = {variant: {step: (path, replace(config, output=replace(config.output,
        logs_dir=str(tmp_path / variant / str(step) / "logs"),
        plots_dir=str(tmp_path / variant / str(step) / "plots"),
        dashboard_logs_dir=str(tmp_path / variant / str(step) / "dashboard"))))
        for step, (path, config) in stages.items()} for variant, stages in configurations.items()}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps({"status": "ready"}), encoding="utf8")
    with patch.object(campaign, "load_campaign_configs", return_value=configurations), \
         patch.object(campaign, "check_preflight", return_value={}), \
         patch.object(campaign, "run_logged", side_effect=RuntimeError("test injected failure")) as run:
        with pytest.raises(RuntimeError, match="injected"):
            campaign.run_campaign(campaign.PROFILE_DIRECTORY, tmp_path)
    result = campaign.read_json(state_path)
    assert result["status"] == "failed"
    assert result["failed_phase"] == "CUDA_training"
    assert result["current_variant"] == "d-responsibility-off"
    assert run.call_count == 1
    assert (tmp_path / "d-responsibility-off/stage_008000").is_dir()
