"""Real C-shared periodic pauses preserve pending PPO data and exact state."""

from dataclasses import fields, replace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from src.cli import build_arg_parser, build_execution_context_from_args
from src.config import CHECKPOINT_KIND_PERIODIC_RESUME, ConfigError, load_run_config
from src.execution import ExecutionContext, validate_execution_context
from src.models.ca_gat_mappo_checkpoint import CheckpointError, load_checkpoint_payload
from src.models.ca_gat_mappo_continuation import assert_state_equal
from src.models.ca_gat_mappo_trainer import CAGATMAPPOTrainer, CAGATMAPPOTrainerError
from src.models.ca_gat_mappo_trainer import _update_checkpoint_state
from src.registry import _pause_c_shared_training, ca_gat_mappo_training_handler


ROOT = Path(__file__).resolve().parents[1]
C_PROFILE = ROOT / "experiments/task-allocation/configs/c-seed42-40k-resume.json"


def shared_fixture(root, *, formal=False):
    """Shrink only the engineering workload; retain all C heads and credits."""
    base = load_run_config(C_PROFILE)
    config = replace(
        base,
        launch_profile="rl-formal" if formal else None,
        environment=replace(
            base.environment, episode_horizon=130, uav_count=2,
            arrival_probabilities=(0.04, 0.04),
            profile_assignment=base.environment.profile_assignment[:2],
            profile_perturbations=base.environment.profile_perturbations[:2],
            building_layout=(), velocity_std_mps=(0.0, 0.0)),
        training=replace(base.training, mappo=replace(
            base.training.mappo, c_feature_backbone_mode="shared_single_v1",
            encoder_hidden_dimension=8, gru_hidden_dimension=8,
            attention_head_count=1, training_device="cpu",
            max_training_environment_steps=780, max_training_episodes=6,
            checkpoint_interval_steps=130)),
        output=replace(base.output, logs_dir=str(root / "logs"),
                       plots_dir=str(root / "plots"),
                       dashboard_logs_dir=str(root / "dashboard_logs")),
    )
    config.validate()
    return config


@pytest.fixture(autouse=True)
def single_threaded():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_cli_phase_stop_is_non_scientific_and_exclusive():
    parser = build_arg_parser()
    context = build_execution_context_from_args(parser.parse_args(["--pause-at-step", "8000"]))
    assert context.pause_at_step == 8000
    assert context.pause_at_periodic is False
    for options in (["--check-resume"], ["--extend-training-budget"],
                    ["--warm-start-from", "unused.pt"],
                    ["--evaluate-from", "unused.pt"]):
        with pytest.raises(ConfigError, match="pause-at-step"):
            build_execution_context_from_args(parser.parse_args(["--pause-at-step", "8000", *options]))


def test_exact_pause_is_only_for_explicit_formal_c_shared(tmp_path):
    shared = shared_fixture(tmp_path, formal=True)
    assert validate_execution_context(shared, ExecutionContext(pause_at_step=260)).pause_at_step == 260
    ordinary = replace(shared, training=replace(shared.training, mappo=replace(
        shared.training.mappo, c_feature_backbone_mode="dual_private_v1")))
    for rejected in (ordinary, replace(shared, method_id="c_feature_credit_qmix")):
        with pytest.raises(ConfigError, match="C shared"):
            validate_execution_context(rejected, ExecutionContext(pause_at_step=260))
    with pytest.raises(ConfigError, match="formal"):
        validate_execution_context(replace(shared, launch_profile=None), ExecutionContext(pause_at_step=260))
    assert validate_execution_context(ordinary, ExecutionContext()).pause_at_step is None


@pytest.mark.parametrize("step", [True, 0, -1, 129, 780, 781])
def test_pause_rejects_nonperiodic_and_final_boundaries_before_collection(tmp_path, step):
    shared = shared_fixture(tmp_path, formal=True)
    with pytest.raises(ConfigError, match="pause step"):
        validate_execution_context(shared, ExecutionContext(pause_at_step=step))
    assert not Path(shared.artifact_paths()["final_checkpoint"]).exists()


def test_registry_routes_fresh_and_same_config_resume_to_pause(tmp_path):
    shared = shared_fixture(tmp_path, formal=True)
    resume = tmp_path / "existing_periodic.pt"
    resume.write_bytes(b"only-a-dispatch-fixture-not-a-model")
    sentinel = object()
    for context in (ExecutionContext(pause_at_step=260),
                    ExecutionContext(resume_from=resume, pause_at_step=520)):
        with patch("src.registry.preflight_formal_training_artifacts"), \
                patch("src.models.ca_gat_mappo_trainer.CAGATMAPPOTrainer") as trainer_type, \
                patch("src.registry._pause_c_shared_training", return_value=sentinel) as pause:
            result = ca_gat_mappo_training_handler(shared, execution_context=context)
        trainer = (trainer_type.return_value if context.resume_from is None
                   else trainer_type.resume_from_checkpoint.return_value)
        assert result is sentinel
        pause.assert_called_once_with(trainer, shared, context.pause_at_step)
        trainer.train_with_checkpoints.assert_not_called()


def test_root_main_fresh_cli_reaches_the_actual_periodic_pause(tmp_path):
    """Exercise main.py -> cli -> Runner -> registry -> real Trainer."""
    raw = json.loads(C_PROFILE.read_text("utf-8"))
    raw["training"]["mappo"].update(
        c_feature_backbone_mode="shared_single_v1", encoder_hidden_dimension=8,
        gru_hidden_dimension=8, attention_head_count=1, training_device="cpu",
        max_training_environment_steps=128, max_training_episodes=4,
        checkpoint_interval_steps=32)
    raw["environment"].update(
        episode_horizon=32, uav_count=2, arrival_probabilities=[0.04, 0.04],
        profile_assignment=raw["environment"]["profile_assignment"][:2],
        profile_perturbations=raw["environment"]["profile_perturbations"][:2],
        building_layout=[], velocity_std_mps=[0.0, 0.0])
    raw["output"].update(logs_dir=str(tmp_path / "logs"),
                         plots_dir=str(tmp_path / "plots"),
                         dashboard_logs_dir=str(tmp_path / "dashboard_logs"))
    profile = tmp_path / "c_shared_actual_cli.json"
    profile.write_text(json.dumps(raw), encoding="utf-8")
    config = load_run_config(profile)
    result = subprocess.run(
        [sys.executable, "-u", "-B", "-X", "utf8", str(ROOT / "main.py"),
         "--config", str(profile), "--pause-at-step", "64"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "status=paused:" in result.stdout
    run = Path(config.artifact_paths()["final_checkpoint"]).parent.parent
    receipt = json.loads((run / "periodic_pause_64.json").read_text("utf-8"))
    assert receipt["training_state"]["collected_environment_transitions"] == 64
    assert receipt["training_state"]["active_rollout_length"] == 64
    assert (run / "checkpoints" / "step_64.pt").is_file()
    assert not (run / "checkpoints" / "step_96.pt").exists()
    assert not Path(config.artifact_paths()["final_checkpoint"]).exists()
    assert not Path(config.artifact_paths()["aggregate_metrics"]).exists()
    assert not Path(config.artifact_paths()["dashboard_png"]).exists()


def test_real_ppo_periodic_pauses_equal_uninterrupted_training(tmp_path):
    """Real environment, credit/shadow collection, four PPO epochs and Adam."""
    shared = shared_fixture(tmp_path / "staged")
    uninterrupted = shared_fixture(tmp_path / "uninterrupted")
    assert shared.training.mappo.route_private_backbone is True
    assert shared.training.mappo.tx_upper_credit_mode == "paired_shadow_v1"
    assert shared.training.mappo.route_credit_mode == "task_event_value_v1"
    trainer = CAGATMAPPOTrainer(shared, progress_logger=lambda _: None)
    assert trainer.actor.spec.recurrent_state_dimension == 8
    for step in (260, 520):
        receipt = _pause_c_shared_training(trainer, shared, step)
        assert receipt.status == "paused"
        checkpoint = Path(receipt.artifacts[0])
        summary = json.loads(Path(receipt.artifacts[1]).read_text("utf-8"))
        payload = load_checkpoint_payload(checkpoint)
        assert payload["checkpoint_kind"] == CHECKPOINT_KIND_PERIODIC_RESUME
        assert summary["training_state"] == payload["training_state"]
        assert summary["periodic_checkpoint"] == str(checkpoint.resolve())
        assert summary["training_state"]["active_rollout_length"] == step % 256
        assert summary["training_state"]["ppo_update_count"] == step // 256
        assert summary["episode_history_count"] == step // 130
        assert summary["final_artifacts_written"] is False
        assert not Path(shared.artifact_paths()["final_checkpoint"]).exists()
        assert not Path(shared.artifact_paths()["dashboard_png"]).exists()
        trainer = CAGATMAPPOTrainer.resume_from_checkpoint(shared, checkpoint)
        assert len(trainer.rollout_buffer) == step % 256
        bundle = trainer._optimizer_bundle()
        assert_state_equal(bundle.actor_optimizer.state_dict(),
                           payload["optimizer_state"]["actor_adam"], "actor_adam")
        assert_state_equal(bundle.critic_optimizer.state_dict(),
                           payload["optimizer_state"]["critic_adam"], "critic_adam")
        assert_state_equal(trainer.policy_generator.get_state().cpu(),
                           payload["policy_rng_state"]["generator_state"], "policy_rng")
        assert_state_equal(trainer._diagnostics_checkpoint_state(),
                           payload["diagnostics_state"], "restored_history")
        with pytest.raises(CAGATMAPPOTrainerError, match="follow the restored"):
            trainer.train_until_periodic_checkpoint(environment_steps=step)
    staged_result = trainer.train_with_checkpoints()
    control = CAGATMAPPOTrainer(uninterrupted, progress_logger=lambda _: None)
    control_result = control.train_with_checkpoints()
    # The existing checkpoint V1 contract saves every learning-state value and
    # nine basic epoch diagnostics. Restored historical updates intentionally
    # do not reconstruct optional passive route/credit/KL telemetry objects.
    # Keep this limitation explicit instead of weakening tensor/state equality.
    for item in fields(staged_result):
        if item.compare and item.name != "updates":
            assert getattr(staged_result, item.name) == getattr(control_result, item.name)
    assert len(staged_result.updates) == len(control_result.updates)
    optional_passive_fields = (
        "approx_kl", "clip_fraction", "route_entropy_coefficient",
        "route_entropy_schedule_progress", "route_entropy_loss_contribution",
        "other_branch_entropy_loss_contribution", "global_entropy_loss_contribution",
        "collected_environment_steps", "route_telemetry", "agent_credit_telemetry",
        "route_choice_stability",
    )
    for index, (actual, reference) in enumerate(zip(staged_result.updates, control_result.updates)):
        assert_state_equal(_update_checkpoint_state(actual),
                           _update_checkpoint_state(reference), f"update_history[{index}]")
        for actual_epoch, reference_epoch in zip(actual.output.epoch_diagnostics,
                                                reference.output.epoch_diagnostics):
            if index < 2:
                for name in optional_passive_fields:
                    assert getattr(actual_epoch, name) is None
            else:
                assert actual_epoch == reference_epoch
    staged = load_checkpoint_payload(shared.artifact_paths()["final_checkpoint"])
    expected = load_checkpoint_payload(uninterrupted.artifact_paths()["final_checkpoint"])
    for name in ("model_state", "optimizer_state", "policy_rng_state",
                 "training_state", "active_rollout_state", "diagnostics_state"):
        assert_state_equal(staged[name], expected[name], name)
    assert staged_result.ppo_update_count == 3
    assert staged_result.optimized_transitions == 768
    assert staged_result.unused_final_tail_transitions == 12
    with pytest.raises(CheckpointError, match="training already complete"):
        CAGATMAPPOTrainer.resume_from_checkpoint(shared, shared.artifact_paths()["final_checkpoint"])
