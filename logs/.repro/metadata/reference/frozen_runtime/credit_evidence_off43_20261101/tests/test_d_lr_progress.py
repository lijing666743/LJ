"""Actual small frozen episodes, staged inheritance and strict source checks."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.evaluation import d_lr_progress as progress
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.models.qmix_continuation import QMIXContinuationTrainer
from src.models.qmix_trainer import QMIXTrainer


@pytest.fixture(scope="module")
def actual_campaign(tmp_path_factory):
    # Run pytest with --basetemp inside logs/engineering: production writes are
    # intentionally restricted to the actual unprotected project workspace.
    root = tmp_path_factory.mktemp("actual_d_lr_progress")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg = load_run_config(progress.ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json",
        cli_overrides={"training.mappo.training_device": "cpu", "environment.episode_horizon": 4,
            "training.qmix.max_training_episodes": 4, "training.qmix.max_training_environment_steps": 16,
            "training.qmix.checkpoint_interval_steps": 4, "training.qmix.recurrent_sequence_length_slots": 2,
            "training.qmix.sequence_batch_size": 2, "training.qmix.target_update_interval_updates": 2,
            "evaluation.evaluation_seeds": list(progress.SEEDS), "output.logs_dir": str(root/"dual_logs"),
            "output.plots_dir": str(root/"dual_plots"), "output.dashboard_logs_dir": str(root/"dual_dashboard")})
    # Both reference arms really train and evaluate, rather than copying metrics.
    points = {}
    for variant, mode in (("D", "dual_private_v1"), ("D-Shared", "shared_single_v1")):
        arm = replace(cfg, training=replace(cfg.training, qmix=replace(cfg.training.qmix,
            c_feature_backbone_mode=mode)), output=replace(cfg.output, logs_dir=str(root/variant/"logs"),
            plots_dir=str(root/variant/"plots"), dashboard_logs_dir=str(root/variant/"dashboard")))
        QMIXTrainer(arm).train(write_checkpoints=True)
        points[variant] = {}
        for step in (4, 8, 12, 16):
            checkpoint = Path(arm.artifact_paths()["checkpoint_directory"])/("final.pt" if step == 16 else f"step_{step:06d}.pt")
            evaluation = replace(arm, mode="evaluation", launch_profile=None,
                training=replace(arm.training, formal_rl_enabled=False), output=replace(arm.output,
                logs_dir=str(root/variant/"frozen"/str(step))))
            runner = QMIXEvaluationRunner(evaluation, checkpoint, device="cpu",
                checkpoint_purpose="development_checkpoint", expected_training_steps=step)
            runner.run()
            points[variant][step] = {"episode_metrics": runner.artifact_paths()["episodes"],
                "manifest": runner.artifact_paths()["manifest"]}
    reference = progress.build_reference(points, seeds=progress.SEEDS, horizon=4, production=False)
    audit = root/"audit"
    progress._publish([(audit/progress.REFERENCE_NAME, progress._json_text(reference))])
    first = replace(cfg, training=replace(cfg.training, qmix=replace(cfg.training.qmix,
        max_training_episodes=2, max_training_environment_steps=8, c_feature_optimizer_mode=progress.MODE)),
        output=replace(cfg.output, logs_dir=str(root/"lr8"/"logs"), plots_dir=str(root/"lr8"/"plots"),
        dashboard_logs_dir=str(root/"lr8"/"dashboard")))
    trainer = QMIXTrainer(first)
    trainer.train(write_checkpoints=True)
    assert trainer.learner.updates > 0
    second = replace(first, training=replace(first.training, qmix=replace(first.training.qmix,
        max_training_episodes=4, max_training_environment_steps=16)), output=replace(first.output,
        logs_dir=str(root/"lr16"/"logs"), plots_dir=str(root/"lr16"/"plots"),
        dashboard_logs_dir=str(root/"lr16"/"dashboard")))
    restored = QMIXContinuationTrainer.from_checkpoint(second, first.artifact_paths()["final_checkpoint"], extend=True)
    restored.train(write_checkpoints=True)
    yield first, second, audit
    torch.set_num_threads(previous)


def test_real_new_points_inherit_raw_without_loading_old_model(actual_campaign):
    first, second, audit = actual_campaign
    with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("evaluation performed update")):
        a = progress.DLRProgressRunner(first, audit, production=False).run_stage(8)
        assert a["new_checkpoints"] == 2 and a["validation"]["total_records"] == 40
        old = progress.file_sha256(audit/"points/step_000004.json")
        load = progress.load_checkpoint
        loaded = []

        def track(path):
            loaded.append(str(path))
            return load(path)

        with patch.object(progress, "load_checkpoint", side_effect=track):
            b = progress.DLRProgressRunner(second, audit, production=False).run_stage(16)
    assert b["new_checkpoints"] == b["reused_checkpoints"] == 2
    assert b["validation"]["total_records"] == 80
    assert b["validation"]["network_updates"] == b["validation"]["training_calls"] == 0
    assert b["validation"]["fixed_baseline_repeat_matches"] == 45
    assert all("lr16" in p for p in loaded)
    assert progress.file_sha256(audit/"points/step_000004.json") == old
    assert len(b["comparison"]["rows"]) == 12
    assert {r["variant"] for r in b["comparison"]["rows"]} == {"D", "D-Shared", "D-LR"}
    with patch.object(progress, "load_checkpoint", side_effect=AssertionError("cached checkpoint deserialized")), \
         patch.object(progress, "QMIXEvaluationRunner", side_effect=AssertionError("cached actor constructed")):
        repeat = progress.DLRProgressRunner(second, audit, production=False).run_stage(16)
    assert repeat["new_checkpoints"] == 0 and repeat["reused_checkpoints"] == 4
    assert Path(b["comparison_csv"]).is_file()


def test_strict_optimizer_identity_before_actor_loading(actual_campaign):
    first, _, audit = actual_campaign
    wrong = replace(first, training=replace(first.training, qmix=replace(first.training.qmix,
        c_feature_optimizer_mode="legacy_route_scaled_v1")))
    with pytest.raises(ValueError, match="explicit dual"):
        progress.DLRProgressRunner(wrong, audit, production=False)
    evaluation = replace(wrong, mode="evaluation", launch_profile=None,
        training=replace(wrong.training, formal_rl_enabled=False))
    with pytest.raises(ValueError, match="optimizer mode differs"):
        QMIXEvaluationRunner(evaluation, first.artifact_paths()["final_checkpoint"], device="cpu")
    wrong_backbone = replace(first, training=replace(first.training, qmix=replace(first.training.qmix,
        c_feature_backbone_mode="shared_single_v1", c_feature_optimizer_mode="legacy_route_scaled_v1")))
    with pytest.raises(ValueError, match="explicit dual"):
        progress.DLRProgressRunner(wrong_backbone, audit, production=False)


def test_changed_cached_episode_is_rejected(actual_campaign):
    _, second, audit = actual_campaign
    runner = progress.DLRProgressRunner(second, audit, production=False)
    runner.run_stage(16)
    receipt = progress.read_json(audit/"points/step_000004.json")
    raw = progress._filesystem_path(progress.ROOT/receipt["records_path"])
    original = raw.read_bytes()
    try:
        raw.write_bytes(original+b" ")
        with pytest.raises(ValueError, match="artifact changed"):
            runner.run_stage(16)
    finally:
        raw.write_bytes(original)


def test_changed_original_fails_before_loading_actor(actual_campaign):
    _, second, audit = actual_campaign
    reference = progress.read_json(audit/progress.REFERENCE_NAME)
    raw = progress._filesystem_path(progress.ROOT/next(iter(reference["source_files_sha256"])))
    original = raw.read_bytes()
    try:
        raw.write_bytes(original+b" ")
        with patch.object(progress, "QMIXEvaluationRunner", side_effect=AssertionError("loaded actor first")):
            with pytest.raises(ValueError, match="pinned original artifact changed"):
                progress.DLRProgressRunner(second, audit, production=False).run_stage(16)
    finally:
        raw.write_bytes(original)


def test_endpoint_and_production_guards(actual_campaign):
    first, second, audit = actual_campaign
    with pytest.raises(ValueError, match="production budget"):
        progress.DLRProgressRunner(first, audit)
    runner = progress.DLRProgressRunner(second, audit, production=False)
    for step in (0, 12, True):
        with pytest.raises(ValueError, match="endpoint"):
            runner.run_stage(step)


def test_summary_uses_pooled_energy_and_completed_weighted_delay():
    records = [{"method_id": progress.METHOD, "metrics": {"generated": 10, "completed": 2, "expired": 7,
        "truncated": 1, "total_energy_j": 4, "cpu_energy_j": 3, "tx_energy_j": 1,
        "completed_task_e2e_delay_s": .8, "total_reward": 1}},
        {"method_id": progress.METHOD, "metrics": {"generated": 30, "completed": 8, "expired": 20,
        "truncated": 2, "total_energy_j": 6, "cpu_energy_j": 4, "tx_energy_j": 2,
        "completed_task_e2e_delay_s": .2, "total_reward": 2}}]
    result = progress.summarize(records)
    assert result["completion_ratio"] == .25
    assert result["energy_per_completed_task_j"] == 1
    assert result["completed_task_weighted_e2e_delay_s"] == pytest.approx(.32)


def test_actual_original_reference_ten_points_and_40k_results(tmp_path):
    path = tmp_path/progress.REFERENCE_NAME
    with patch.object(progress, "load_checkpoint", side_effect=AssertionError("reference loaded model")):
        reference = progress.prepare_reference(path)
        assert progress.load_reference(path) == reference
        assert progress.prepare_reference(path) == reference
    assert len(reference["points"]) == 10
    assert reference["points"]["40000"]["D"]["summary"]["completed"] == 425
    assert reference["points"]["40000"]["D-Shared"]["summary"]["completed"] == 430
    assert len(reference["source_files_sha256"]) == 64
