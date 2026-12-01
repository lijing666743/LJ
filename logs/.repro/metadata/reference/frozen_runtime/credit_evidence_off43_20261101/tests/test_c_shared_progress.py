"""Real tiny frozen episodes and immutable-reference/cache safeguards."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.evaluation import c_shared_progress as progress
from src.evaluation.runner import FormalEvaluationRunner
from src.models.ca_gat_mappo_trainer import CAGATMAPPOTrainer


@pytest.fixture(scope="module")
def actual_campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("actual_c_shared_freeze")
    config = load_run_config(progress.ROOT / "experiments/task-allocation/configs/c-seed42-40k-resume.json")
    m = replace(config.training.mappo, training_device="cpu", max_training_episodes=10,
        max_training_environment_steps=320, checkpoint_interval_steps=160,
        c_feature_backbone_mode="shared_single_v1")
    config = progress.replace_config(config, environment=replace(config.environment, episode_horizon=32),
        training=replace(config.training, mappo=m),
        output=replace(config.output, logs_dir=str(root/"logs"), plots_dir=str(root/"plots"),
            dashboard_logs_dir=str(root/"dashboard_logs")))
    config.validate()
    torch.set_num_threads(1)
    trained = CAGATMAPPOTrainer(config, progress_logger=lambda _: None).train_with_checkpoints()
    assert trained.total_environment_transitions == 320 and trained.ppo_update_count == 1
    # The reference is a real, frozen tiny C actor on the same physical scenes.
    dual = progress.replace_config(config, training=replace(config.training, mappo=replace(m,
        c_feature_backbone_mode="dual_private_v1")), output=replace(config.output,
        logs_dir=str(root/"dual_logs"), plots_dir=str(root/"dual_plots"), dashboard_logs_dir=str(root/"dual_dashboard")))
    CAGATMAPPOTrainer(dual, progress_logger=lambda _: None).train_with_checkpoints()
    points = {}
    for step in (160, 320):
        checkpoint = Path(dual.artifact_paths()["checkpoint_directory"]) / ("final.pt" if step==320 else "step_160.pt")
        evaluation = progress.replace_config(dual, mode="evaluation", output=replace(dual.output,
            logs_dir=str(root/"reference_evaluations"/str(step))))
        result = FormalEvaluationRunner(evaluation, checkpoint, evaluation_device="cpu",
            collect_route_telemetry=False, collect_service_telemetry=True, development_checkpoint=True).run()
        paths = [Path(p) for p in result.artifacts]
        points[step] = {"episode_metrics": next(p for p in paths if p.name=="episode_metrics.jsonl"),
            "manifest": next(p for p in paths if p.name=="evaluation_manifest.json")}
    reference = progress.build_reference(points, seeds=config.evaluation.evaluation_seeds, horizon=32, production=False)
    audit = root/"audit"
    reference_path = audit/"original_C_reference.json"
    progress._publish([(reference_path, progress._json_text(reference))])
    return config, audit, reference_path


def test_real_tiny_stages_evaluate_new_points_reuse_old_without_actor(actual_campaign):
    config, audit, ref = actual_campaign
    runner = progress.CSharedProgressRunner(config, audit)
    first = runner.run_stage(160)
    assert first["validation"]["episode_count"] == 20
    assert first["new_checkpoints"] == 1
    checkpoint_hashes = {p:progress.file_sha256(p) for p in Path(config.artifact_paths()["checkpoint_directory"]).glob("*.pt")}
    old_receipt_hash = progress.file_sha256(audit/"points/step_000160.json")
    second = runner.run_stage(320)
    assert second["new_checkpoints"] == second["reused_checkpoints"] == 1
    assert second["validation"]["episode_count"] == 40
    assert second["validation"]["fixed_baseline_repeat_matches"] == 15
    assert second["validation"]["original_C_fixed_baseline_matches"] == 30
    assert second["validation"]["network_updates"] == second["validation"]["training_calls"] == 0
    assert progress.file_sha256(audit/"points/step_000160.json") == old_receipt_hash
    assert checkpoint_hashes == {p:progress.file_sha256(p) for p in checkpoint_hashes}
    with patch.object(progress, "ProgressRunner", side_effect=AssertionError("cache loaded actor")), \
         patch.object(progress, "load_checkpoint_payload", side_effect=AssertionError("cache loaded payload")):
        repeat = runner.run_stage(320)
    assert repeat["new_checkpoints"] == 0 and repeat["reused_checkpoints"] == 2
    rows=second["comparison"]["rows"]
    assert len(rows)==4 and {r["variant"] for r in rows}=={"C","C-Shared"}
    assert all(r["generated"] != 605 for r in rows)
    assert Path(second["comparison_csv"]).is_file()


def test_changed_cached_raw_is_rejected(actual_campaign):
    config, audit, _ = actual_campaign
    runner = progress.CSharedProgressRunner(config, audit)
    runner.run_stage(320)
    receipt = progress.read_json(audit/"points/step_000160.json")
    raw = progress._filesystem_path(progress.ROOT/receipt["records_path"])
    old=raw.read_bytes()
    try:
        raw.write_bytes(old+b" ")
        with pytest.raises(ValueError, match="artifact changed"):
            runner.run_stage(320)
    finally:
        raw.write_bytes(old)


def test_original_reference_drift_rejected_before_actor_loading(actual_campaign):
    config, audit, ref = actual_campaign
    reference = progress.read_json(ref)
    path = progress._filesystem_path(progress.ROOT/next(iter(reference["source_files_sha256"])))
    old=path.read_bytes()
    try:
        path.write_bytes(old+b" ")
        with patch.object(progress,"ProgressRunner",side_effect=AssertionError("loaded actor first")):
            with pytest.raises(ValueError, match="pinned artifact changed"):
                progress.CSharedProgressRunner(config,audit).run_stage(320)
    finally:
        path.write_bytes(old)


def test_stage_and_mode_guard_before_loading(actual_campaign):
    config,audit,_=actual_campaign
    runner=progress.CSharedProgressRunner(config,audit)
    for value in (0,159,480,True):
        with pytest.raises(ValueError,match="endpoint"):
            runner.run_stage(value)
    dual=progress.replace_config(config,training=replace(config.training,mappo=replace(config.training.mappo,
        c_feature_backbone_mode="dual_private_v1")))
    with pytest.raises(ValueError,match="explicit shared"):
        progress.CSharedProgressRunner(dual,audit)


def test_pooled_energy_and_delay_use_completed_denominator():
    records=[{"method_id":"ca_gat_mappo","metrics":{"generated":10,"completed":2,"expired":7,"truncated":1,
        "total_energy_j":4,"cpu_energy_j":3,"tx_energy_j":1,"completed_task_e2e_delay_s":.8,"total_reward":1}},
        {"method_id":"ca_gat_mappo","metrics":{"generated":30,"completed":8,"expired":20,"truncated":2,
        "total_energy_j":6,"cpu_energy_j":4,"tx_energy_j":2,"completed_task_e2e_delay_s":.2,"total_reward":2}}]
    result=progress.summarize(records)
    assert result["completion_ratio"]==.25
    assert result["energy_per_completed_task_j"]==1
    assert result["completed_task_weighted_e2e_delay_s"]==pytest.approx(.32)


def test_prepared_real_original_C_reference_is_ten_points(tmp_path):
    path=tmp_path/"original_C_reference.json"
    reference=progress.prepare_reference(path)
    assert len(reference["points"])==10
    assert reference["points"]["40000"]["summary"]["completed"]==412
    assert all(p["summary"]["generated"]==605 for p in reference["points"].values())
    assert progress.load_reference(path)==reference
    assert progress.prepare_reference(path)==reference
