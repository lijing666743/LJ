"""Actual short engineering updates/resume/evaluation for the shared D path."""
import copy
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from src.config import _construct_run_config, load_run_config
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.frozen_runtime import SNAPSHOT_RELATIVE, verify_frozen_runtime
from src.models.qmix_continuation import (
    CONTINUITY_KEYS, QMIXContinuationTrainer, state_digest, validate_budget_extension,
)
from src.models.qmix_trainer import (
    QMIXTrainer, checkpoint_bytes, load_checkpoint, validate_checkpoint_contract,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-engineering.json"


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared_lifecycle")
    cfg = load_run_config(PROFILE, cli_overrides={
        "evaluation.evaluation_seeds": [1042],
        # Keep a complete 256-slot credit window; a smaller total budget
        # deliberately omits paired labels under the original D contract.
        "training.qmix.max_training_episodes": 8,
        "training.qmix.max_training_environment_steps": 256,
        "training.qmix.checkpoint_interval_steps": 32,
        "output.logs_dir": str(root / "logs"),
        "output.plots_dir": str(root / "plots"),
        "output.dashboard_logs_dir": str(root / "dashboard"),
    })
    trainer = QMIXTrainer(cfg)
    trainer.train(stop_after_episodes=2)
    return trainer


def test_real_updates_preserve_all_credit_sources_and_single_lane_replay(trained):
    assert trained.steps == 64 and trained.learner.updates > 0
    assert trained.credit_collection_state["pair_count"] > 0
    assert all(s.hidden.shape[-1] == s.target_hidden.shape[-1] == 128 for s in trained.replay.sequences)
    for key in ("responsibility_loss", "route_event_loss", "task_value_loss", "tx_pair_loss"):
        assert any(row[key] > 0 for row in trained.updates), key
    for rows in trained.replay.credit_records.values():
        for row in rows:
            assert sum(row["agent_reward"]) == pytest.approx(row["team_reward"])
    assert all(torch.isfinite(torch.tensor(row["loss"])) for row in trained.updates)


def test_nonempty_exact_restore_reproduces_optimizer_replay_rng_and_next_updates(trained, tmp_path):
    path = tmp_path / "step_000064.pt"
    path.write_bytes(checkpoint_bytes(trained.payload("periodic")))
    restored = QMIXTrainer(trained.config)
    restored.restore(path)
    assert state_digest(restored.payload("periodic")) == state_digest(trained.payload("periodic"))
    reference = QMIXTrainer(trained.config)
    reference.restore(path)
    reference.train(stop_after_episodes=3)
    restored.train(stop_after_episodes=3)
    assert state_digest(restored.payload("periodic")) == state_digest(reference.payload("periodic"))


def test_budget_extension_preserves_shared_full_state_without_replay(trained, tmp_path):
    cfg = trained.config
    short = replace(cfg, training=replace(cfg.training, qmix=replace(
        cfg.training.qmix, max_training_episodes=2, max_training_environment_steps=64)))
    original = QMIXTrainer(short)
    original.train()
    path = tmp_path / "final.pt"
    path.write_bytes(checkpoint_bytes(original.payload("final")))
    target = replace(cfg, training=replace(cfg.training, qmix=replace(
        cfg.training.qmix, max_training_episodes=3, max_training_environment_steps=96)),
        output=replace(cfg.output,
        logs_dir=str(tmp_path / "extended_logs"), plots_dir=str(tmp_path / "extended_plots"),
        dashboard_logs_dir=str(tmp_path / "extended_dashboard")))
    validate_budget_extension(short, target)
    restored = QMIXContinuationTrainer.from_checkpoint(target, path, extend=True)
    assert restored.restore_verification["replayed_environment_steps"] == 0
    before, after = original.payload("final"), restored.payload("periodic")
    assert state_digest({k: before[k] for k in CONTINUITY_KEYS}) == state_digest(
        {k: after[k] for k in CONTINUITY_KEYS})
    restored.train()
    assert restored.steps == 96


def test_dual_resume_and_tampered_architecture_are_rejected(trained, tmp_path):
    path = tmp_path / "step_000064.pt"
    path.write_bytes(checkpoint_bytes(trained.payload("periodic")))
    cfg = trained.config
    dual = replace(cfg, training=replace(cfg.training, qmix=replace(
        cfg.training.qmix, c_feature_backbone_mode="dual_private_v1")))
    with pytest.raises(ValueError, match="identical configuration"):
        QMIXTrainer(dual).restore(path)
    with pytest.raises(ValueError, match="scientific settings"):
        validate_budget_extension(cfg, dual)
    payload = copy.deepcopy(trained.payload("periodic"))
    payload["config_snapshot"]["training"]["qmix"]["c_feature_backbone_mode"] = "dual_private_v1"
    with pytest.raises(ValueError, match="architecture"):
        validate_checkpoint_contract(payload)


def test_frozen_evaluation_has_no_optimizer_and_rejects_wrong_backbone_label(trained, tmp_path):
    path = tmp_path / "step_000064.pt"
    path.write_bytes(checkpoint_bytes(trained.payload("periodic")))
    cfg = replace(trained.config, mode="evaluation")
    dual = replace(cfg, training=replace(cfg.training, qmix=replace(
        cfg.training.qmix, c_feature_backbone_mode="dual_private_v1")))
    with pytest.raises(ValueError, match="backbone mode"):
        QMIXEvaluationRunner(dual, path, checkpoint_purpose="development_checkpoint")
    with patch("torch.optim.Adam", side_effect=AssertionError("frozen evaluation cannot construct Adam")):
        result = QMIXEvaluationRunner(cfg, path, checkpoint_purpose="development_checkpoint").run(write_artifacts=False)
    assert result["manifest"]["network_updates"] == 0
    assert result["manifest"]["c_feature_backbone_mode"] == "shared_single_v1"
    assert len(result["episodes"]) == 4


def test_shared_snapshot_roundtrip_and_development_profile_match_original_D():
    profile = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-8k.json"
    cfg = load_run_config(profile)
    rebuilt = _construct_run_config({k: v for k, v in cfg.snapshot_dict().items() if k != "_metadata"})
    assert rebuilt.config_hash == cfg.config_hash
    shared = json.loads(profile.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-8k.json").read_text(encoding="utf-8"))
    shared["training"]["qmix"].pop("c_feature_backbone_mode")
    shared["output"] = original["output"]
    assert shared == original


def test_shared_16k_profile_preserves_full_state_extension_contract_and_original_D_settings():
    source = load_run_config(ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-8k.json")
    target_path = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-16k.json"
    target = load_run_config(target_path)
    validate_budget_extension(source, target)
    assert target.training.qmix.max_training_environment_steps == 16000
    assert target.training.qmix.max_training_episodes == 32
    assert target.training.qmix.checkpoint_interval_steps == 4000
    assert target.training.qmix.c_feature_backbone_mode == "shared_single_v1"
    shared = json.loads(target_path.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-16k.json").read_text(encoding="utf-8"))
    shared["training"]["qmix"].pop("c_feature_backbone_mode")
    shared["output"] = original["output"]
    assert shared == original


def test_shared_24k_profile_preserves_full_state_extension_contract_and_original_D_settings():
    source = load_run_config(ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-16k.json")
    target_path = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-24k.json"
    target = load_run_config(target_path)
    validate_budget_extension(source, target)
    assert target.training.qmix.max_training_environment_steps == 24000
    assert target.training.qmix.max_training_episodes == 48
    assert target.training.qmix.checkpoint_interval_steps == 4000
    assert target.training.qmix.c_feature_backbone_mode == "shared_single_v1"
    shared = json.loads(target_path.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-24k.json").read_text(encoding="utf-8"))
    shared["training"]["qmix"].pop("c_feature_backbone_mode")
    shared["output"] = original["output"]
    assert shared == original


def test_shared_32k_profile_preserves_full_state_extension_contract_and_original_D_settings():
    source = load_run_config(ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-24k.json")
    target_path = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-32k.json"
    target = load_run_config(target_path)
    validate_budget_extension(source, target)
    assert target.training.qmix.max_training_environment_steps == 32000
    assert target.training.qmix.max_training_episodes == 64
    assert target.training.qmix.checkpoint_interval_steps == 4000
    assert target.training.qmix.c_feature_backbone_mode == "shared_single_v1"
    shared = json.loads(target_path.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-32k.json").read_text(encoding="utf-8"))
    shared["training"]["qmix"].pop("c_feature_backbone_mode")
    shared["output"] = original["output"]
    assert shared == original


def test_shared_40k_profile_preserves_full_state_extension_contract_and_original_D_settings():
    source = load_run_config(ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-32k.json")
    target_path = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-40k.json"
    target = load_run_config(target_path)
    validate_budget_extension(source, target)
    assert target.training.qmix.max_training_environment_steps == 40000
    assert target.training.qmix.max_training_episodes == 80
    assert target.training.qmix.checkpoint_interval_steps == 4000
    assert target.training.qmix.c_feature_backbone_mode == "shared_single_v1"
    shared = json.loads(target_path.read_text(encoding="utf-8"))
    original = json.loads((ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-40k.json").read_text(encoding="utf-8"))
    shared["training"]["qmix"].pop("c_feature_backbone_mode")
    shared["output"] = original["output"]
    assert shared == original


def test_frozen_original_runtime_loads_its_strict_checkpoint_current_runtime_refuses(tmp_path):
    frozen = verify_frozen_runtime()
    checkpoint = tmp_path / "original_engineering.pt"
    script = """
import sys,torch
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from src.config import load_run_config
from src.models.qmix_trainer import QMIXTrainer,checkpoint_bytes,load_checkpoint,implementation_fingerprints
config=load_run_config(Path(sys.argv[1])/'experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json',cli_overrides={'training.mappo.training_device':'cpu'})
trainer=QMIXTrainer(config)
Path(sys.argv[2]).write_bytes(checkpoint_bytes(trainer.payload('periodic')))
assert load_checkpoint(sys.argv[2])['implementation_source_sha256']==implementation_fingerprints()
print('PASS original strict loader; zero training updates')
"""
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", script,
        str(frozen), str(checkpoint)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS original strict loader" in result.stdout
    with pytest.raises(ValueError, match="implementation source differs"):
        load_checkpoint(checkpoint)


def test_frozen_launcher_integrity_and_help_without_running_experiments():
    assert verify_frozen_runtime() == ROOT / SNAPSHOT_RELATIVE
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "src.frozen_runtime", "--", "--help"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--config" in result.stdout
