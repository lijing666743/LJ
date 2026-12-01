"""Independent optimizer membership, compatibility, and real resume checks."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import ConfigError, load_run_config
from src.models.qmix_continuation import QMIXContinuationTrainer, state_digest, validate_budget_extension
from src.models.qmix_replay import (
    LEGACY_OPTIMIZER_MODE, MATCHED_ROUTE_ENCODER_MODE, QMIXLearner,
    ROUTE_ENCODER_PREFIXES, ROUTE_HEAD_PREFIX, optimizer_contract,
    optimizer_parameter_groups, validate_optimizer_checkpoint,
)
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, validate_checkpoint_contract


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json"


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def legacy(tmp_path):
    return load_run_config(PROFILE, cli_overrides={
        "training.mappo.training_device": "cpu",
        "output.logs_dir": str(tmp_path / "logs"),
        "output.plots_dir": str(tmp_path / "plots"),
        "output.dashboard_logs_dir": str(tmp_path / "csv"),
    })


def matched(config):
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_optimizer_mode=MATCHED_ROUTE_ENCODER_MODE)))


def test_explicit_default_preserves_canonical_hash_and_matched_mode_changes_it(legacy):
    explicit = replace(legacy, training=replace(legacy.training, qmix=replace(
        legacy.training.qmix, c_feature_optimizer_mode=LEGACY_OPTIMIZER_MODE)))
    assert legacy.config_hash == explicit.config_hash
    assert matched(legacy).config_hash != legacy.config_hash
    assert "c_feature_optimizer_mode" not in legacy.resolved_dict()["training"]["qmix"]
    assert matched(legacy).resolved_dict()["training"]["qmix"]["c_feature_optimizer_mode"] == MATCHED_ROUTE_ENCODER_MODE


@pytest.mark.parametrize("mode", ["", "shared_single_v1", False, 1, None])
def test_unknown_optimizer_modes_are_rejected(legacy, mode):
    config = replace(legacy, training=replace(legacy.training, qmix=replace(
        legacy.training.qmix, c_feature_optimizer_mode=mode)))
    with pytest.raises(ConfigError, match="c_feature_optimizer_mode"):
        config.validate()


@pytest.mark.parametrize("method,backbone", [
    ("ca_gat_mappo", "dual_private_v1"),
    ("factorized_action_gat_qmix", "dual_private_v1"),
    ("c_feature_credit_qmix", "shared_single_v1"),
])
def test_ablation_does_not_silently_apply_to_C_plain_qmix_or_shared(legacy, method, backbone):
    config = matched(legacy)
    config = replace(config, method_id=method, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode=backbone)))
    with pytest.raises(ConfigError, match="route_encoder_base_v1"):
        config.validate()


@pytest.mark.parametrize("method", ["local_only", "heuristic", "random"])
def test_fixed_baselines_inherit_only_the_source_marker(legacy, method):
    config = replace(matched(legacy), method_id=method, mode="evaluation")
    config.validate()


def test_only_four_private_encoder_members_move_and_all_weights_stay_identical(legacy):
    original = QMIXLearner(legacy)
    changed = QMIXLearner(matched(legacy))
    assert state_digest(original.online.state_dict()) == state_digest(changed.online.state_dict())
    assert state_digest(original.target.state_dict()) == state_digest(changed.target.state_dict())
    assert original.online.agent.spec.recurrent_state_dimension == changed.online.agent.spec.recurrent_state_dimension == 256
    before = optimizer_parameter_groups(original)
    after = optimizer_parameter_groups(changed)
    before_rates = {name: group["lr"] for group in before for name in group["parameter_names"]}
    after_rates = {name: group["lr"] for group in after for name in group["parameter_names"]}
    names = {name for name in before_rates if before_rates[name] != after_rates[name]}
    expected = {name for name in before_rates if name.startswith(ROUTE_ENCODER_PREFIXES)}
    assert names == expected and len(names) > 0
    assert sum(p.numel() for name, p in changed.online.named_parameters() if name in names) == 211456
    for name in names:
        assert before_rates[name] == legacy.training.qmix.learning_rate * .1
        assert after_rates[name] == legacy.training.qmix.learning_rate
    assert all(name.startswith(ROUTE_HEAD_PREFIX) for name in after[1]["parameter_names"])
    assert after[1]["parameter_count"] == 35543
    assert after[0]["parameter_count"] == 1598741
    assigned = [name for group in after for name in group["parameter_names"]]
    assert len(assigned) == len(set(assigned)) == len(list(changed.online.parameters()))


@pytest.mark.parametrize("backbone", ["dual_private_v1", "shared_single_v1"])
def test_default_Adam_membership_and_real_updates_equal_independent_legacy_formula(legacy, backbone):
    config = replace(legacy, training=replace(legacy.training, qmix=replace(
        legacy.training.qmix, c_feature_backbone_mode=backbone)))
    learner = QMIXLearner(config)
    expected_model = copy.deepcopy(learner.online)
    # Historical optimizer construction reproduced independently from the
    # published backbone API, without the new optimizer helper or manifest.
    prefixes = tuple("agent.backbone." + name for name in expected_model.agent.backbone.route_parameter_prefixes)
    route = [p for name, p in expected_model.named_parameters() if p.requires_grad and name.startswith(prefixes)]
    route_ids = {id(p) for p in route}
    other = [p for p in expected_model.parameters() if p.requires_grad and id(p) not in route_ids]
    optimizer = torch.optim.Adam([{"params": other}, {"params": route,
        "lr": config.training.qmix.learning_rate * config.training.mappo.route_head_lr_scale}],
        lr=config.training.qmix.learning_rate)
    for index in range(2):
        for model in (learner.online, expected_model):
            for position, parameter in enumerate(model.parameters()):
                parameter.grad = torch.full_like(parameter, (position + 1) * .001 * (index + 1))
        learner.optimizer.step()
        optimizer.step()
    assert state_digest(learner.online.state_dict()) == state_digest(expected_model.state_dict())
    assert state_digest(learner.optimizer.state_dict()) == state_digest(optimizer.state_dict())
    assert optimizer_contract(config) is None
    payload = QMIXTrainer(config).payload("periodic")
    assert "optimizer_parameter_groups" not in payload
    assert "optimizer_partition" not in payload["implementation_contract"]


def test_matching_learning_rate_really_changes_only_expected_first_Adam_moves(legacy):
    before = QMIXLearner(legacy)
    after = QMIXLearner(matched(legacy))
    for learner in (before, after):
        for parameter in learner.online.parameters():
            parameter.grad = torch.ones_like(parameter)
        learner.optimizer.step()
    differences = {name for (name, left), (_, right) in zip(
        before.online.named_parameters(), after.online.named_parameters()) if not torch.equal(left, right)}
    expected = {name for name, _ in before.online.named_parameters() if name.startswith(ROUTE_ENCODER_PREFIXES)}
    assert differences == expected


@pytest.mark.parametrize("tamper", ["mode", "lr", "members", "contract", "audit"])
def test_mode_optimizer_membership_and_saved_lr_tampering_is_rejected(legacy, tamper):
    trainer = QMIXTrainer(matched(legacy))
    data = copy.deepcopy(trainer.payload("periodic"))
    if tamper == "mode":
        data["config_snapshot"]["training"]["qmix"]["c_feature_optimizer_mode"] = LEGACY_OPTIMIZER_MODE
        with pytest.raises(ValueError, match="optimizer mode"):
            validate_checkpoint_contract(data)
        return
    if tamper == "lr":
        data["optimizer"]["param_groups"][0]["lr"] *= .1
    elif tamper == "members":
        groups = data["optimizer"]["param_groups"]
        groups[0]["params"][0], groups[1]["params"][0] = groups[1]["params"][0], groups[0]["params"][0]
    elif tamper == "contract":
        data["implementation_contract"]["optimizer_partition"]["mode"] = LEGACY_OPTIMIZER_MODE
    else:
        data["optimizer_parameter_groups"][0]["parameter_names"].reverse()
    with pytest.raises(ValueError, match="optimizer"):
        validate_optimizer_checkpoint(trainer.learner, data)


def test_cross_mode_budget_extension_is_rejected(legacy):
    with pytest.raises(ValueError, match="scientific settings"):
        validate_budget_extension(legacy, matched(legacy))


@pytest.fixture(scope="module")
def real_resume(tmp_path_factory):
    root = tmp_path_factory.mktemp("d_lr_real_resume")
    config = matched(load_run_config(PROFILE, cli_overrides={
        "training.mappo.training_device": "cpu",
        "training.qmix.checkpoint_interval_steps": 32,
        "output.logs_dir": str(root / "logs"), "output.plots_dir": str(root / "plots"),
        "output.dashboard_logs_dir": str(root / "csv"),
    }))
    continuous = QMIXTrainer(config)
    continuous.train(stop_after_episodes=3)
    partial = QMIXTrainer(config)
    partial.train(stop_after_episodes=2)
    path = root / "step_000064.pt"
    path.write_bytes(checkpoint_bytes(partial.payload("periodic")))
    restored = QMIXTrainer(config)
    restored.restore(path)
    assert state_digest(restored.payload("periodic")) == state_digest(partial.payload("periodic"))
    restored.train(stop_after_episodes=3)
    return partial, continuous, restored, path


def test_real_training_all_credit_losses_active_and_resume_matches_uninterrupted(real_resume):
    partial, continuous, restored, _ = real_resume
    assert partial.steps == 64 and partial.learner.updates == 15
    assert partial.learner.optimizer.state_dict()["state"]
    assert partial.credit_collection_state["pair_count"] > 0
    assert all(seq.hidden.shape[-1] == 256 for seq in partial.replay.sequences)
    for key in ("responsibility_loss", "route_event_loss", "task_value_loss", "tx_pair_loss"):
        assert any(row[key] > 0 for row in partial.updates), key
    assert restored.steps == continuous.steps == 96
    assert state_digest(restored.payload("periodic")) == state_digest(continuous.payload("periodic"))


def test_real_continuation_restore_is_exact_and_rejects_saved_lr_corruption(real_resume, tmp_path):
    partial, _, _, path = real_resume
    restored = QMIXContinuationTrainer.from_checkpoint(partial.config, path)
    assert restored.restore_verification["replayed_environment_steps"] == 0
    assert state_digest(restored.payload("periodic")) == state_digest(partial.payload("periodic"))
    data = copy.deepcopy(partial.payload("periodic"))
    data["optimizer"]["param_groups"][0]["lr"] *= .1
    corrupt = tmp_path / "step_000064.pt"
    corrupt.write_bytes(checkpoint_bytes(data))
    with pytest.raises(ValueError, match="saved optimizer"):
        QMIXContinuationTrainer.from_checkpoint(partial.config, corrupt)


def test_real_restore_cross_mode_rejected_before_Adam_load(real_resume):
    partial, _, _, path = real_resume
    config = replace(partial.config, training=replace(partial.config.training, qmix=replace(
        partial.config.training.qmix, c_feature_optimizer_mode=LEGACY_OPTIMIZER_MODE)))
    with pytest.raises(ValueError, match="identical configuration"):
        QMIXTrainer(config).restore(path)


def test_all_preexisting_34_JSON_files_remain_byte_identical():
    snapshot = ROOT / "metadata/reference/frozen_runtime/pre_d_lr_20261024"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["existing_config_files"]) == 34
    for name in manifest["existing_config_files"]:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == manifest["files"][name]


def test_all_33_loadable_preexisting_profiles_keep_frozen_canonical_identity():
    snapshot = ROOT / "metadata/reference/frozen_runtime/pre_d_lr_20261024"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    names = [name for name in manifest["existing_config_files"]
             if Path(name).name != "configuration_manifest.json"]
    assert len(names) == 33
    script = """
import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from src.config import load_run_config
root=Path(sys.argv[2]);manifest=json.loads((Path(sys.argv[1])/'manifest.json').read_text(encoding='utf-8'))
names=[name for name in manifest['existing_config_files'] if Path(name).name!='configuration_manifest.json']
print(json.dumps({name:load_run_config(root/name).config_hash for name in names},sort_keys=True))
"""
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", script, str(snapshot), str(ROOT)],
                            cwd=ROOT, capture_output=True, text=True, check=False, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    frozen = json.loads(result.stdout)
    current = {name: load_run_config(ROOT / name).config_hash for name in names}
    assert current == frozen

