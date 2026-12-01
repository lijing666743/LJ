"""Independent event-only loss and identity checks, not experimental results.

The one-slot credit records below are explicit synthetic unit-test fixtures.
They exercise the real D forward graph without learning or fabricating a run.
Real environment training, nonempty restoration and freezing are separate gates.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.config import ConfigError, _construct_run_config, load_run_config
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.models.c_feature_qmix_credit import (
    CREDIT_CONTRACT, auxiliary_losses, credit_contract, task_credit_labels,
)
from src.models.qmix_continuation import state_digest, validate_budget_extension
from src.models.qmix_replay import QMIXLearner, optimizer_parameter_groups
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, validate_checkpoint_contract
from tests.test_c_feature_qmix import sample as matched_sample


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json"
ON = "event_q_on_v1"
OFF = "event_q_off_v1"
BACKBONES = ("dual_private_v1", "shared_single_v1")


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def config(tmp_path):
    return load_run_config(PROFILE, cli_overrides={
        "training.mappo.training_device": "cpu",
        "output.logs_dir": str(tmp_path / "logs"),
        "output.plots_dir": str(tmp_path / "plots"),
        "output.dashboard_logs_dir": str(tmp_path / "dashboard"),
    })


def changed(config, *, backbone=None, event=OFF, **qmix_changes):
    qmix_changes["route_event_supervision_mode"] = event
    if backbone is not None:
        qmix_changes["c_feature_backbone_mode"] = backbone
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, **qmix_changes)))


def synthetic_case(config):
    """Real network, legal synthetic action supports, explicit test-only labels."""
    learner = QMIXLearner(config)
    _, batch, contracts = matched_sample.__wrapped__(config)
    output = learner.online.agent.actions(batch, learner.online.agent.initial_hidden(), contracts)
    agents = learner.online.agent.spec.uav_count
    state_dim = learner.online.agent.spec.centralized_state_dim
    features = [0.1] * (10 + 2 * agents)
    before = [{"source_uav": source, "task_id": source, "features": list(features)}
              for source in range(agents)]
    record = {"slot": 0, "global_step": 0, "agent_reward": [0.05] * agents,
              "team_reward": 0.05 * agents, "before": before, "after": [],
              "terminals": [{"source_uav": source, "task_id": source, "slot": 0,
                             "outcome": "done", "payoff": 1.0 + 0.1 * source}
                            for source in range(agents)],
              "decisions": [{"source_uav": source, "task_id": source, "slot": 0,
                             "route": output.proposals[0][0][source].route}
                            for source in range(agents)],
              "tx_pairs": [{"source": 0, "G_T": 1.25, "G_I": -0.25}]}
    sequence = SimpleNamespace(episode=0, first_slot=0, length=1,
        state=torch.linspace(-0.1, 0.2, state_dim).reshape(1, 1, state_dim))
    replay = SimpleNamespace(credit_records={0: [record]})
    role_target = output.utilities.detach() + 0.35
    return learner, output, sequence, replay, role_target


def independent_components(online, target, output, sequence, replay, role_target):
    """Historical five-term algebra, independent of the production sum/mode."""
    routes, values = task_credit_labels(target, sequence, replay, 0.99, "cpu")
    role = 0.5 * (output.utilities - role_target).square().mean()
    event_predictions = torch.stack([
        output.credit_values["route"][0, ti, ai, output.indices["route"][0, ti, ai]]
        for ti, ai, _, _ in routes])
    event = 0.5 * (event_predictions - event_predictions.new_tensor(
        [label for _, _, label, _ in routes])).square().mean()
    states = torch.stack([sequence.state[0, ti] for ti, _, _ in values])
    task_predictions = online.route_task_value(states, states.new_tensor(
        [features for _, features, _ in values]))
    value = 0.5 * (task_predictions - task_predictions.new_tensor(
        [label for _, _, label in values])).square().mean()
    pair = replay.credit_records[0][0]["tx_pairs"][0]
    binary = output.credit_values["tx_upper"][0, 0, pair["source"]]
    paired = 0.5 * ((binary[1] - binary[0]) - (pair["G_T"] - pair["G_I"])).square()
    return role, event, value, paired


def gradient_map(loss, model):
    named = tuple(model.named_parameters())
    values = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True, retain_graph=True)
    return {name: torch.zeros_like(parameter) if value is None else value
            for (name, parameter), value in zip(named, values)}


def test_default_identity_and_off_roundtrip_are_explicit(config):
    assert config.training.qmix.route_event_supervision_mode == ON
    assert "route_event_supervision_mode" not in config.resolved_dict()["training"]["qmix"]
    assert changed(config, event=ON).config_hash == config.config_hash
    off = changed(config)
    assert off.config_hash != config.config_hash
    assert off.resolved_dict()["training"]["qmix"]["route_event_supervision_mode"] == OFF
    rebuilt = _construct_run_config({key: value for key, value in off.snapshot_dict().items()
                                     if key != "_metadata"})
    assert rebuilt.config_hash == off.config_hash


@pytest.mark.parametrize("mode", ["", "off", False, 0, None])
def test_invalid_event_mode_cannot_be_silently_treated_as_on_or_off(config, mode):
    with pytest.raises(ConfigError, match="route_event_supervision_mode"):
        changed(config, event=mode).validate()


@pytest.mark.parametrize("method", ["ca_gat_mappo", "factorized_action_gat_qmix"])
def test_D_event_switch_is_not_a_C_or_plain_QMIX_switch(config, method):
    with pytest.raises(ConfigError, match="event_q_off_v1|route_event_supervision_mode"):
        replace(changed(config), method_id=method).validate()


@pytest.mark.parametrize("method", ["local_only", "random", "heuristic"])
def test_fixed_evaluation_baselines_may_inherit_the_source_marker(config, method):
    replace(changed(config), method_id=method, mode="evaluation").validate()


@pytest.mark.parametrize("backbone", BACKBONES)
def test_event_mode_preserves_weights_random_state_capacity_and_Adam_partition(config, backbone):
    before_rng = torch.random.get_rng_state().clone()
    on = QMIXLearner(changed(config, backbone=backbone, event=ON))
    off = QMIXLearner(changed(config, backbone=backbone))
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert state_digest(on.online.state_dict()) == state_digest(off.online.state_dict())
    assert state_digest(on.target.state_dict()) == state_digest(off.target.state_dict())
    assert optimizer_parameter_groups(on) == optimizer_parameter_groups(off)
    assert sum(p.numel() for p in on.online.parameters()) == sum(p.numel() for p in off.online.parameters())
    assert on.online.agent.spec.recurrent_state_dimension == off.online.agent.spec.recurrent_state_dimension


@pytest.mark.parametrize("backbone", BACKBONES)
def test_production_off_loss_and_full_preclip_gradient_remove_only_the_event_term(config, backbone):
    learner, output, sequence, replay, role_target = synthetic_case(changed(config, backbone=backbone))
    role, event, value, paired = independent_components(
        learner.online, learner.target, output, sequence, replay, role_target)
    official_off, stats = auxiliary_losses(learner.online, learner.target, sequence, output,
        replay, 0.99, role_target, "cpu")
    old_auxiliary = role + event + 0.5 * value + 0.5 * paired
    # Use the real mixer for the common team objective, not just a mock scalar.
    team_prediction = learner.online.mixer(output.utilities, sequence.state)
    team = 0.5 * (team_prediction - team_prediction.detach() - 0.45).square().mean()
    torch.testing.assert_close(official_off, role + 0.5 * value + 0.5 * paired, rtol=1e-6, atol=1e-6)
    actual = gradient_map(team + official_off, learner.online)
    original = gradient_map(team + old_auxiliary, learner.online)
    event_gradient = gradient_map(event, learner.online)
    for name in actual:
        torch.testing.assert_close(actual[name], original[name] - event_gradient[name], rtol=3e-4, atol=2e-5,
                                   msg=lambda message: f"{name}: {message}")
    assert stats["route_event_loss"] == pytest.approx(float(event.detach()))
    assert stats["route_event_optimized_loss"] == 0.0
    assert stats["route_event_supervision_coefficient"] == 0.0
    assert stats["route_event_applied_samples"] == 0
    assert stats["route_credit_samples"] == 4
    assert stats["task_value_samples"] == 4 and stats["tx_pair_samples"] == 1
    assert all(parameter.grad is None for parameter in learner.target.parameters())


@pytest.mark.parametrize("backbone", BACKBONES)
def test_off_retains_task_value_pair_and_Route_learning_but_no_label_gradient(config, backbone):
    learner, output, sequence, replay, role_target = synthetic_case(changed(config, backbone=backbone))
    role, event, value, paired = independent_components(
        learner.online, learner.target, output, sequence, replay, role_target)
    role_gradient = gradient_map(role, learner.online)
    value_gradient = gradient_map(value, learner.online)
    pair_gradient = gradient_map(paired, learner.online)
    assert any(tensor.abs().sum() > 0 for name, tensor in role_gradient.items()
               if name.startswith("agent.backbone.action_heads.route."))
    assert any(tensor.abs().sum() > 0 for name, tensor in value_gradient.items()
               if name.startswith("route_task_value."))
    assert any(tensor.abs().sum() > 0 for name, tensor in pair_gradient.items()
               if name.startswith("agent.backbone.tx_upper_private."))
    encoder_prefix = "agent.backbone.route_" if backbone == "dual_private_v1" else "agent.backbone."
    encoder_names = ("self_encoder.", "public_encoder.", "graph_encoder.", "gru.")
    selected = [name for name in value_gradient
                if any(name.startswith(encoder_prefix + suffix) for suffix in encoder_names)]
    assert selected and all(value_gradient[name].count_nonzero() == 0 for name in selected)
    assert all(pair_gradient[name].count_nonzero() == 0 for name in selected)
    routes, values = task_credit_labels(learner.target, sequence, replay, 0.99, "cpu")
    assert all(isinstance(row[2], float) for row in routes + values)
    assert event.requires_grad and value.requires_grad and paired.requires_grad
    assert all(parameter.grad is None for parameter in learner.target.parameters())


@pytest.mark.parametrize("backbone", BACKBONES)
def test_on_path_matches_historical_independent_sum_and_statistics(config, backbone):
    learner, output, sequence, replay, role_target = synthetic_case(
        changed(config, backbone=backbone, event=ON))
    role, event, value, paired = independent_components(
        learner.online, learner.target, output, sequence, replay, role_target)
    actual, stats = auxiliary_losses(learner.online, learner.target, sequence, output,
        replay, 0.99, role_target, "cpu")
    torch.testing.assert_close(actual, role + event + 0.5 * value + 0.5 * paired, rtol=0, atol=0)
    assert set(stats) == {"responsibility_loss", "route_event_loss", "task_value_loss", "tx_pair_loss",
                          "route_credit_samples", "task_value_samples", "tx_pair_samples"}
    assert credit_contract(ON) == CREDIT_CONTRACT
    modified = credit_contract(ON)
    modified["route_event_q_coefficient"] = -1
    assert CREDIT_CONTRACT["route_event_q_coefficient"] == 1.0


@pytest.mark.parametrize("backbone", BACKBONES)
def test_zeroing_PPO_task_event_coefficient_does_not_disable_the_QMIX_event_loss(config, backbone):
    learner, output, sequence, replay, role_target = synthetic_case(
        changed(config, backbone=backbone, event=ON))
    before, before_stats = auxiliary_losses(learner.online, learner.target, sequence, output,
        replay, 0.99, role_target, "cpu")
    actor_config = learner.online.agent.config
    ppo_changed = replace(actor_config, training=replace(actor_config.training, mappo=replace(
        actor_config.training.mappo, route_task_credit_coefficient=0.0)))
    ppo_changed.validate()
    learner.online.agent.config = ppo_changed
    after, after_stats = auxiliary_losses(learner.online, learner.target, sequence, output,
        replay, 0.99, role_target, "cpu")
    assert torch.equal(before, after)
    assert before_stats == after_stats and after_stats["route_event_loss"] > 0


def test_off_still_consumes_trained_value_at_Defer_binding_and_live_frontier(config):
    learner, output, sequence, replay, role_target = synthetic_case(changed(config))

    class KnownFrozenValue(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("known", torch.tensor(2.0))
            self.grad_modes = []

        def forward(self, state, task):
            self.grad_modes.append(torch.is_grad_enabled())
            return self.known.expand(state.shape[:-1])

    known = KnownFrozenValue()
    learner.target.route_task_value = known
    task = copy.deepcopy(replay.credit_records[0][0]["before"][0])
    rows = []
    for slot in range(3):
        rows.append({"slot": slot, "before": [task], "after": [task], "terminals": [],
                     "decisions": ([{"source_uav": 0, "task_id": 0, "slot": slot,
                                     "route": "defer" if slot == 0 else "local"}]
                                   if slot < 2 else []), "tx_pairs": []})
    replay.credit_records = {0: rows}
    replay.sequences = [SimpleNamespace(episode=0, first_slot=0, length=3,
        state=sequence.state.expand(1, 3, -1).clone(), next_state=sequence.state.clone())]
    routes, values = task_credit_labels(learner.target, sequence, replay, 0.99, "cpu")
    assert routes[0][2] == pytest.approx(0.99 ** 2 * 2.0)
    assert routes[0][3] == "binding_value_bootstrap"
    assert values[0][2] == pytest.approx(0.99 ** 3 * 2.0)
    loss, stats = auxiliary_losses(learner.online, learner.target, sequence, output, replay,
        0.99, role_target, "cpu")
    assert loss.requires_grad and stats["task_value_loss"] > 0
    assert stats["task_value_samples"] == 1 and stats["route_event_applied_samples"] == 0
    assert known.grad_modes and not any(known.grad_modes)
    gradients = gradient_map(loss, learner.online)
    assert any(tensor.abs().sum() > 0 for name, tensor in gradients.items()
               if name.startswith("route_task_value."))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_off_contract_and_checkpoint_cannot_be_mislabeled_as_on(config, backbone, tmp_path):
    on = changed(config, backbone=backbone, event=ON)
    off = changed(config, backbone=backbone)
    trainer = QMIXTrainer(off)
    payload = trainer.payload("periodic")
    validate_checkpoint_contract(payload)
    assert payload["implementation_contract"]["credit"]["route_event_q_coefficient"] == 0.0
    path = tmp_path / "synthetic_initial_checkpoint.pt"
    path.write_bytes(checkpoint_bytes(payload))
    with patch("torch.optim.Adam.load_state_dict", side_effect=AssertionError("must reject before Adam load")):
        with pytest.raises(ValueError, match="identical configuration|event|credit"):
            QMIXTrainer(on).restore(path)
    tampered = copy.deepcopy(payload)
    tampered["config_snapshot"]["training"]["qmix"]["route_event_supervision_mode"] = ON
    with pytest.raises(ValueError, match="credit|event"):
        validate_checkpoint_contract(tampered)
    with pytest.raises(ValueError, match="scientific settings"):
        validate_budget_extension(off, on)
    evaluation = replace(on, mode="evaluation")
    with pytest.raises(ValueError, match="event|credit"):
        QMIXEvaluationRunner(evaluation, path, checkpoint_purpose="development_checkpoint")


def test_frozen_preexisting_JSON_profiles_are_unchanged_and_keep_identity():
    snapshot = ROOT / "metadata/reference/frozen_runtime/pre_d_event_20261025"
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    profiles = [name for name in manifest["files"] if name.startswith("experiments/") and name.endswith(".json")]
    assert profiles
    for name in profiles:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == manifest["files"][name]
        payload = json.loads((ROOT / name).read_text(encoding="utf-8"))
        # The historical E16 preset is a menu descriptor, not a RunConfig.
        if "method_id" not in payload:
            continue
        config = load_run_config(ROOT / name)
        assert "route_event_supervision_mode" not in config.resolved_dict()["training"]["qmix"]

