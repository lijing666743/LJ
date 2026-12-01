"""Engineering tests for the isolated bidirectional QMIX architecture."""

from dataclasses import replace
import math
from pathlib import Path

import pytest
import torch

from src.config import QMIX_CROSS_BACKBONE_MODES, QMIX_FIXED_CROSS_BACKBONE
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.models.c_feature_qmix_bidirectional import BIDIRECTIONAL_MODE
from src.models.factorized_gat_qmix import build_qmix_agent
from src.models.qmix_continuation import QMIXContinuationTrainer, state_digest
from src.models.qmix_replay import optimizer_parameter_groups, validate_optimizer_checkpoint
from src.models.qmix_trainer import QMIXTrainer, validate_checkpoint_contract
from tests.test_c_feature_qmix import config, sample, single_thread
from tests.test_d_event_credit import gradient_map, independent_components, synthetic_case


pytestmark = pytest.mark.skipif(
    BIDIRECTIONAL_MODE not in QMIX_CROSS_BACKBONE_MODES,
    reason="BiFixed is registered only in the isolated runtime",
)


def select(config, mode=BIDIRECTIONAL_MODE):
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode=mode,
    )))


def assert_same_actions(left, right):
    for name in ("utilities", "hidden_out", "indices", "masks", "active", "branch_values", "credit_values"):
        assert state_digest(getattr(left, name)) == state_digest(getattr(right, name)), name
    assert left.proposals == right.proposals


def test_zero_initialization_matches_D_and_reverse_zero_matches_fixed(config, sample):
    original, batch, contracts = sample
    before = torch.random.get_rng_state()
    model = build_qmix_agent(select(config))
    fixed = build_qmix_agent(select(config, QMIX_FIXED_CROSS_BACKBONE))
    assert torch.equal(torch.random.get_rng_state(), before)
    assert all(torch.equal(tensor, model.state_dict()[name]) for name, tensor in original.state_dict().items())

    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    hidden = torch.linspace(-0.2, 0.4, 1024).reshape(1, 4, 256)
    with torch.no_grad():
        assert_same_actions(model.actions(batch, hidden, contracts), original.actions(batch, hidden, contracts))
        main_to_route = 0.5 * torch.eye(128)
        model.route_cross_residual.projection.weight.copy_(main_to_route)
        fixed.route_cross_residual.projection.weight.copy_(main_to_route)
        assert_same_actions(model.actions(batch, hidden, contracts), fixed.actions(batch, hidden, contracts))


def test_reverse_connection_affects_main_scores_and_keeps_independent_state_lanes(config, sample):
    original, batch, contracts = sample
    model = build_qmix_agent(select(config))
    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    hidden = model.initial_hidden()
    with torch.no_grad():
        model.main_cross_residual.projection.weight.copy_(0.4 * torch.eye(128))
        assert state_digest(model._features(batch, hidden)[0][2:]) == state_digest(
            original._features(batch, hidden)[0][2:]
        )
        expected = original.actions(batch, hidden, contracts)
        actual = model.actions(batch, hidden, contracts)
        for key in ("route", "tx_upper", "tx_support", "cpu_support"):
            assert torch.equal(actual.credit_values[key], expected.credit_values[key])
        for key in ("tx_atom_scores", "cpu_atom_scores"):
            assert not torch.equal(actual.credit_values[key], expected.credit_values[key])
        for mask, proposal in zip(contracts[0][0], actual.proposals[0][0], strict=True):
            assert mask.is_legal(proposal)

        for lane, own, other in ((slice(None, 128), slice(None, 128), slice(128, None)),
                                 (slice(128, None), slice(128, None), slice(None, 128))):
            changed = hidden.clone()
            changed[..., lane] = 0.5
            outgoing = model.actions(batch, changed, contracts).hidden_out
            assert not torch.equal(outgoing[..., own], actual.hidden_out[..., own])
            assert torch.equal(outgoing[..., other], actual.hidden_out[..., other])


@pytest.mark.parametrize("receiving", ["main", "route"])
def test_each_projection_learns_and_donor_is_detached(config, sample, receiving):
    _, batch, _ = sample
    model = build_qmix_agent(select(config))
    adapter = getattr(model, f"{receiving}_cross_residual")
    with torch.no_grad():
        adapter.projection.weight.copy_(0.4 * torch.eye(128))
    main, route, _ = model._features(batch, model.initial_hidden())
    destination = main[0] if receiving == "main" else route[0]
    destination.square().sum().backward()
    assert torch.isfinite(adapter.projection.weight.grad).all()
    assert adapter.projection.weight.grad.count_nonzero() > 0
    donor = model.backbone.route_graph_encoder if receiving == "main" else model.backbone.graph_encoder
    assert all(param.grad is None for param in donor.parameters())


def test_optimizer_groups_and_auxiliary_gradient_boundaries(config):
    selected = select(config)
    learner, output, sequence, replay, role_target = synthetic_case(selected)
    groups = optimizer_parameter_groups(learner)
    assert "agent.main_cross_residual.projection.weight" in groups[0]["parameter_names"]
    assert "agent.route_cross_residual.projection.weight" in groups[1]["parameter_names"]
    assert groups[0]["lr"] == pytest.approx(selected.training.qmix.learning_rate)
    assert groups[1]["lr"] == pytest.approx(
        selected.training.qmix.learning_rate * selected.training.mappo.route_head_lr_scale
    )
    role, event, value, pair = independent_components(
        learner.online, learner.target, output, sequence, replay, role_target,
    )

    def names(loss):
        return {name for name, gradient in gradient_map(loss, learner.online).items() if gradient.count_nonzero()}

    assert {"agent.main_cross_residual.projection.weight", "agent.route_cross_residual.projection.weight"} <= names(role)
    assert "agent.route_cross_residual.projection.weight" in names(event)
    assert "agent.main_cross_residual.projection.weight" not in names(event)
    assert all(name.startswith("route_task_value.") for name in names(value))
    assert all(name.startswith("agent.backbone.tx_upper_private.") for name in names(pair))


def test_cpu_training_restore_and_frozen_evaluation(config):
    base = select(config)
    selected = replace(base, training=replace(
        base.training,
        mappo=replace(base.training.mappo, rollout_length_slots=32, sequence_minibatch_size=1),
        qmix=replace(base.training.qmix, max_training_episodes=2, max_training_environment_steps=64,
                     checkpoint_interval_steps=32, target_update_interval_updates=2),
    ))
    trainer = QMIXTrainer(selected)
    trainer.train(write_checkpoints=True, stop_after_episodes=1)
    paths = selected.artifact_paths()
    periodic = Path(paths["checkpoint_directory"]) / "step_000032.pt"
    restored = QMIXContinuationTrainer.from_checkpoint(selected, periodic)
    assert restored.restore_verification["environment_steps_executed"] == 0
    assert restored.restore_verification["optimizer_updates_executed"] == 0
    assert restored.learner.optimizer.state_dict()["state"]
    trainer.train(write_checkpoints=True)
    restored.train()
    assert state_digest(restored.payload("final")) == state_digest(trainer.payload("final"))
    assert trainer.steps == 64 and trainer.learner.updates == 15
    assert all(math.isfinite(update["gradient_norm"]) for update in trainer.updates)
    for agent in (trainer.learner.online.agent, trainer.learner.target.agent):
        assert agent.main_cross_residual.projection.weight.count_nonzero()
        assert agent.route_cross_residual.projection.weight.count_nonzero()
    final = Path(paths["final_checkpoint"])
    runner = QMIXEvaluationRunner(replace(selected, mode="evaluation"), final, expected_training_steps=64)
    before = state_digest(runner.agent.state_dict())
    assert runner.episode(selected.method_id, 1042).episode_horizon == 32
    assert state_digest(runner.agent.state_dict()) == before

    payload = trainer.payload("final")
    validate_checkpoint_contract(payload)
    del payload["implementation_contract"]["optimizer_partition"]["main_adapter_prefix"]
    with pytest.raises(ValueError, match="optimizer mode/partition"):
        validate_optimizer_checkpoint(trainer.learner, payload)
