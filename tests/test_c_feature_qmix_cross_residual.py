"""CPU checks for Main-to-Route residuals on the production D path."""

from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import QMIX_FIXED_CROSS_BACKBONE, QMIX_GATED_CROSS_BACKBONE, load_run_config
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.models.ca_gat_mappo import stack_actor_time
from src.models.c_feature_qmix_cross_residual import (
    CrossResidualCFeatureQNetwork,
    MainToRouteResidual,
)
from src.models.c_feature_qmix_collection import FrozenQShadowSampler
from src.models.c_feature_qmix_credit import auxiliary_losses
from src.models.factorized_gat_qmix import build_qmix_agent
from src.models.qmix_continuation import QMIXContinuationTrainer, state_digest, validate_budget_extension
from src.models.qmix_replay import optimizer_parameter_groups
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, validate_checkpoint_contract
from tests.test_c_feature_qmix import config, sample, single_thread
from tests.test_d_event_credit import gradient_map, independent_components, synthetic_case


def cross_config(config, gated):
    mode = QMIX_GATED_CROSS_BACKBONE if gated else QMIX_FIXED_CROSS_BACKBONE
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode=mode,
    )))


@pytest.mark.parametrize("gated", [False, True])
def test_zero_projection_preserves_D_forward(config, sample, gated):
    reference, batch, contracts = sample
    rng = torch.random.get_rng_state()
    network = build_qmix_agent(cross_config(config, gated))
    assert torch.equal(torch.random.get_rng_state(), rng)
    for name, value in reference.state_dict().items():
        assert torch.equal(value, network.state_dict()[name])

    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    hidden = torch.linspace(-0.3, 0.4, 1024).reshape(1, 4, 256)
    with torch.no_grad():
        expected = reference.actions(batch, hidden, contracts)
        actual = network.actions(batch, hidden, contracts)
        assert state_digest(network._features(batch, hidden)) == state_digest(
            reference._features(batch, hidden)
        )
    assert actual.proposals == expected.proposals
    for name in ("utilities", "hidden_out", "indices", "masks", "active", "branch_values", "credit_values"):
        assert state_digest(getattr(actual, name)) == state_digest(getattr(expected, name)), name


@pytest.mark.parametrize("gated", [False, True])
def test_nonzero_projection_changes_only_route_recurrence(config, sample, gated):
    reference, batch, contracts = sample
    network = build_qmix_agent(cross_config(config, gated))
    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    hidden = network.initial_hidden()
    start_main = hidden.clone()
    start_main[..., :128] = 0.5
    start_route = hidden.clone()
    start_route[..., 128:] = -0.5
    with torch.no_grad():
        network.route_cross_residual.projection.weight.copy_(0.5 * torch.eye(128))
        main, route, outgoing = network._features(batch, hidden)
        expected_main, expected_route, _ = reference._features(batch, hidden)
        assert state_digest(main) == state_digest(expected_main)
        assert state_digest(route[2:]) == state_digest(expected_route[2:])
        assert not torch.equal(route[0], expected_route[0])
        assert not torch.equal(route[1], expected_route[1])
        assert not torch.equal(outgoing, network.encode(batch, start_main)[1])
        assert torch.equal(outgoing[..., 128:], network.encode(batch, start_main)[1][..., 128:])
        assert torch.equal(outgoing[..., :128], network.encode(batch, start_route)[1][..., :128])

        expected = reference.actions(batch, hidden, contracts)
        actual = network.actions(batch, hidden, contracts)
        assert not torch.equal(actual.branch_values["route"], expected.branch_values["route"])
        for name in expected.branch_values.keys() - {"route"}:
            assert torch.equal(actual.branch_values[name], expected.branch_values[name])
        for name in ("tx_upper", "tx_atom_scores", "cpu_atom_scores", "tx_support", "cpu_support"):
            assert torch.equal(actual.credit_values[name], expected.credit_values[name])


def test_projection_learns_first_and_gate_learns_from_nonzero_message():
    adapter = MainToRouteResidual(2, gated=True)
    main = torch.tensor([[0.4, -0.3]], requires_grad=True)
    route = torch.tensor([[-0.4, 0.6]], requires_grad=True)
    adapter(main, route).sum().backward()
    assert main.grad is None
    assert torch.equal(route.grad, torch.ones_like(route))
    assert adapter.projection.weight.grad.abs().sum() > 0
    assert torch.count_nonzero(adapter.gate.weight.grad) == 0

    adapter.zero_grad()
    with torch.no_grad():
        adapter.projection.weight.copy_(torch.eye(2))
        adapter.gate.weight[0, 2] = 2.0
    both = torch.cat((main.detach(), -main.detach())).requires_grad_()
    received = adapter(both, route.expand_as(both))
    weights = (received - route)[:, 0] / both[:, 0].tanh()
    assert 0 < weights[1] < weights[0] < 0.2
    received[0].sum().backward()
    assert both.grad is None
    assert adapter.gate.weight.grad.abs().sum() > 0
    assert adapter.gate.bias.grad.abs().sum() > 0


@pytest.mark.parametrize("gated", [False, True])
def test_route_optimizer_and_independent_auxiliary_gradients(config, gated):
    initialize = CrossResidualCFeatureQNetwork.__init__

    def initialize_with_test_projection(agent, config):
        initialize(agent, config)
        with torch.no_grad():
            agent.route_cross_residual.projection.weight.copy_(0.5 * torch.eye(128))

    config = cross_config(config, gated)
    with patch.object(CrossResidualCFeatureQNetwork, "__init__", initialize_with_test_projection):
        learner, output, sequence, replay, role_target = synthetic_case(config)
    online, target = learner.online, learner.target
    assert state_digest(online.state_dict()) == state_digest(target.state_dict())
    assert all(not parameter.requires_grad for parameter in target.parameters())
    groups = optimizer_parameter_groups(learner)
    adapter_names = {
        name for name, _ in online.named_parameters() if name.startswith("agent.route_cross_residual.")
    }
    assert len(adapter_names) == (3 if gated else 1)
    assert adapter_names.isdisjoint(groups[0]["parameter_names"])
    assert adapter_names.issubset(groups[1]["parameter_names"])
    assert groups[1]["lr"] == pytest.approx(
        config.training.qmix.learning_rate * config.training.mappo.route_head_lr_scale
    )

    role, event, value, pair = independent_components(online, target, output, sequence, replay, role_target)
    official, stats = auxiliary_losses(online, target, sequence, output, replay, 0.99, role_target, "cpu")
    torch.testing.assert_close(official, role + event + 0.5 * value + 0.5 * pair)
    assert [stats[name] for name in ("route_credit_samples", "task_value_samples", "tx_pair_samples")] == [4, 4, 1]

    def gradient_names(loss):
        return {name for name, value in gradient_map(loss, online).items() if value.count_nonzero()}

    event_names = gradient_names(event)
    assert adapter_names.issubset(event_names)
    assert any(name.startswith("agent.backbone.route_gru.") for name in event_names)
    assert all(name.startswith(("agent.backbone.route_", "agent.backbone.action_heads.route.",
                                "agent.route_cross_residual.")) for name in event_names)
    value_names = gradient_names(value)
    assert value_names and all(name.startswith("route_task_value.") for name in value_names)
    pair_names = gradient_names(pair)
    assert pair_names and all(name.startswith("agent.backbone.tx_upper_private.") for name in pair_names)

    frozen = FrozenQShadowSampler(online.agent, config, version=0)
    assert state_digest(frozen.q_agent.state_dict()) == state_digest(online.agent.state_dict())
    assert not frozen.q_agent.training
    assert all(not parameter.requires_grad for parameter in frozen.q_agent.parameters())
    assert frozen.q_agent.route_cross_residual is not online.agent.route_cross_residual


@pytest.mark.parametrize("gated", [False, True])
def test_cross_mode_identity_restore_and_mismatches(config, tmp_path, gated):
    selected = cross_config(config, gated)
    other = cross_config(config, not gated)
    trainer = QMIXTrainer(selected)
    assert type(trainer.learner.online.agent) is CrossResidualCFeatureQNetwork
    assert state_digest(trainer.learner.online.state_dict()) == state_digest(
        trainer.learner.target.state_dict()
    )
    assert len({config.config_hash, selected.config_hash, other.config_hash}) == 3
    with pytest.raises(ValueError, match="requires C-feature QMIX"):
        replace(selected, method_id="ca_gat_mappo").validate()

    checkpoint = tmp_path / "fresh-periodic-test.pt"
    payload = trainer.payload("periodic")
    validate_checkpoint_contract(payload)
    checkpoint.write_bytes(checkpoint_bytes(payload))
    restored = QMIXTrainer(selected)
    restored.restore(checkpoint)
    assert state_digest(restored.payload("periodic")) == state_digest(payload)
    for wrong in (config, other):
        with pytest.raises(ValueError, match="identical configuration"):
            QMIXTrainer(wrong).restore(checkpoint)
        with pytest.raises(ValueError, match="backbone mode"):
            QMIXEvaluationRunner(replace(wrong, mode="evaluation"), checkpoint,
                                 checkpoint_purpose="development_checkpoint")
    with pytest.raises(ValueError, match="cannot change scientific settings"):
        validate_budget_extension(selected, other)

    payload["optimizer"]["param_groups"][1]["lr"] *= 10
    corrupt = tmp_path / "corrupt-optimizer-test.pt"
    corrupt.write_bytes(checkpoint_bytes(payload))
    with pytest.raises(ValueError, match="optimizer learning rates"):
        restored.restore(corrupt)

    payload["implementation_contract"]["architecture"]["backbone_mode"] = other.training.qmix.c_feature_backbone_mode
    with pytest.raises(ValueError, match="checkpoint architecture"):
        validate_checkpoint_contract(payload)


@pytest.mark.parametrize("name,mode", [
    ("fixed", QMIX_FIXED_CROSS_BACKBONE), ("gated", QMIX_GATED_CROSS_BACKBONE),
])
def test_development_profile_matches_original_D42(name, mode):
    root = Path(__file__).resolve().parents[1] / "experiments"
    baseline = load_run_config(root / "strong-baselines/configs/c-feature-credit-qmix-seed42-40k.json")
    profile = load_run_config(root / f"ablations/d-main-to-route/d-main-to-route-{name}-seed42-40k.json")
    simplified = profile.resolved_dict()
    baseline_fields = baseline.resolved_dict()
    assert simplified["training"]["qmix"].pop("c_feature_backbone_mode") == mode
    for key in ("logs_dir", "plots_dir", "dashboard_logs_dir"):
        assert simplified["output"][key] != baseline_fields["output"][key]
        simplified["output"][key] = baseline_fields["output"][key]
    assert simplified == baseline_fields


@pytest.mark.parametrize("gated", [False, True])
def test_causal_sequence_greedy_support_and_episode_reset(config, sample, gated):
    _, batch, contracts = sample
    network = build_qmix_agent(cross_config(config, gated))
    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    reset = replace(batch, episode_starts=torch.ones_like(batch.episode_starts))
    steps = (batch, batch, reset, batch)
    state = torch.linspace(-0.2, 0.4, 1024).reshape(1, 4, 256)
    with torch.no_grad():
        network.route_cross_residual.projection.weight.copy_(0.5 * torch.eye(128))
        result = network.actions(stack_actor_time(steps), state, (contracts[0] * len(steps),))
        greedy = []
        utility = []
        for step in steps:
            actions = network.actions(step, state, contracts)
            greedy.append(actions.proposals[0][0])
            utility.append(actions.utilities)
            state = actions.hidden_out
            teacher = network.actions(step, network.initial_hidden(), contracts, proposals=actions.proposals)
            assert teacher.proposals == actions.proposals
            for mask, proposal in zip(contracts[0][0], actions.proposals[0][0]):
                assert mask.is_legal(proposal)
            values = actions.credit_values
            best_route = values["route"].masked_fill(~actions.masks["route"], -torch.inf).amax(-1)
            best_tx = values["tx_atom_scores"].masked_fill(~values["tx_support"], -torch.inf).amax(-1)
            best_cpu = values["cpu_atom_scores"].masked_fill(~values["cpu_support"], -torch.inf).amax(-1)
            torch.testing.assert_close(actions.utilities, values["state_value"] + best_route + best_tx + best_cpu)
        assert result.proposals == (tuple(greedy),)
        torch.testing.assert_close(result.utilities, torch.cat(utility, dim=1))
        torch.testing.assert_close(result.hidden_out, state)
        after_reset = network.actions(stack_actor_time(steps[2:]), network.initial_hidden(),
                                      (contracts[0] * 2,))
        torch.testing.assert_close(result.hidden_out, after_reset.hidden_out)


@pytest.mark.parametrize("gated", [False, True])
def test_cpu_smoke_update_target_exact_resume_and_frozen_inference(config, gated):
    """Use 64 factual steps per mode and one 32-slot frozen smoke scene."""
    selected = cross_config(config, gated)
    selected = replace(selected, training=replace(
        selected.training,
        mappo=replace(selected.training.mappo, rollout_length_slots=32, sequence_minibatch_size=1),
        qmix=replace(selected.training.qmix, max_training_episodes=2, max_training_environment_steps=64,
                     checkpoint_interval_steps=32, target_update_interval_updates=2),
    ))
    trainer = QMIXTrainer(selected)
    trainer.train(write_checkpoints=True, stop_after_episodes=1)
    paths = selected.artifact_paths()
    periodic = Path(paths["checkpoint_directory"]) / "step_000032.pt"
    restored = QMIXContinuationTrainer.from_checkpoint(selected, periodic)
    assert restored.restore_verification["source_steps"] == 32
    assert restored.restore_verification["optimizer_updates_executed"] == 0
    assert restored.restore_verification["environment_steps_executed"] == 0
    assert restored.learner.optimizer.state_dict()["state"]
    assert restored.steps == 32 and restored.learner.updates == 7
    assert restored.credit_collection_state["pair_count"] > 0
    assert all(seq.hidden.shape[-1] == 256 for seq in restored.replay.sequences)

    trainer.train(write_checkpoints=True)
    restored.train()
    assert state_digest(trainer.payload("final")) == state_digest(restored.payload("final"))
    assert trainer.steps == 64 and trainer.learner.updates == 15
    assert sum(update["target_updated"] for update in trainer.updates) == 7
    assert all(math.isfinite(update["gradient_norm"]) for update in trainer.updates)
    assert all(sum(update[key] for update in trainer.updates) > 0
               for key in ("route_credit_samples", "task_value_samples", "tx_pair_samples"))
    slow_lr = selected.training.qmix.learning_rate * selected.training.mappo.route_head_lr_scale
    assert all(row["route_encoder_learning_rate"] == row["route_adapter_learning_rate"] == slow_lr
               for row in trainer.episodes)
    online = trainer.learner.online.agent.route_cross_residual
    target = trainer.learner.target.agent.route_cross_residual
    assert online.projection.weight.count_nonzero()
    assert target.projection.weight.count_nonzero()
    if gated:
        assert online.gate.weight.count_nonzero()
        assert target.gate.weight.count_nonzero()

    final = Path(paths["final_checkpoint"])
    extended = replace(
        selected,
        training=replace(selected.training, qmix=replace(
            selected.training.qmix, max_training_episodes=3, max_training_environment_steps=96,
        )),
        output=replace(
            selected.output,
            logs_dir=selected.output.logs_dir + "-extended",
            plots_dir=selected.output.plots_dir + "-extended",
            dashboard_logs_dir=selected.output.dashboard_logs_dir + "-extended",
        ),
    )
    extension = QMIXContinuationTrainer.from_checkpoint(extended, final, extend=True)
    assert extension.restore_verification["environment_steps_executed"] == 0
    assert extension.restore_verification["target_steps"] == 96
    assert extension.steps == 64 and extension.learner.updates == 15
    assert extension.budget_extension["ancestors"][0]["steps"] == 64
    assert state_digest(extension.learner.optimizer.state_dict()) == state_digest(
        trainer.learner.optimizer.state_dict()
    )

    runner = QMIXEvaluationRunner(replace(selected, mode="evaluation"), final, expected_training_steps=64)
    before = state_digest(runner.agent.state_dict())
    result = runner.episode(selected.method_id, 1042)
    assert result.episode_horizon == 32
    assert state_digest(runner.agent.state_dict()) == before
    assert not runner.agent.training and all(not param.requires_grad for param in runner.agent.parameters())
