"""Verify the only treatment change and run a small full-state CPU smoke test."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.config import QMIX_SERVICE_MARGIN_DUAL_GRU
from src.models.ca_gat_mappo import stack_actor_time
from src.models.c_feature_qmix_service_margin import MARGIN_INDEX, route_margin_inputs
from src.models.factorized_gat_qmix import build_qmix_agent
from src.models.qmix_continuation import CONTINUITY_KEYS, QMIXContinuationTrainer, state_digest
from src.models.qmix_replay import optimizer_parameter_groups
from src.models.qmix_trainer import QMIXTrainer, qmix_checkpoint_path
from src.models.route_physical_relations import FEATURE_FIELDS
from tests.test_c_feature_qmix import sample as reference_sample
from tests.test_c_feature_qmix_shared_graph import candidate_config
from tests.test_c_feature_shared_backbone import config, single_thread


def gated_config(base):
    return replace(base, training=replace(base.training, qmix=replace(
        base.training.qmix, c_feature_backbone_mode=QMIX_SERVICE_MARGIN_DUAL_GRU,
    )))


def test_initial_weights_scoring_and_both_lanes(config):
    _, batch, masks = reference_sample.__wrapped__(config)
    ordinary = build_qmix_agent(candidate_config(config))
    altered = build_qmix_agent(gated_config(config))
    old, new = ordinary.state_dict(), altered.state_dict()
    assert set(new) - set(old) == {"route_margin_weight"}
    assert all(torch.equal(p, new[k]) for k, p in old.items())
    assert torch.equal(new["route_margin_weight"], torch.zeros(4))
    batch = replace(batch, episode_starts=torch.zeros_like(batch.episode_starts))
    h = torch.linspace(-1, 1, 4 * 256).reshape(1, 4, 256)
    with torch.no_grad():
        want = ordinary.actions(batch, h, masks)
        got = altered.actions(batch, h, masks)
    assert want.proposals == got.proposals
    torch.testing.assert_close(want.hidden_out, got.hidden_out, atol=5e-7, rtol=2e-6)
    for key in ("route", "tx_atom_scores", "cpu_atom_scores"):
        torch.testing.assert_close(want.credit_values[key], got.credit_values[key], atol=5e-7, rtol=2e-6)
    route_only = h.clone()
    route_only[..., 128:] += 0.25
    with torch.no_grad():
        altered.route_margin_weight.fill_(0.25)
        other = altered.actions(batch, route_only, masks)
    assert not torch.equal(other.credit_values["route"], got.credit_values["route"])
    assert torch.equal(other.credit_values["tx_atom_scores"], got.credit_values["tx_atom_scores"])
    assert torch.equal(other.credit_values["cpu_atom_scores"], got.credit_values["cpu_atom_scores"])


def test_validity_and_time_risk_ignore_invalid_and_control_candidates(config):
    _, batch, _ = reference_sample.__wrapped__(config)
    legal_mask = torch.zeros_like(batch.action_masks["route"])
    legal_mask[..., 0] = True
    legal_mask[..., 2] = True
    legal_mask[0, 0, 0, (1, 3, 4)] = True
    legal_mask[0, 0, 1, (1, 3)] = True
    legal_mask[0, 0, 2, 1] = True
    batch = replace(batch, action_masks={**batch.action_masks, "route": legal_mask})
    margin = torch.tensor([[-2., 4., 0., 999.], [-7., -2., 0., 0.], [0., 0., 0., 0.], [5., 5., 5., 5.]]).reshape(1, 1, 4, 4)
    valid = torch.tensor([[1, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool).reshape_as(margin)
    values = torch.zeros((*margin.shape, len(FEATURE_FIELDS)))
    values[..., MARGIN_INDEX] = margin.sign() * margin.abs().log1p()
    relation = SimpleNamespace(features=values, raw={"service_valid": valid, "slack_margin_s": margin}, node_ids=None)
    result = route_margin_inputs(batch, SimpleNamespace(extract=lambda *args: relation))
    got = result.features[0, 0]
    expected = torch.tensor([[-1.0986123, 1.609438, 0.5, 2/3], [-2.0794415, -1.0986123, 0., 1.], [0., 0., 0., 0.], [0., 0., 0., 0.]])
    torch.testing.assert_close(got, expected)
    assert not result.valid[0, 0, 0, 3] and not result.valid[0, 0, 3].any()


def test_sequence_matches_slot_execution_and_gate_gradients(config):
    _, first, _ = reference_sample.__wrapped__(config)
    net = build_qmix_agent(gated_config(config))
    second = replace(first, episode_starts=torch.zeros_like(first.episode_starts))
    whole = stack_actor_time((first, second))
    with torch.no_grad():
        _, initial = net.encode(first, net.initial_hidden())
        _, one_at_a_time = net.encode(second, initial)
        _, together = net.encode(whole, net.initial_hidden())
    torch.testing.assert_close(together, one_at_a_time)
    visible = SimpleNamespace(features=torch.ones(1, 2, 4, 4))
    with patch("src.models.c_feature_qmix_service_margin.route_margin_inputs", return_value=visible):
        main, route, _ = net._features(whole, net.initial_hidden())
        route[0].square().sum().backward()
    grad = net.route_margin_weight.grad
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) == 4
    assert main[0].shape == route[0].shape == (1, 2, 4, 128)
    assert all(p.grad is None for p in net.backbone.gru.parameters())


def test_gate_service_inputs_keep_the_existing_age_fields_out_of_the_gate(config):
    _, batch, _ = reference_sample.__wrapped__(config)
    net = build_qmix_agent(gated_config(config))
    extractor = net.backbone.route_decoder.physical_extractor
    public = batch.neighbor_public_features.clone()
    edge = batch.edge_features.clone()
    public[..., 15] += 0.1
    edge[..., 3 + 2 * net.spec.ru_count] += 0.1
    proposed = replace(batch, neighbor_public_features=public, edge_features=edge)
    before = route_margin_inputs(batch, extractor)
    after = route_margin_inputs(proposed, extractor)
    assert torch.equal(after.valid, before.valid)
    assert torch.equal(after.features, before.features)


def test_full_state_cpu_smoke_preserves_losses_target_and_resume(config):
    base = gated_config(config)
    env = replace(base.environment, arrival_probabilities=(0.07005, 0.165, 0.03, 0.09495), shadowing_correlation_distance_m=10.)
    q = replace(base.training.qmix, max_training_episodes=2, max_training_environment_steps=64,
                checkpoint_interval_steps=32, target_update_interval_updates=3)
    cfg = replace(base, environment=env, training=replace(base.training, qmix=q))
    first = QMIXTrainer(cfg, device="cpu")
    groups = optimizer_parameter_groups(first.learner)
    assert "agent.route_margin_weight" in groups[1]["parameter_names"]
    assert state_digest(first.learner.online.state_dict()) == state_digest(first.learner.target.state_dict())
    first.train(write_checkpoints=True, stop_after_episodes=1)
    resumed = QMIXContinuationTrainer.from_checkpoint(cfg, qmix_checkpoint_path(cfg, 32), device="cpu")
    assert resumed.restore_verification["source_steps"] == 32
    assert resumed.restore_verification["replayed_environment_steps"] == 0
    first.train()
    resumed.train(write_checkpoints=True)
    expected = first.payload("final")
    actual = resumed.payload("final")
    assert all(state_digest(expected[k]) == state_digest(actual[k]) for k in CONTINUITY_KEYS)
    assert actual["steps"] == 64 and actual["update_count"] == 15
    assert state_digest(actual["online"]) == state_digest(actual["target"])
    for key in ("team_td_loss", "responsibility_loss", "route_event_loss", "task_value_loss", "tx_pair_loss"):
        assert key in resumed.updates[-1] and torch.isfinite(torch.tensor(resumed.updates[-1][key]))
    assert qmix_checkpoint_path(cfg, 64).is_file()
