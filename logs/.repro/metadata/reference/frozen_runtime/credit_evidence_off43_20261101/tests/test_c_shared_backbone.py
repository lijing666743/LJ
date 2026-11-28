"""C/MAPPO single-path engineering contracts; no experiment results here."""
import copy
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import ConfigError, load_run_config
from src.evaluation.actor_loader import (
    EvaluationCheckpointError, _validate_source_compatibility,
    load_final_actor_for_evaluation,
)
from src.models.ca_gat_mappo import (
    CAGATMAPPOActor, MAPPOCentralizedCritic, MAPPONetworkError, MAPPOTensorSpec,
)
from src.models.ca_gat_mappo_actions import CAGATMAPPOActionDistribution
from src.models.ca_gat_mappo_checkpoint import (
    atomic_save_checkpoint, restore_model_optimizer_and_rng,
)
from src.models.ca_gat_mappo_update import build_ca_gat_mappo_optimizers
from tests.test_ca_gat_mappo_checkpoint import make_payload
from tests.test_route_head_lr_isolation import persisted_batch
from tests.test_route_physical_relations import physical_config
from tests.test_route_private_backbone import extend_batch, one_slot
from tests.test_unified_route_learning import actual_fixture, ppo_loss


ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ("self_encoder", "public_encoder", "graph_encoder", "gru")


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def shared_config(cfg=None, **changes):
    cfg = physical_config() if cfg is None else cfg
    result = replace(cfg, training=replace(cfg.training, mappo=replace(
        cfg.training.mappo, c_feature_backbone_mode="shared_single_v1", **changes)))
    result.validate()
    return result


def grad_sum(module):
    return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert tuple(left) == tuple(right)
        for name in left:
            assert_nested_equal(left[name], right[name])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for first, second in zip(left, right):
            assert_nested_equal(first, second)
    else:
        assert left == right


@pytest.mark.parametrize("mode", [None, True, 0, "shared", "off"])
def test_invalid_mode_rejected(mode):
    cfg = physical_config()
    with pytest.raises(ConfigError, match="c_feature_backbone_mode"):
        replace(cfg, training=replace(cfg.training, mappo=replace(
            cfg.training.mappo, c_feature_backbone_mode=mode))).validate()


@pytest.mark.parametrize("changes", [
    {"route_private_backbone": False}, {"route_feature_mode": "original_option_features_v1"},
    {"route_credit_mode": "shared_agent_advantage"}, {"route_value_mode": "off"},
    {"route_actor_credit_source": "counterfactual_q"}, {"tx_upper_credit_mode": "shared_agent_advantage"},
    {"route_exploration_mode": "off"}, {"cpu_anti_starvation_mode": "off"},
])
def test_shared_treatment_cannot_disable_other_scientific_mechanisms(changes):
    with pytest.raises(ConfigError, match="C shared_single_v1 retains"):
        shared_config(**changes)


def test_only_c_and_inherited_fixed_evaluation_policies_accept_c_marker():
    cfg = shared_config()
    for method in ("c_feature_credit_qmix", "factorized_action_gat_qmix"):
        with pytest.raises(ConfigError, match="requires C"):
            replace(cfg, method_id=method).validate()
    for method in ("ca_gat_mappo", "local_only", "random", "heuristic"):
        replace(cfg, mode="evaluation", launch_profile=None, method_id=method).validate()
    assert cfg.training.mappo.route_private_backbone is True  # Initialization template only.
    assert MAPPOTensorSpec.from_config(cfg).route_private_backbone is False


def test_original_c_hashes_unchanged_and_default_marker_absent():
    manifest = json.loads((ROOT / "experiments/task-allocation/configuration_manifest.json").read_text())
    for entry in manifest["configs"]:
        cfg = load_run_config(ROOT / entry["path"])
        assert cfg.config_hash == entry["config_hash"]
        assert "c_feature_backbone_mode" not in cfg.resolved_dict()["training"]["mappo"]
    full = physical_config()
    shared = shared_config(full)
    assert shared.config_hash != full.config_hash
    assert shared.resolved_dict()["training"]["mappo"]["c_feature_backbone_mode"] == "shared_single_v1"


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_exact_surviving_initialization_no_alias_or_global_rng_consumption(seed):
    full_cfg = replace(physical_config(), seed=seed)
    shared_cfg = shared_config(full_cfg)
    before = torch.random.get_rng_state().clone()
    full, shared = CAGATMAPPOActor(full_cfg), CAGATMAPPOActor(shared_cfg)
    assert torch.equal(before, torch.random.get_rng_state())
    full_state, shared_state = full.state_dict(), shared.state_dict()
    removed = {name for name in full_state if name.startswith(tuple("route_" + n + "." for n in BACKBONES))}
    assert removed and set(full_state) - set(shared_state) == removed
    assert not any(hasattr(shared, "route_" + name) for name in BACKBONES)
    for name, value in shared_state.items():
        torch.testing.assert_close(value, full_state[name], rtol=0, atol=0)
    assert len(tuple(shared.parameters())) == len({p.data_ptr() for p in shared.parameters()})
    assert_nested_equal(MAPPOCentralizedCritic(full_cfg).state_dict(),
                        MAPPOCentralizedCritic(shared_cfg).state_dict())
    batch = persisted_batch(shared_cfg)
    with torch.no_grad():
        first, second = full(batch), shared(batch)
    assert_nested_equal(first.raw_logits, second.raw_logits)
    torch.testing.assert_close(first.hidden_out[..., :128], second.hidden_out, rtol=0, atol=0)


def test_single_backbone_call_and_actual_route_candidate_context_is_main():
    cfg = shared_config()
    actor = CAGATMAPPOActor(cfg)
    batch = persisted_batch(cfg)
    with patch.object(actor, "_backbone_features", wraps=actor._backbone_features) as features, \
            patch.object(actor, "route_logits", wraps=actor.route_logits) as route, \
            patch.object(actor.graph_encoder, "forward", wraps=actor.graph_encoder.forward) as graph, \
            patch.object(actor.gru, "forward", wraps=actor.gru.forward) as gru:
        out = actor.forward_with_route_interface(batch)
    assert features.call_count == graph.call_count == gru.call_count == 1
    assert features.call_args.kwargs.get("private", False) is False
    assert route.call_args.args[0] is out.recurrent_features
    assert out.route_candidates.route_recurrent_features is out.recurrent_features
    assert out.route_candidates.route_hidden_out is out.hidden_out
    assert out.route_candidates.uses_private_backbone is False
    assert out.route_candidates.endpoint_features.shape == (1, 1, 4, 4, 128)
    assert actor.initial_hidden(1).shape == out.hidden_out.shape == (1, 4, 128)
    assert out.route_recurrent_features is None  # Optional field means a private lane only.


def test_shared_encoder_base_lr_and_head_only_slow_group_unique_parameters():
    cfg = shared_config()
    actor, critic = CAGATMAPPOActor(cfg), MAPPOCentralizedCritic(cfg)
    bundle = build_ca_gat_mappo_optimizers(actor, critic, cfg)
    route, other = bundle.actor_optimizer.param_groups
    assert route["lr"] == pytest.approx(3e-5) and other["lr"] == pytest.approx(3e-4)
    route_ids, other_ids = ({id(p) for p in group["params"]} for group in (route, other))
    assert route_ids == {id(p) for p in actor.route_decoder.parameters() if p.requires_grad}
    assert not route_ids & other_ids
    for name in BACKBONES:
        assert {id(p) for p in getattr(actor, name).parameters()} <= other_ids
    flattened = [id(p) for group in bundle.actor_optimizer.param_groups for p in group["params"]]
    assert len(flattened) == len(set(flattened)) == len(bundle.actor_parameters)
    bundle.validate(actor, critic, cfg)


@pytest.mark.parametrize("branch", ["route", "tx_select", "resource_group", "cpu_joint"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_decision_losses_reach_single_shared_graph_and_gru(branch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = shared_config()
    actor = CAGATMAPPOActor(cfg).to(device)
    batch = persisted_batch(cfg).to(device=device)
    # All-option categorical losses exercise controller score graphs; this is
    # a labelled engineering tensor fixture, not legal rollout training data.
    batch = replace(batch, action_masks={k: torch.ones_like(v) for k, v in batch.action_masks.items()},
        action_indices={k: (torch.ones_like(v) if k == "cpu_queue" else v)
                        for k, v in batch.action_indices.items()})
    out = actor(batch)
    # Integrated CPU sampling uses the joint score table; historical branch
    # placeholders intentionally contain zero and are not optimization inputs.
    scores = (actor.cpu_joint_scheduler(out.recurrent_features, batch)[0]
              if branch == "cpu_joint" else out.raw_logits[branch])
    (-torch.log_softmax(scores, -1)[..., 1].mean()).backward()
    for name in BACKBONES:
        assert grad_sum(getattr(actor, name)) > 0, (branch, name)
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)


def test_actual_route_ppo_gradient_physical_features_and_auxiliary_q_detach():
    old_cfg, _, _, observations, batch, masks = actual_fixture()
    cfg = shared_config(physical_config(old_cfg))
    actor, critic = CAGATMAPPOActor(cfg), MAPPOCentralizedCritic(cfg)
    distribution = CAGATMAPPOActionDistribution(actor, cfg)
    sampled = distribution.deterministic_actions(batch, masks)
    proposals = ((tuple(replace(p, route=observations[u].action_masks.route_domain[1])
                        for u, p in enumerate(sampled.proposals[0][0])),),)
    policy = distribution.evaluate_actions(batch, masks, proposals, return_route_candidates=True)
    assert policy.route_candidate_features.shape == (1, 1, 4, 6, 411)
    assert not policy.route_candidate_features.requires_grad
    ppo_loss(policy, cfg).actor_loss.backward()
    assert grad_sum(actor.gru) > 0 and grad_sum(actor.graph_encoder) > 0
    assert grad_sum(actor.route_decoder.physical_projection) > 0
    assert all(p.grad is None for p in critic.parameters())
    actor.zero_grad(set_to_none=True)
    # Use real candidate features, and deliberately require input gradients to
    # check the auxiliary Q's internal detach, in addition to the actor readout.
    features = policy.route_candidate_features.detach().requires_grad_()
    states = features.new_zeros((1, 1, 4, critic.spec.centralized_state_dim), requires_grad=True)
    with torch.no_grad():
        critic.route_option_q.network[-1].weight.fill_(.01)
    q = critic.route_option_q(states, features, policy.action_masks["route"])
    q.square().mean().backward()
    assert features.grad is None and states.grad is None
    assert all(p.grad is None for p in actor.parameters())
    assert grad_sum(critic.route_option_q) > 0


def test_one_hidden_lane_replay_reset_and_dual_width_rejection():
    cfg = shared_config()
    actor = CAGATMAPPOActor(cfg)
    batch = extend_batch(persisted_batch(cfg))
    hidden = actor.initial_hidden(1) + .3
    with torch.no_grad():
        full = actor(batch, hidden)
        current, parts = hidden.clone(), []
        for slot in range(32):
            part = actor(one_slot(batch, slot), current)
            current = part.hidden_out
            parts.append(part)
        for name in full.raw_logits:
            torch.testing.assert_close(full.raw_logits[name], torch.cat([o.raw_logits[name] for o in parts], 1),
                                       atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(full.hidden_out, current, atol=2e-6, rtol=2e-6)
        reset = replace(one_slot(batch, 0), episode_starts=torch.ones((1, 1, 4), dtype=torch.bool))
        assert_nested_equal(actor(reset, hidden).raw_logits, actor(reset, hidden * 0).raw_logits)
    with pytest.raises(MAPPONetworkError, match="recurrent state width"):
        actor(batch, torch.cat((hidden, hidden), -1))


def test_strict_actor_architecture_marker_mismatch_rejected_both_directions():
    full = physical_config()
    shared = shared_config(full)
    with pytest.raises(EvaluationCheckpointError, match="c_feature_backbone_mode"):
        _validate_source_compatibility(shared, full.resolved_dict())
    with pytest.raises(EvaluationCheckpointError, match="c_feature_backbone_mode"):
        _validate_source_compatibility(full, shared.resolved_dict())
    _validate_source_compatibility(full, full.resolved_dict())
    _validate_source_compatibility(shared, shared.resolved_dict())


def test_nonempty_adam_restore_next_step_exact_and_frozen_loader_geometry(tmp_path):
    cfg = shared_config()
    cfg = replace(cfg, environment=replace(cfg.environment, episode_horizon=4),
        training=replace(cfg.training, mappo=replace(cfg.training.mappo,
            max_training_episodes=4, max_training_environment_steps=16,
            checkpoint_interval_steps=4)))
    # Labelled fixture provenance; not a claim about a repository revision.
    object.__setattr__(cfg, "git_commit", "a" * 40)
    actor, critic = CAGATMAPPOActor(cfg), MAPPOCentralizedCritic(cfg)
    bundle = build_ca_gat_mappo_optimizers(actor, critic, cfg)

    def step(a, c, b):
        b.actor_optimizer.zero_grad(set_to_none=True)
        b.critic_optimizer.zero_grad(set_to_none=True)
        sum(p.square().sum() * 1e-7 for p in a.parameters()).backward()
        sum(p.square().sum() * 1e-7 for p in c.parameters()).backward()
        b.actor_optimizer.step()
        b.critic_optimizer.step()

    step(actor, critic, bundle)
    from src.models.ca_gat_mappo_update import CAGATMAPPORecurrentPPOUpdater
    updater = CAGATMAPPORecurrentPPOUpdater(actor, critic, cfg, optimizers=bundle)
    payload = make_payload(cfg, "PERIODIC_RESUME", actor=actor, critic=critic, updater=updater)[0]
    target, target_critic = CAGATMAPPOActor(cfg), MAPPOCentralizedCritic(cfg)
    target_bundle = build_ca_gat_mappo_optimizers(target, target_critic, cfg)
    restore_model_optimizer_and_rng(config=cfg, payload=copy.deepcopy(payload), actor=target,
        critic=target_critic, optimizers=target_bundle, dtype=torch.float32)
    assert_nested_equal(bundle.actor_optimizer.state_dict(), target_bundle.actor_optimizer.state_dict())
    assert_nested_equal(bundle.critic_optimizer.state_dict(), target_bundle.critic_optimizer.state_dict())
    step(actor, critic, bundle)
    step(target, target_critic, target_bundle)
    assert_nested_equal(actor.state_dict(), target.state_dict())
    assert_nested_equal(critic.state_dict(), target_critic.state_dict())
    # This labelled unit checkpoint is never used by the actual campaign.
    path = tmp_path / "unit_shared_final.pt"
    final = make_payload(cfg, "FINAL_COMPLETED", actor=actor, critic=critic, updater=updater)[0]
    atomic_save_checkpoint(final, path)
    evaluation = replace(cfg, mode="evaluation", launch_profile=None)
    object.__setattr__(evaluation, "git_commit", cfg.git_commit)
    loaded = load_final_actor_for_evaluation(evaluation, path, evaluation_device="cpu")
    assert not loaded.actor.route_private_backbone
    assert loaded.actor.initial_hidden(1).shape == (1, 4, 128)
    identity = loaded.actor_architecture_identity
    assert identity["tensor_spec"]["route_private_backbone"] is False
    assert identity["network_config"]["route_private_backbone"] is False
    assert identity["network_config"]["c_feature_backbone_mode"] == "shared_single_v1"
