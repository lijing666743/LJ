"""Shared D encoder ablation invariants; engineering evidence, never results."""
import copy
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.config import canonical_config_identity_hash, load_run_config
from src.models.c_feature_qmix_agent import CFeatureQNetwork
from src.models.c_feature_qmix_shared import SharedCFeatureQNetwork
from src.models.factorized_gat_qmix import build_qmix_agent
from src.models.qmix_replay import QMIXLearner
from tests.test_c_feature_qmix import sample as matched_sample


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json"
ENCODERS = ("self_encoder", "public_encoder", "graph_encoder", "gru")
PRIVATE_PREFIXES = tuple("backbone.route_" + name + "." for name in ENCODERS)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def config(tmp_path):
    return load_run_config(PROFILE, cli_overrides={
        "training.mappo.training_device": "cpu",
        "output.logs_dir": str(tmp_path / "logs"),
        "output.plots_dir": str(tmp_path / "plots"),
        "output.dashboard_logs_dir": str(tmp_path / "dashboard"),
    })


def shared_config(config):
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode="shared_single_v1")))


@pytest.fixture
def sample(config):
    reference, batch, contracts = matched_sample.__wrapped__(config)
    shared = build_qmix_agent(shared_config(config))
    return reference, shared, batch, contracts


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_common_initial_weights_and_only_private_encoder_capacity_removed(config, seed):
    reference_config = replace(config, seed=seed)
    before = torch.random.get_rng_state().clone()
    reference = build_qmix_agent(reference_config)
    shared = build_qmix_agent(shared_config(reference_config))
    assert torch.equal(before, torch.random.get_rng_state())
    assert type(reference) is CFeatureQNetwork
    assert type(shared) is SharedCFeatureQNetwork
    original = reference.state_dict()
    remaining = shared.state_dict()
    removed = {key for key in original if key.startswith(PRIVATE_PREFIXES)}
    assert set(original) - set(remaining) == removed
    assert len(removed) == 45
    assert all(torch.equal(original[key], value) for key, value in remaining.items())
    removed_count = sum(value.numel() for key, value in reference.named_parameters()
                        if key.startswith(PRIVATE_PREFIXES))
    assert removed_count == 211456
    assert sum(p.numel() for p in reference.parameters()) - sum(
        p.numel() for p in shared.parameters()) == removed_count
    assert shared.spec.recurrent_state_dimension == 128
    assert reference.spec.recurrent_state_dimension == 256
    assert shared.initial_hidden().shape == (1, 4, 128)
    assert not shared.backbone.route_private_backbone
    assert not shared.backbone.spec.route_private_backbone
    assert all(not hasattr(shared.backbone, "route_" + name) for name in ENCODERS)


def test_shared_feature_tuple_and_route_candidate_context_are_reused_once(sample):
    _, shared, batch, contracts = sample
    original = shared.backbone._backbone_features
    with patch.object(shared.backbone, "_backbone_features", wraps=original) as encode:
        main, route, hidden = shared._features(batch, shared.initial_hidden())
    assert encode.call_count == 1
    assert main is route
    assert hidden is main[1]
    assert len(main) == 6 and all(value is not None for value in main)
    captured = []

    def record(*args, **kwargs):
        features = original(*args, **kwargs)
        captured.append(features)
        return features

    with patch.object(shared.backbone, "_backbone_features", side_effect=record), \
         patch.object(shared.backbone, "route_logits", wraps=shared.backbone.route_logits) as route_head:
        shared.actions(batch, shared.initial_hidden(), contracts)
    assert len(captured) == 1
    features = captured[0]
    assert route_head.call_args.args[0] is features[0]
    assert route_head.call_args.args[1] is features[5]
    for key, index in (("cooperative_features", 2), ("local_endpoint_features", 3),
                       ("candidate_endpoint_features", 4)):
        assert route_head.call_args.kwargs[key] is features[index]


@pytest.mark.parametrize("component", ["route", "tx", "cpu"])
def test_each_Q_component_reaches_same_shared_graph_and_memory(sample, component):
    _, shared, batch, contracts = sample
    output = shared.actions(batch, shared.initial_hidden(), contracts)
    if component == "route":
        loss = output.branch_values["route"].sum()
    elif component == "tx":
        loss = output.credit_values["tx_atom_scores"][output.credit_values["tx_support"]].sum()
    else:
        loss = output.credit_values["cpu_atom_scores"][output.credit_values["cpu_support"]].sum()
    loss.backward()
    for name in ENCODERS:
        gradients = [p.grad for p in getattr(shared.backbone, name).parameters()]
        assert any(value is not None and value.abs().sum() > 0 for value in gradients), name
        assert all(value is None or torch.isfinite(value).all() for value in gradients), name
    if component == "route":
        projection = shared.backbone.route_decoder.physical_projection
        assert projection[0].in_features == 35
        assert sum(float(p.grad.abs().sum()) for p in projection.parameters() if p.grad is not None) > 0


@pytest.mark.parametrize("epsilon", [0., 1.])
def test_initial_Q_actions_masks_and_controller_support_exactly_equal_D(sample, epsilon):
    reference, shared, batch, contracts = sample
    first_rng = np.random.default_rng(1042)
    second_rng = np.random.default_rng(1042)
    with torch.no_grad():
        full = reference.actions(batch, reference.initial_hidden(), contracts, epsilon=epsilon, rng=first_rng)
        reduced = shared.actions(batch, shared.initial_hidden(), contracts, epsilon=epsilon, rng=second_rng)
    assert full.proposals == reduced.proposals
    assert torch.equal(full.utilities, reduced.utilities)
    assert torch.equal(full.hidden_out[..., :128], reduced.hidden_out)
    assert torch.equal(full.hidden_out[..., 128:], reduced.hidden_out)
    for field in ("branch_values", "credit_values", "masks", "indices"):
        original = getattr(full, field)
        actual = getattr(reduced, field)
        assert set(original) == set(actual)
        assert all(torch.equal(original[key], actual[key]) for key in original), field
    assert first_rng.bit_generator.state == second_rng.bit_generator.state
    for mask, proposal in zip(contracts[0][0], reduced.proposals[0][0]):
        assert mask.is_legal(proposal)
        assert proposal.cpu_queue == "idle" or proposal.cpu_frequency > 0


def test_shared_learning_rate_groups_have_no_alias_or_duplicate_parameters(config):
    cfg = shared_config(config)
    learner = QMIXLearner(cfg)
    assigned = {id(parameter): group["lr"] for group in learner.optimizer.param_groups
                for parameter in group["params"]}
    registered = [parameter for group in learner.optimizer.param_groups for parameter in group["params"]]
    trainable = [parameter for parameter in learner.online.parameters() if parameter.requires_grad]
    assert len(assigned) == len(registered) == len(trainable)
    assert set(assigned) == {id(parameter) for parameter in trainable}
    base = cfg.training.qmix.learning_rate
    assert cfg.training.mappo.route_head_lr_scale == .1
    for name, parameter in learner.online.named_parameters():
        if not parameter.requires_grad:
            continue
        expected = base * .1 if name.startswith("agent.backbone.action_heads.route.") else base
        assert assigned[id(parameter)] == pytest.approx(expected), name
    assert learner.online.agent.backbone.route_parameter_prefixes == ("action_heads.route.",)


def test_shared_hidden_rejects_legacy_two_lane_inputs(sample):
    _, shared, batch, _ = sample
    with pytest.raises(ValueError, match="one shared hidden lane"):
        shared.encode(batch, torch.zeros(1, 4, 256))


def test_unknown_mode_and_non_D_learning_methods_are_rejected(config):
    unknown = replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode="unregistered_mode")))
    with pytest.raises(ValueError, match="c_feature_backbone_mode"):
        unknown.validate()
    with pytest.raises(ValueError, match="c_feature_backbone_mode"):
        QMIXLearner(unknown)
    for method in ("factorized_action_gat_qmix", "ca_gat_mappo"):
        with pytest.raises(ValueError, match="shared_single_v1 requires C-feature QMIX"):
            QMIXLearner(replace(shared_config(config), method_id=method))


def test_default_dual_mode_preserves_legacy_canonical_identity(config):
    assert "c_feature_backbone_mode" not in json.loads(PROFILE.read_text(encoding="utf-8"))["training"]["qmix"]
    assert config.training.qmix.c_feature_backbone_mode == "dual_private_v1"
    canonical = config.resolved_dict()
    legacy = copy.deepcopy(canonical)
    legacy["training"]["qmix"].pop("c_feature_backbone_mode", None)
    explicit = copy.deepcopy(legacy)
    explicit["training"]["qmix"]["c_feature_backbone_mode"] = "dual_private_v1"
    assert config.config_hash == canonical_config_identity_hash(legacy)
    assert config.config_hash == canonical_config_identity_hash(explicit)
    assert shared_config(config).config_hash != config.config_hash
