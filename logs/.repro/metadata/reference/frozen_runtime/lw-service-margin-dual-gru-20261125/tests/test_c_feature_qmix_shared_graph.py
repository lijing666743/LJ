"""Engineering checks for the shared graph and separate recurrent states."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.artifacts import ArtifactConflictError, preflight_formal_training_artifacts
from src.config import QMIX_SHARED_GRAPH_DUAL_GRU
from src.models.factorized_gat_qmix import build_qmix_agent
from src.models.qmix_recurrent import reconstruct_replay_sequences
from src.models.qmix_replay import QMIXLearner
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, load_checkpoint, qmix_checkpoint_path
from tests.test_c_feature_shared_backbone import config, shared_config, single_thread
from tests.test_c_feature_qmix import sample as reference_sample


def candidate_config(config):
    return replace(config, training=replace(config.training, qmix=replace(
        config.training.qmix, c_feature_backbone_mode=QMIX_SHARED_GRAPH_DUAL_GRU,
    )))


@pytest.fixture
def candidate_sample(config):
    original, batch, contracts = reference_sample.__wrapped__(config)
    candidate = build_qmix_agent(candidate_config(config))
    return original, candidate, batch, contracts


def test_initial_parameters_and_scoring_match_original_D(config, candidate_sample):
    original, candidate, batch, contracts = candidate_sample
    shared = build_qmix_agent(shared_config(config))
    candidate_state, original_state = candidate.state_dict(), original.state_dict()
    removed = ("backbone.route_self_encoder.", "backbone.route_public_encoder.", "backbone.route_graph_encoder.")
    assert set(original_state) - set(candidate_state) == {
        name for name in original_state if name.startswith(removed)
    }
    assert all(torch.equal(value, original_state[name]) for name, value in candidate_state.items())
    assert sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in shared.parameters()) == 99072
    assert candidate.initial_hidden().shape == (1, 4, 256)
    with torch.no_grad(), patch.object(
        candidate.backbone, "_spatial_features", wraps=candidate.backbone._spatial_features,
    ) as spatial:
        got = candidate.actions(batch, candidate.initial_hidden(), contracts)
        want = original.actions(batch, original.initial_hidden(), contracts)
    assert spatial.call_count == 1 and not spatial.call_args.kwargs.get("private", False)
    assert got.proposals == want.proposals
    assert torch.equal(got.utilities, want.utilities)
    assert torch.equal(got.hidden_out, want.hidden_out)
    assert all(mask.is_legal(proposal) for mask, proposal in zip(contracts[0][0], got.proposals[0][0]))


def test_history_affects_only_its_own_scores_and_resets(candidate_sample):
    _, candidate, first, contracts = candidate_sample
    batch = replace(first, episode_starts=torch.zeros_like(first.episode_starts))
    empty = candidate.initial_hidden()
    route_history, main_history = empty.clone(), empty.clone()
    route_history[..., 128:] = 0.2
    main_history[..., :128] = 0.2
    with torch.no_grad():
        base = candidate.actions(batch, empty, contracts)
        route = candidate.actions(batch, route_history, contracts)
        main = candidate.actions(batch, main_history, contracts)
        reset = candidate.actions(first, route_history + main_history, contracts)
        first_base = candidate.actions(first, empty, contracts)
    assert not torch.equal(route.credit_values["route"], base.credit_values["route"])
    assert torch.equal(main.credit_values["route"], base.credit_values["route"])
    for head in ("tx_atom_scores", "cpu_atom_scores"):
        assert torch.equal(route.credit_values[head], base.credit_values[head])
        assert not torch.equal(main.credit_values[head], base.credit_values[head])
    assert torch.equal(reset.hidden_out, first_base.hidden_out)


@pytest.mark.parametrize(("score", "branch"), [("route", "route"), ("tx_atom_scores", "main"), ("cpu_atom_scores", "main")])
def test_both_grus_learn_through_shared_graph(candidate_sample, score, branch):
    _, candidate, batch, contracts = candidate_sample
    output = candidate.actions(batch, candidate.initial_hidden(), contracts)
    values = output.credit_values[score]
    values[torch.isfinite(values)].square().sum().backward()
    modules = {
        "graph": candidate.backbone.graph_encoder,
        "main": candidate.backbone.gru,
        "route": candidate.backbone.route_gru,
    }
    for name, module in modules.items():
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) > 0 for g in gradients) == (name in {"graph", branch})


@dataclass
class ReplayProbe:
    episode: int
    first_slot: int
    actor: object
    hidden: torch.Tensor
    target_hidden: torch.Tensor


def test_replay_reconstructs_both_lanes_at_noninitial_slot(config, candidate_sample):
    _, _, first, _ = candidate_sample
    learner = QMIXLearner(candidate_config(config))
    zeros = learner.online.agent.initial_hidden()
    later = replace(first, episode_starts=torch.zeros_like(first.episode_starts))
    obsolete = torch.full_like(zeros, 7)
    chunks = (ReplayProbe(0, 0, first, obsolete, obsolete), ReplayProbe(0, 1, later, obsolete, obsolete))
    with torch.no_grad():
        _, real_hidden = learner.online.agent.encode(first, zeros)
    restored, count = reconstruct_replay_sequences(
        learner.online, learner.target, chunks, SimpleNamespace(prefix_actors=lambda sequence: (first,)),
    )
    assert count == 1 and torch.equal(restored[0].hidden, zeros)
    assert torch.equal(restored[1].hidden, real_hidden)
    assert torch.equal(restored[1].target_hidden, real_hidden)
    assert not restored[1].hidden.requires_grad


def test_checkpoint_contract_flat_paths_and_optimizer_groups(config, tmp_path):
    cfg = candidate_config(config)
    cfg = replace(cfg, output=replace(cfg.output, dashboard_logs_dir=cfg.output.logs_dir))
    trainer = QMIXTrainer(cfg, device="cpu")
    assigned = {id(p): group["lr"] for group in trainer.learner.optimizer.param_groups for p in group["params"]}
    trainable = {name: p for name, p in trainer.learner.online.named_parameters() if p.requires_grad}
    assert len(assigned) == len(trainable)
    for name, parameter in trainable.items():
        is_route = name.startswith(("agent.backbone.action_heads.route.", "agent.backbone.route_gru."))
        assert assigned[id(parameter)] == pytest.approx(3e-5 if is_route else 3e-4), name
    paths = cfg.artifact_paths()
    Path(cfg.output.logs_dir).mkdir()
    preflight_formal_training_artifacts(paths, resume=False, flat_output=True)
    assert Path(paths["raw_metrics"]).parent == Path(cfg.output.logs_dir)
    assert Path(paths["dashboard_csv"]).parent == Path(cfg.output.logs_dir)
    final = qmix_checkpoint_path(cfg, cfg.training.qmix.max_training_environment_steps)
    assert final == Path(paths["final_checkpoint"]) and final.parent == Path(cfg.output.logs_dir)
    assert qmix_checkpoint_path(cfg, 1).name == paths["periodic_checkpoint_prefix"] + "step_000001.pt"
    temporary = tmp_path / "checkpoint_contract_only.pt"
    temporary.write_bytes(checkpoint_bytes(trainer.payload("periodic")))
    data = load_checkpoint(temporary)
    assert data["config_hash"] == cfg.config_hash and data["steps"] == data["update_count"] == 0
    assert data["implementation_contract"]["architecture"]["backbone_mode"] == QMIX_SHARED_GRAPH_DUAL_GRU
    assert len(data["implementation_source_sha256"]) > 0
    raw = Path(paths["raw_metrics"])
    raw.touch(exist_ok=False)
    with pytest.raises(ArtifactConflictError):
        preflight_formal_training_artifacts(paths, resume=False, flat_output=True)
