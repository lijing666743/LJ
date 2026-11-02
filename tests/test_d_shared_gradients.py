"""Analytic gradient and provenance checks; no training or simulated scores."""
from types import SimpleNamespace
import json

import pytest
import torch

from src.diagnostics import d_shared_gradients as diagnostic


@pytest.mark.parametrize("a,b,cosine", [([1., 0.], [0., 2.], 0.), ([1., 2.], [2., 4.], 1.),
                                        ([1., 0.], [-2., 0.], -1.), ([0., 0.], [1., 2.], None)])
def test_gradient_geometry_has_analytic_cosines_and_undefined_zero(a, b, cosine):
    result = diagnostic.vector_geometry(torch.tensor(a), torch.tensor(b))
    assert result["cosine"] == pytest.approx(cosine) if cosine is not None else result["cosine"] is None


def test_gradient_geometry_rejects_nonfinite_or_mismatched_vectors():
    for a, b in ((torch.tensor([float("nan")]), torch.ones(1)), (torch.ones(1), torch.ones(2))):
        with pytest.raises(ValueError):
            diagnostic.vector_geometry(a, b)


def test_component_gradients_match_independent_total_without_updating_parameters():
    x = torch.nn.Parameter(torch.tensor([1., 2.]))
    unused = torch.nn.Parameter(torch.tensor([7.]))
    before = x.detach().clone()
    losses = {"team": (x.square()).sum(), "event": -x[0] + x[1]}
    vectors, total = diagnostic.component_gradient_vectors(losses, [("x", x), ("unused", unused)],
                                                           x.square().sum() - x[0] + x[1])
    assert torch.equal(vectors["team"], torch.tensor([2., 4., 0.]))
    assert torch.equal(vectors["event"], torch.tensor([-1., 1., 0.]))
    assert torch.equal(total, torch.tensor([1., 5., 0.]))
    assert torch.equal(x, before) and x.grad is None and unused.grad is None


def test_component_gradients_detect_equal_value_but_wrong_detach():
    x = torch.nn.Parameter(torch.tensor([2.]))
    with pytest.raises(ValueError, match="full-loss"):
        diagnostic.component_gradient_vectors({"bad": x * 0 + x.detach().square()}, [("x", x)], x.square())


def replay_fixture():
    return {"sequences": [{"episode": e, "first_slot": t} for e in range(80) for t in range(0, 500, 32)],
        "credit_records": {e: [{"slot": t} for t in range(500)] for e in range(80)},
        "prefix_cache": [], "capacity": 10000, "cursor": 1280, "rng": {"fake": "retained"}}


def test_fixed_selection_preserves_full_episode_context_and_does_not_filter_by_outcome():
    replay = replay_fixture()
    selected = diagnostic.select_replay_state(replay)
    assert len(selected["sequences"]) == 64
    assert set(selected["credit_records"]) == set(diagnostic.EPISODES)
    assert all(len(rows) == 500 for rows in selected["credit_records"].values())
    assert len(replay["sequences"]) == 1280 and len(replay["credit_records"]) == 80


@pytest.mark.parametrize("failure", ["missing_chunk", "duplicate", "missing_credit_slot"])
def test_fixed_selection_rejects_incomplete_or_duplicate_context(failure):
    replay = replay_fixture()
    if failure == "missing_chunk":
        replay["sequences"] = replay["sequences"][1:]
    elif failure == "duplicate":
        replay["sequences"].append(replay["sequences"][0])
    else:
        replay["credit_records"][0].pop()
    with pytest.raises(ValueError):
        diagnostic.select_replay_state(replay)


def test_parameter_groups_separate_actual_encoder_head_and_task_value():
    expected = {"agent.backbone.self_encoder.0.weight": "main_encoder",
        "agent.backbone.route_gru.weight_ih_l0": "route_encoder",
        "agent.backbone.action_heads.route.scorer.weight": "route_head",
        "agent.backbone.tx_upper_private.scorer.weight": "other_agent",
        "mixer.w1.weight": "mixer", "route_task_value.network.0.weight": "task_value"}
    assert {name: diagnostic.parameter_group(name) for name in expected} == expected


def test_frozen_snapshot_detects_source_and_manifest_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path)
    frozen = tmp_path / "metadata/reference/frozen_runtime/fake"
    frozen.mkdir(parents=True)
    source = frozen / "source.py"; source.write_text("original", encoding="utf-8")
    data = {"schema": "test", "files": {"source.py": diagnostic.sha256(source)},
            "qmix_fingerprints": {"source.py": diagnostic.sha256(source)}}
    manifest = frozen / "manifest.json"; manifest.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(diagnostic, "RUNS", {"D": {"snapshot": "fake", "manifest": diagnostic.sha256(manifest), "schema": "test"}})
    assert diagnostic.verify_snapshot("D") == frozen
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="file identity"):
        diagnostic.verify_snapshot("D")
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest identity"):
        diagnostic.verify_snapshot("D")


def test_output_refuses_overwrite_and_protected_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path)
    path = tmp_path / "evidence.json"
    diagnostic.write_new(path, {"real": 1})
    with pytest.raises(FileExistsError):
        diagnostic.write_new(path, {"real": 2})
    with pytest.raises(ValueError):
        diagnostic.write_new(tmp_path / ".agents/no.json", {})


def test_exact_loss_decomposition_and_gradient_routing(monkeypatch):
    from src.models import c_feature_qmix_credit as credit
    monkeypatch.setattr(credit, "task_credit_labels", lambda *args: ([(0, 0, 1., "event")], [(0, [1., 2.], .3)]))
    value = torch.nn.Linear(5, 1)
    online = SimpleNamespace(route_task_value=lambda s, f: value(torch.cat((s, f), -1)).squeeze(-1),
                             mixer=lambda u, s: u[..., 0] * 2 + s[..., 0])
    utilities = torch.nn.Parameter(torch.tensor([[[.4], [.2]]]))
    route = torch.nn.Parameter(torch.tensor([[[[.1, .6]], [[.2, .7]]]]))
    binary = torch.nn.Parameter(torch.tensor([[[[.1, .8]], [[.2, .3]]]]))
    output = SimpleNamespace(utilities=utilities, indices={"route": torch.ones(1, 2, 1, dtype=torch.long)},
                             credit_values={"route": route, "tx_upper": binary})
    seq = SimpleNamespace(state=torch.zeros(1, 2, 3), episode=0, first_slot=0, length=2)
    replay = SimpleNamespace(credit_records={0: [{"tx_pairs": [{"source": 0, "G_T": 1., "G_I": .5}]}, {"tx_pairs": []}]})
    components, stats, labels, official = diagnostic.loss_components(online, None, seq, output, replay, .99,
        torch.zeros(1, 2), torch.zeros_like(utilities))
    assert float(components["route_event"].detach()) == pytest.approx(.5 * (.6 - 1.) ** 2)
    assert float(components["tx_pair"].detach()) == pytest.approx(.25 * ((.8 - .1) - .5) ** 2)
    assert labels == [1.] and stats["route_credit_samples"] == 1
    named = [("utility", utilities), ("route", route), ("binary", binary), *value.named_parameters()]
    vectors, _ = diagnostic.component_gradient_vectors(components, named, official)
    assert vectors["route_event"][utilities.numel():utilities.numel()+route.numel()].abs().sum() > 0
    assert vectors["route_event"][:utilities.numel()].abs().sum() == 0


def test_signature_ignores_only_backbone_and_preserves_config():
    import copy
    data = {"environment": {"horizon": 500}, "action": {}, "reward": {}, "reproducibility": {},
            "training": {"qmix": {"c_feature_backbone_mode": "dual_private_v1", "lr": .0003}}}
    config = SimpleNamespace(resolved_dict=lambda: copy.deepcopy(data))
    first = diagnostic.scientific_signature(config)
    data["training"]["qmix"]["c_feature_backbone_mode"] = "shared_single_v1"
    assert diagnostic.scientific_signature(config) == first
    data["training"]["qmix"]["lr"] = .00003
    assert diagnostic.scientific_signature(config) != first


@pytest.mark.parametrize("mismatch", [None, "source_config_hash", "selected_replay_sha256", "source_variant", "science"])
def test_cross_replay_identity_rejects_mismatched_receipts(mismatch):
    saved = {"not_a_model_checkpoint": True, "source_variant": "D", "source_checkpoint_sha256": "source",
             "source_config_hash": "config", "selected_replay_sha256": "data", "episodes": diagnostic.EPISODES,
             "offsets": diagnostic.OFFSETS, "scientific_signature_except_backbone_mode": "science"}
    receipt = saved.copy()
    if mismatch is None:
        diagnostic.validate_replay_receipt(saved, receipt, "D", "science")
    else:
        if mismatch == "science":
            saved["scientific_signature_except_backbone_mode"] = "other"
        else:
            receipt[mismatch] = "other"
        with pytest.raises(ValueError, match="contract"):
            diagnostic.validate_replay_receipt(saved, receipt, "D", "science")

