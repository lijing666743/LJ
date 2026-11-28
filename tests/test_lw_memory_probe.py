"""Regression checks for interpreting frozen one-slot memory interventions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.config import load_run_config
from src.diagnostics.lw_memory_probe_scoring import _decision_rows
from src.diagnostics.lw_memory_probe_summary import _near_vs_other, _urgency
from src.diagnostics.lw_route_margin_coverage import count_episode
from src.models.ca_gat_mappo import MAPPOTensorSpec, RouteOptionFeatureExtractor


def test_signed_margin_follows_factual_action_and_legal_competitor():
    score = torch.tensor([[[[3., 2., 0., 99.], [0., 1., 2., 3.]]]])
    changed = torch.tensor([[[[1., 4., 5., 99.], [0., 1., 2., 3.]]]])
    legal = torch.tensor([[[[True, True, True, False], [True, False, False, False]]]])
    active = torch.ones(1, 1, 2, dtype=torch.bool)
    rows = _decision_rows("Route", "Route", (score, legal, active),
                          (changed, legal, active), episode=10, first_slot=32)
    assert len(rows) == 1
    row = rows[0]
    assert row["slot"] == 32 and row["agent"] == 0
    assert row["flipped"] and row["baseline_choice"] == 0 and row["ablated_choice"] == 2
    assert row["baseline_margin"] == 1 and row["ablated_margin"] == -4


def test_zero_margin_tie_follows_first_legal_choice():
    score = torch.tensor([[[[0., 3.]]]])
    tied = torch.tensor([[[[3., 3.]]]])
    legal = torch.ones_like(score, dtype=torch.bool)
    active = torch.ones_like(legal[..., 0])
    row, = _decision_rows("CPU", "Main", (score, legal, active),
                          (tied, legal, active), episode=0, first_slot=0)
    assert row["flipped"] and row["ablated_tie"] and row["ablated_choice"] == 0
    assert not row["baseline_tie"] and row["ablated_margin"] == 0


def test_cpu_urgency_only_counts_queues_with_legal_positive_frequency():
    root = Path(__file__).resolve().parents[1]
    config = load_run_config(root / "logs/config_lw_d_seed42_40k_direct_20261123.json")
    spec = MAPPOTensorSpec.from_config(config)
    layout = RouteOptionFeatureExtractor(spec)
    scale = config.environment.maximum_task_slack_slots
    actor = SimpleNamespace(self_features=torch.zeros(1, 1, 1, spec.self_feature_dim))
    queues = layout._indexed_queues(actor.self_features[0, 0, 0], layout.cpu_start)
    queues[:2, layout._QUEUE["head_valid"]] = 1
    queues[0, layout._QUEUE["head_slack"]] = 2 / scale
    queues[1, layout._QUEUE["head_slack"]] = 4 / scale
    mask = SimpleNamespace(cpu_queue_domain=("idle", 0, 1, 2, 3),
                           cpu_queue_mask=[True, True, True, False, False],
                           cpu_frequency_domain=(0., 1.),
                           cpu_frequency_energy_mask=np.array([[True, False], [True, True],
                                                               [True, False], [True, False]]))
    assert _urgency("CPU", actor, 0, 0, mask, layout, scale) == "other"
    mask.cpu_frequency_energy_mask[0, 1] = True
    assert _urgency("CPU", actor, 0, 0, mask, layout, scale) == "near"


def test_interval_uses_only_episodes_with_both_groups():
    groups = {("Main", "TX", "near"): [
        {"flips": 1, "decisions": 2}, {"flips": 0, "decisions": 0}],
        ("Main", "TX", "other"): [
        {"flips": 0, "decisions": 2}, {"flips": 1, "decisions": 1}]}
    result = _near_vs_other(groups, "Main", "TX")
    assert result["paired_episodes"] == 1 and result["ci95_pp"] is None
    assert result["difference_pp"] == pytest.approx(50.)


def test_mixed_service_margins_require_two_valid_legal_destinations():
    # Three active observations and one idle-only observation, with local and
    # one remote endpoint. A missing estimate carries a numeric zero in storage.
    actor = SimpleNamespace(self_features=None, neighbor_public_features=None, edge_features=None,
                            action_masks={"route": torch.tensor([[False, True, True, True],
                                                                 [False, True, True, True],
                                                                 [False, True, True, False],
                                                                 [True, False, False, False]])})
    raw = {"service_valid": torch.tensor([[True, True], [True, False],
                                          [True, True], [False, False]]),
           "slack_margin_s": torch.tensor([[-1., 0.], [-1., 0.], [1., -1.], [0., 0.]]),
           "slack_s": torch.full((4, 2), 4 * .02)}
    extractor = SimpleNamespace(extract=lambda *args: SimpleNamespace(raw=raw), slot_s=.02)
    counts = count_episode([SimpleNamespace(actor=actor)], extractor)
    assert counts["eligible_route_decisions"] == 3
    assert counts["mixed_margin_signs"] == counts["mixed_with_more_than_three_slots"] == 1
    assert counts["only_observed_nonnegative"] == counts["only_observed_negative"] == 1
