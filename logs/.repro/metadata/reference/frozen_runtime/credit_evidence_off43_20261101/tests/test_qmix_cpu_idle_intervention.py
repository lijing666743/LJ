"""Test diagnostic CPU selection independently of a checkpoint or optimizer."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import load_run_config
from src.env.actions import ActionProposal
from src.env.environment import U2UMECEnvironment
from src.evaluation.qmix_cpu_idle_intervention import intervene_cpu_idle


@pytest.fixture
def mask():
    root = Path(__file__).resolve().parents[1]
    config = load_run_config(root / "experiments/strong-baselines/configs/c-feature-credit-qmix-seed44-40k.json")
    original = U2UMECEnvironment(config).reset().observations[0].action_masks
    return replace(original, cpu_queue_branch_active=True,
                   cpu_queue_mask=np.array([True, True, True, False, False]),
                   cpu_frequency_energy_mask=np.ones_like(original.cpu_frequency_energy_mask),
                   cpu_deadline_context=((40.e6, 2, 1.e9), (400.e6, 2, 1.e9),
                                         (0., 0, 1.e9), (0., 0, 1.e9)))


def idle(mask):
    route = next(value for value, legal in zip(mask.route_domain, mask.route_mask) if legal)
    return ActionProposal(uav_id=mask.uav_id, route=route, tx_select="idle",
                          resource_group="idle", resource_width=1, power_level=0.,
                          cpu_queue="idle", cpu_frequency=0.)


def scores(mask):
    return [3., 0., 100., 0., 0.], [[0., 1., 2., 4.], [0., 9., 9., 9.], [0.]*4, [0.]*4]


def test_infeasible_high_q_is_excluded_and_only_cpu_changes(mask):
    proposal = idle(mask)
    before = mask.cpu_frequency_energy_mask.tobytes(), mask.cpu_queue_mask.tobytes(), mask.cpu_deadline_context
    actual, event = intervene_cpu_idle(proposal, mask, *scores(mask), .02)
    assert actual.cpu_queue == 0 and actual.cpu_frequency == 1.
    assert event["selected_cpu_q"] == 4. and event["idle_q"] == 3.
    assert event["required_slots"] == 2 and event["optimistic_completion_margin"] == 0
    assert mask.is_legal(actual) and proposal.cpu_queue == "idle"
    for field in ("uav_id", "route", "tx_select", "resource_group", "resource_width", "power_level"):
        assert getattr(actual, field) == getattr(proposal, field)
    assert before == (mask.cpu_frequency_energy_mask.tobytes(), mask.cpu_queue_mask.tobytes(), mask.cpu_deadline_context)


def test_nonidle_is_never_replaced(mask):
    proposal = replace(idle(mask), cpu_queue=0, cpu_frequency=1.)
    actual, event = intervene_cpu_idle(proposal, mask, *scores(mask), .02)
    assert actual is proposal and event is None


def test_inactive_cpu_is_not_intervened(mask):
    proposal = idle(mask)
    actual, event = intervene_cpu_idle(proposal, replace(mask, cpu_queue_branch_active=False), *scores(mask), .02)
    assert actual is proposal and event is None


def test_no_capacity_or_no_energy_support_preserves_idle(mask):
    fallback_only = np.zeros_like(mask.cpu_frequency_energy_mask)
    fallback_only[:, 0] = True
    for changed in (
        replace(mask, cpu_deadline_context=((400.e6, 2, 1.e9),)*4),
        replace(mask, cpu_frequency_energy_mask=fallback_only),
    ):
        proposal = idle(changed)
        actual, event = intervene_cpu_idle(proposal, changed, *scores(changed), .02)
        assert actual is proposal and event is None


def test_legal_local_queue_alias_is_preserved(mask):
    proposal = replace(idle(mask), cpu_queue="local", cpu_frequency=1.)
    actual, event = intervene_cpu_idle(proposal, mask, *scores(mask), .02)
    assert actual is proposal and event is None


def test_each_alternative_uses_its_own_frequency_q(mask):
    mask = replace(mask, cpu_deadline_context=((40.e6, 2, 1.e9),)*4)
    queue = [5., 0., 1., 0., 0.]
    frequencies = [[0., 0., 0., 10.], [0., 0., 0., 2.], [0.]*4, [0.]*4]
    actual, event = intervene_cpu_idle(idle(mask), mask, queue, frequencies, .02)
    assert actual.cpu_queue == 0 and event["selected_cpu_q"] == 10.


def test_highest_q_can_choose_a_lower_feasible_frequency(mask):
    mask = replace(mask, cpu_deadline_context=((20.e6, 4, 1.e9), (400.e6, 2, 1.e9), (0., 0, 1.e9), (0., 0, 1.e9)))
    queue, frequency = scores(mask)
    frequency[0] = [0., 20., 5., 4.]
    actual, event = intervene_cpu_idle(idle(mask), mask, queue, frequency, .02)
    assert actual.cpu_frequency == .25 and event["required_slots"] == 4


def test_q_ties_use_stable_domain_order(mask):
    mask = replace(mask, cpu_deadline_context=((20.e6, 4, 1.e9),)*4)
    actual, _ = intervene_cpu_idle(idle(mask), mask, [0.]*5, [[0.]*4 for _ in range(4)], .02)
    assert actual.cpu_queue == 0 and actual.cpu_frequency == .25


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_candidate_scores_are_rejected(mask, bad):
    queue, frequency = scores(mask)
    frequency[0][-1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        intervene_cpu_idle(idle(mask), mask, queue, frequency, .02)


def test_wrong_domain_geometry_and_uav_are_rejected(mask):
    with pytest.raises(ValueError, match="complete queue/frequency"):
        intervene_cpu_idle(idle(mask), mask, [0.], [[0.]], .02)
    with pytest.raises(ValueError, match="original legal"):
        intervene_cpu_idle(replace(idle(mask), uav_id=1), mask, *scores(mask), .02)
