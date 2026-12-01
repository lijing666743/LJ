"""Independent joint-logit adapter and passive capture checks."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import load_run_config
from src.env.actions import ActionProposal
from src.env.environment import U2UMECEnvironment
from src.evaluation.mappo_cpu_idle_intervention import (
    CPUJointLogitCapture, cpu_joint_score_tables, intervene_mappo_cpu_idle, native_cpu_pair,
)


@pytest.fixture
def mask():
    config = load_run_config(Path(__file__).resolve().parents[1] /
                             "experiments/task-allocation/configs/c-seed43-40k.json")
    original = U2UMECEnvironment(config).reset().observations[0].action_masks
    return replace(original, cpu_queue_branch_active=True,
                   cpu_queue_mask=np.array([True, True, True, False, False]),
                   cpu_frequency_energy_mask=np.ones_like(original.cpu_frequency_energy_mask),
                   cpu_deadline_context=((20.e6, 4, 1.e9), (400.e6, 2, 1.e9),
                                         (0., 0, 1.e9), (0., 0, 1.e9)))


def idle(mask):
    route = next(v for v, legal in zip(mask.route_domain, mask.route_mask) if legal)
    return ActionProposal(uav_id=mask.uav_id, route=route, tx_select="idle",
                          resource_group="idle", resource_width=1, power_level=0.,
                          cpu_queue="idle", cpu_frequency=0.)


def test_complete_flat_joint_mapping(mask):
    q, f = cpu_joint_score_tables(list(range(13)), mask)
    assert q == [0., 0., 0., 0., 0.]
    assert f == [[0., 1., 2., 3.], [0., 4., 5., 6.],
                 [0., 7., 8., 9.], [0., 10., 11., 12.]]


def test_own_queue_scores_and_optimistic_capacity_filter(mask):
    proposal = idle(mask)
    scores = [100., 3., 7., 4., 999., 999., 999.] + [0.] * 6
    actual, event = intervene_mappo_cpu_idle(proposal, mask, scores, .02)
    assert actual.cpu_queue == 0 and actual.cpu_frequency == .5
    assert event["selected_cpu_score"] == 7. and event["idle_score"] == 100.
    assert event["score_kind"] == "C_cpu_joint_policy_logit"
    assert not any(key.endswith("_q") for key in event)
    assert replace(actual, cpu_queue="idle", cpu_frequency=0.) == proposal


def test_full_joint_scores_choose_another_queue(mask):
    changed = replace(mask, cpu_deadline_context=((20.e6, 4, 1.e9),) * 4)
    actual, _ = intervene_mappo_cpu_idle(idle(changed), changed,
                                       [100., 1., 2., 3., 20., 4., 5.] + [0.] * 6, .02)
    assert actual.cpu_queue == 1 and actual.cpu_frequency == .25


def test_nonidle_and_no_feasible_head_unchanged(mask):
    proposal = replace(idle(mask), cpu_queue="local", cpu_frequency=1.)
    assert intervene_mappo_cpu_idle(proposal, mask, [0.] * 13, .02) == (proposal, None)
    changed = replace(mask, cpu_deadline_context=((400.e6, 2, 1.e9),) * 4)
    proposal = idle(changed)
    assert intervene_mappo_cpu_idle(proposal, changed, [0.] * 13, .02) == (proposal, None)


def test_stable_ties_and_masks_are_unmodified(mask):
    before = mask.cpu_queue_mask.tobytes(), mask.cpu_frequency_energy_mask.tobytes()
    actual, _ = intervene_mappo_cpu_idle(idle(mask), mask, [0.] * 13, .02)
    assert actual.cpu_queue == 0 and actual.cpu_frequency == .25
    assert before == (mask.cpu_queue_mask.tobytes(), mask.cpu_frequency_energy_mask.tobytes())


@pytest.mark.parametrize("values", [[0.]*12, [0.]*14, [float('nan')]+[0.]*12,
                                    [float('inf')]+[0.]*12])
def test_bad_joint_scores_rejected(mask, values):
    with pytest.raises(ValueError):
        cpu_joint_score_tables(values, mask)


def test_native_argmax_and_last_chance_support(mask):
    scores = [100.] + [0.] * 12
    assert native_cpu_pair(scores, mask, anti_starvation_mode="none", delta_t=.02) == (0, 0)
    critical = replace(mask, cpu_deadline_context=((40.e6, 2, 1.e9), (400.e6, 2, 1.e9),
                                                  (0., 0, 1.e9), (0., 0, 1.e9)))
    assert native_cpu_pair(scores, critical, anti_starvation_mode="deadline_feasibility_v1",
                           delta_t=.02) == (1, 1)


def test_hook_captures_same_output_and_removes_itself():
    class Head(torch.nn.Module):
        def forward(self, value):
            return value + 1, {}
    head = Head()
    value = torch.arange(26, dtype=torch.float32).reshape(1, 1, 2, 13)
    expected = head(value)[0]
    before = torch.get_rng_state().clone()
    with CPUJointLogitCapture(head) as capture:
        result = head(value)[0]
        rows = capture.take()
        assert torch.equal(result, expected) and rows == expected[0, 0].tolist()
        with pytest.raises(ValueError, match="exactly one"):
            capture.take()
    assert not head._forward_hooks and torch.equal(before, torch.get_rng_state())


def test_hook_removed_after_error():
    head = torch.nn.Identity()
    with pytest.raises(RuntimeError):
        with CPUJointLogitCapture(head):
            raise RuntimeError("test")
    assert not head._forward_hooks
