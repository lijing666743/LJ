"""Frozen C CPU diagnostic adapter; policy logits are never labelled Q values."""
from __future__ import annotations

import math

import torch

from ..models.integrated_scheduler import cpu_idle_deadline_critical
from .qmix_cpu_idle_intervention import intervene_cpu_idle


STRUCTURAL_RULE = "idle_to_highest_native_score_legal_optimistic_capacity_atom.v1"
INTERVENTION_RULE = "idle_to_highest_policy_logit_legal_optimistic_capacity_atom.v1"
DIAGNOSTIC_METHOD_ID = "ca_gat_mappo_cpu_idle_intervention"


def cpu_joint_score_tables(joint_scores, mask):
    """Project the complete native joint table without conditional-row mixing."""
    positive = [i for i, level in enumerate(mask.cpu_frequency_domain) if level > 0]
    count = len(mask.cpu_queue_domain) - 1
    values = [float(value) for value in joint_scores]
    if len(values) != 1 + count * len(positive):
        raise ValueError("CPU joint score geometry differs from the complete domains")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite CPU policy score")
    queue_scores = [values[0]] + [0.] * count
    frequency_scores = [[0.] * len(mask.cpu_frequency_domain) for _ in range(count)]
    for qi in range(count):
        for j, fi in enumerate(positive):
            frequency_scores[qi][fi] = values[1 + qi * len(positive) + j]
    return queue_scores, frequency_scores


def native_cpu_pair(joint_scores, mask, *, anti_starvation_mode, delta_t):
    """Independently reconstruct C's masked categorical-probability argmax."""
    cpu_joint_score_tables(joint_scores, mask)
    positive = [i for i, level in enumerate(mask.cpu_frequency_domain) if level > 0]
    pairs = [(0, mask.cpu_frequency_domain.index(mask.canonical_cpu_frequency))]
    legal = [bool(mask.cpu_queue_mask[0])]
    for qi, queue in enumerate(mask.cpu_queue_domain[1:], 1):
        frequencies = mask.mask_for("cpu_frequency", {"cpu_queue": queue})
        for fi in positive:
            pairs.append((qi, fi))
            legal.append(bool(mask.cpu_queue_mask[qi]) and bool(frequencies[fi]))
    if (anti_starvation_mode == "deadline_feasibility_v1"
            and cpu_idle_deadline_critical(mask, delta_t)):
        legal[0] = False
    logits = torch.tensor(joint_scores, dtype=torch.float32)
    support = torch.tensor(legal, dtype=torch.bool)
    distribution = torch.distributions.Categorical(logits=logits.masked_fill(~support, -torch.inf))
    return pairs[int(distribution.probs.argmax())]


def intervene_mappo_cpu_idle(proposal, mask, joint_scores, delta_t):
    """Use the identical physical selector, ranked by C's native joint logits."""
    queues, frequencies = cpu_joint_score_tables(joint_scores, mask)
    actual, event = intervene_cpu_idle(proposal, mask, queues, frequencies, delta_t)
    if event is not None:
        event = dict(event)
        event.update(rule=INTERVENTION_RULE, structural_rule=STRUCTURAL_RULE,
                     score_kind="C_cpu_joint_policy_logit")
        for old, new in (("idle_q", "idle_score"), ("selected_cpu_q", "selected_cpu_score"),
                         ("selected_minus_idle_q", "selected_minus_idle_score")):
            event[new] = event.pop(old)
    return actual, event


class CPUJointLogitCapture:
    """Read-only forward hook on the already executed CPU head, not a new pass."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.rows = []
        self.handle = None

    def __enter__(self):
        def capture(module, arguments, result):
            self.rows.append(result[0].detach().cpu().clone())
        self.handle = self.scheduler.register_forward_hook(capture)
        return self

    def take(self):
        if len(self.rows) != 1:
            raise ValueError("expected exactly one native CPU joint forward per action")
        value = self.rows.pop()
        if value.ndim != 4 or value.shape[:2] != (1, 1):
            raise ValueError("CPU joint diagnostic requires one batch and one time step")
        return value[0, 0].tolist()

    def __exit__(self, *error):
        if self.handle is not None:
            self.handle.remove()
