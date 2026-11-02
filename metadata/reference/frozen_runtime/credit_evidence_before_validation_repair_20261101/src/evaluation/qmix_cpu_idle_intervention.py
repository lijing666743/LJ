"""Bounded CPU-only diagnostic intervention; never a learned policy update."""
from __future__ import annotations

from dataclasses import replace
import math

from .qmix_cpu_deadline_diagnostic import capacity_atoms


INTERVENTION_RULE = "idle_to_highest_q_legal_optimistic_capacity_atom.v1"
DIAGNOSTIC_METHOD_ID = "c_feature_credit_qmix_cpu_idle_intervention"


def intervene_cpu_idle(proposal, mask, queue_q, frequency_q, delta_t):
    """Replace only Idle with a currently legal, optimistic-feasible CPU pair.

    Frequency values must be the full queue-by-frequency Q table, not the
    selected queue's conditional row. Stable domain order resolves exact ties.
    The bound assumes uninterrupted service without future energy/contention
    guarantees. No mask, observation, model, RNG, or original proposal changes.
    """
    if proposal.uav_id != mask.uav_id or not mask.is_legal(proposal):
        raise ValueError("intervention requires an original legal proposal")
    qi = mask.cpu_queue_domain.index(mask._normalise("cpu_queue", proposal.cpu_queue))
    if qi != 0 or not mask.cpu_queue_branch_active:
        return proposal, None
    atoms = [atom for atom in capacity_atoms(mask, delta_t)
             if atom["capacity_feasible"]]
    if not atoms:
        return proposal, None
    if (len(queue_q) != len(mask.cpu_queue_domain)
            or len(frequency_q) != len(mask.cpu_queue_domain) - 1
            or any(len(row) != len(mask.cpu_frequency_domain) for row in frequency_q)):
        raise ValueError("CPU Q values must use the complete queue/frequency domains")
    idle_q = float(queue_q[0])
    scored = []
    for atom in atoms:
        score = (float(queue_q[atom["queue_index"]])
                 + float(frequency_q[atom["queue_index"] - 1][atom["frequency_index"]]))
        if not math.isfinite(score):
            raise ValueError("non-finite Q value on a feasible CPU atom")
        scored.append((score, atom))
    if not math.isfinite(idle_q):
        raise ValueError("non-finite Idle Q value")
    score, atom = max(scored, key=lambda item: item[0])
    actual = replace(proposal, cpu_queue=atom["queue"], cpu_frequency=atom["frequency"])
    if not mask.is_legal(actual):
        raise ValueError("CPU intervention violates the original action masks")
    event = {"rule": INTERVENTION_RULE, "uav_id": proposal.uav_id,
             "queue_index": atom["queue_index"], "queue": atom["queue"],
             "frequency_index": atom["frequency_index"], "frequency": atom["frequency"],
             "required_slots": atom["required_slots"],
             "optimistic_completion_margin": atom["completion_margin"],
             "feasible_atom_count": len(atoms), "idle_q": idle_q,
             "selected_cpu_q": score, "selected_minus_idle_q": score - idle_q}
    return actual, event
