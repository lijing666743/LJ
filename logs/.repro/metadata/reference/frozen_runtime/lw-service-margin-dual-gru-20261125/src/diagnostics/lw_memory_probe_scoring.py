"""One-slot memory interventions on recorded LW observations and action contracts."""
from __future__ import annotations

from dataclasses import fields

import torch


def _window(actor, start, end, *, independent=False):
    """Preserve the original actor class, including for archived runtimes."""
    def take(tensor):
        sliced = tensor[:, start:end]
        return sliced.transpose(0, 1).contiguous() if independent else sliced

    values = {}
    for field in fields(actor):
        value = getattr(actor, field.name)
        if field.name in ("action_masks", "action_indices"):
            values[field.name] = {key: take(tensor) for key, tensor in value.items()}
        else:
            values[field.name] = take(value)
    return type(actor)(**values)


def _groups(output):
    """Keep official action ordering, including complete TX and CPU atoms."""
    credit = output.credit_values
    return {
        "Route": (credit["route"], output.masks["route"], output.active[..., 0]),
        "TX": (credit["tx_atom_scores"], credit["tx_support"], output.active[..., 1]),
        "CPU": (credit["cpu_atom_scores"], credit["cpu_support"], output.active[..., 5]),
    }


def _signed_margin(scores, choice):
    """Compare the factual winner with the strongest *other* legal atom."""
    winner = scores.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    rivals = scores.scatter(-1, choice.unsqueeze(-1), -torch.inf)
    return winner - rivals.amax(-1)


def _decision_rows(branch, lane, baseline, perturbed, episode, first_slot):
    scores, legal, active = baseline
    changed, changed_legal, changed_active = perturbed
    if not torch.equal(legal, changed_legal) or not torch.equal(active, changed_active):
        raise ValueError(f"{branch} legal support or decision opportunity changed")
    if not torch.isfinite(scores[legal]).all() or not torch.isfinite(changed[legal]).all():
        raise ValueError(f"{branch} contains a nonfinite legal action score")
    # Each independent slot is now a batch member with one time step.
    valid = active[:, 0].bool() & (legal[:, 0].sum(-1) >= 2)
    locations = valid.nonzero()
    if len(locations) == 0:
        return []
    legal = legal[:, 0][valid]
    scores = scores[:, 0][valid].masked_fill(~legal, -torch.inf)
    changed = changed[:, 0][valid].masked_fill(~legal, -torch.inf)
    choice = scores.argmax(-1)
    next_choice = changed.argmax(-1)
    margin = _signed_margin(scores, choice)
    next_margin = _signed_margin(changed, choice)
    next_tie = (changed == changed.amax(-1, keepdim=True)).sum(-1) > 1
    records = []
    for (offset, uav), count, original, new, before, after, tied in zip(
        locations.tolist(), legal.sum(-1).tolist(), choice.tolist(), next_choice.tolist(),
        margin.tolist(), next_margin.tolist(), next_tie.tolist(),
    ):
        records.append({
            "episode": episode, "slot": first_slot + offset, "agent": uav,
            "branch": branch, "lane": lane, "legal_count": count,
            "baseline_choice": original, "ablated_choice": new, "flipped": original != new,
            "baseline_margin": before, "ablated_margin": after,
            "baseline_tie": before == 0, "ablated_tie": tied,
        })
    return records


class _BaselineChoiceChanged(ValueError):
    """The independently rebatched baseline chose a different atom."""


def _check_noop(sequence_output, parallel_output):
    """A baseline rebatched as independent one-step calls must retain its actions."""
    for key in sequence_output.indices:
        if not torch.equal(sequence_output.indices[key].transpose(0, 1), parallel_output.indices[key]):
            raise _BaselineChoiceChanged(f"Independent baseline changed a decoded {key} index")
    for branch, (score, support, active) in _groups(sequence_output).items():
        one_step, one_support, one_active = _groups(parallel_output)[branch]
        if not torch.equal(support.transpose(0, 1), one_support):
            raise ValueError(f"Independent baseline changed {branch} support")
        if not torch.equal(active.transpose(0, 1), one_active):
            raise ValueError(f"Independent baseline changed {branch} activity")
        torch.testing.assert_close(score.transpose(0, 1)[one_support], one_step[one_support],
                                   rtol=2e-5, atol=2e-6)


def _check_cross(branch, baseline, untouched):
    for left, right in zip(baseline, untouched):
        if not torch.equal(left, right):
            raise ValueError(f"Intervention in the opposite lane changed {branch}")


def _measure_block(agent, dual, hidden, actor, episode_contracts, start, end, slot, episode):
    width = agent.spec.gru_hidden_dimension
    seq = _window(actor, start, end)
    contracts = episode_contracts[start:end]
    chronological = agent.actions(seq, hidden, (contracts,))
    main, route, last = agent._features(seq, hidden)
    states = torch.cat((main[0], route[0]), -1) if dual else main[0]
    torch.testing.assert_close(last, chronological.hidden_out, rtol=0, atol=0)
    torch.testing.assert_close(states[:, -1], last, rtol=0, atol=0)
    incoming = torch.cat((hidden.unsqueeze(1), states[:, :-1]), dim=1)[0]
    single = _window(actor, start, end, independent=True)
    single_contracts = tuple((step,) for step in contracts)
    factual = agent.actions(single, incoming, single_contracts)
    _check_noop(chronological, factual)
    expected_out = states[0]
    torch.testing.assert_close(factual.hidden_out, expected_out, rtol=2e-5, atol=2e-6)
    base = _groups(factual)
    rows = []
    if dual:
        erase_route = incoming.clone()
        erase_route[..., width:] = 0
        erase_main = incoming.clone()
        erase_main[..., :width] = 0
        route_zero = _groups(agent.actions(single, erase_route, single_contracts))
        main_zero = _groups(agent.actions(single, erase_main, single_contracts))
        _check_cross("Route", base["Route"], main_zero["Route"])
        _check_cross("TX", base["TX"], route_zero["TX"])
        _check_cross("CPU", base["CPU"], route_zero["CPU"])
    else:
        shared_zero = _groups(agent.actions(single, torch.zeros_like(incoming), single_contracts))
    for branch in base:
        if dual:
            treatment = route_zero if branch == "Route" else main_zero
            lane = "Route" if branch == "Route" else "Main"
        else:
            treatment = shared_zero
            lane = "Shared"
        if slot + start == 0:
            _check_cross(branch, tuple(v[0] for v in base[branch]),
                         tuple(v[0] for v in treatment[branch]))
        rows.extend(_decision_rows(branch, lane, base[branch], treatment[branch],
                                   episode, slot + start))
    return last, rows


@torch.inference_mode()
def measure_episode(agent, chunks, config):
    """Return active, non-forced decisions from one complete ordered saved episode.

    The final checkpoint reconstructs factual incoming states from slot zero.
    Every intervention reads that factual prefix and the recorded current inputs.
    A tie uses the first legal maximum, as in the production decoder. Both
    margins refer to the same factual winner, including after its rank changes.
    """
    mode = config.training.qmix.c_feature_backbone_mode
    if mode not in ("shared_single_v1", "dual_private_v1") or agent.training:
        raise ValueError("Expected an eval-mode D or D-Shared agent")
    chunks = tuple(chunks)
    if not chunks:
        raise ValueError("A complete replay episode is required")
    episode = chunks[0].episode
    hidden = agent.initial_hidden()
    width = agent.spec.gru_hidden_dimension
    dual = mode == "dual_private_v1"
    if hidden.shape[-1] != width * (2 if dual else 1) or hidden.count_nonzero():
        raise ValueError("Invalid hidden shape or nonzero initial state")
    slot = 0
    rows = []
    for index, chunk in enumerate(chunks):
        if chunk.episode != episode or chunk.first_slot != slot:
            raise ValueError("Episode chunks must be complete and chronological")
        if bool(chunk.bootstrap[0, -1]) != (index < len(chunks) - 1):
            raise ValueError("The replay terminal marker differs from the episode boundary")
        actor = chunk.actor.to(hidden.device)
        starts = actor.episode_starts
        if starts[:, 0].ne(slot == 0).any() or starts[:, 1:].any():
            raise ValueError("Unexpected recurrent reset inside this episode")
        # A bounded block avoids allocating full-episode TX candidate tensors.
        for start in range(0, chunk.length, 16):
            end = min(start + 16, chunk.length)
            try:
                next_hidden, decisions = _measure_block(
                    agent, dual, hidden, actor, chunk.contracts[0], start, end, slot, episode)
            except _BaselineChoiceChanged:
                # Near ties can select different atoms across BLAS batch geometries.
                # Repeat the entire block in production one-slot geometry; every
                # no-op and cross-lane check still runs and any discrepancy aborts.
                next_hidden = hidden
                decisions = []
                for tick in range(start, end):
                    next_hidden, one_slot = _measure_block(
                        agent, dual, next_hidden, actor, chunk.contracts[0], tick, tick + 1,
                        slot, episode)
                    decisions.extend(one_slot)
            hidden = next_hidden
            rows.extend(decisions)
        slot += chunk.length
    if slot != config.environment.episode_horizon:
        raise ValueError("Replay does not cover the configured episode horizon")
    return rows
