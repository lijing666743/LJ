"""Within-replay memory sensitivity by actor-visible, branch-specific deadline slack."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..models.ca_gat_mappo import MAPPOTensorSpec, RouteOptionFeatureExtractor


STRATA = ("all", "near", "other", "unknown")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261124


def _node_ids(mask, domain):
    return [int(value) for value, legal in zip(domain, mask, strict=True)
            if legal and isinstance(value, (int, np.integer))]


def _slot_count(raw):
    """Invert float32 tensorization of integer slot counts, checking the scale."""
    rounded = round(raw)
    if abs(raw - rounded) > 1e-3 or rounded < 0:
        raise ValueError(f"non-integral or negative slot count {raw}")
    return rounded


def _urgency(branch, tensors, t, agent, mask, layout, scale):
    actor = tensors.self_features[0, t, agent]
    if branch == "Route":
        heads = [layout._queue(actor, layout.unbound_start)]
    elif branch == "TX":
        queues = layout._indexed_queues(actor, layout.tx_start)
        heads = [queues[i] for i in _node_ids(mask.tx_select_mask, mask.tx_select_domain)]
    elif branch == "CPU":
        queues = layout._indexed_queues(actor, layout.cpu_start)
        positive = np.asarray(mask.cpu_frequency_domain) > 0
        eligible = np.asarray(mask.cpu_queue_mask).copy()
        eligible[1:] &= np.any(mask.cpu_frequency_energy_mask[:, positive], axis=1)
        heads = [queues[i] for i in _node_ids(eligible, mask.cpu_queue_domain)]
    else:
        raise ValueError(f"unrecognized decision branch {branch}")
    # A missing head on a legal queue could conceal a more urgent task.
    if not heads or any(float(head[layout._QUEUE['head_valid']]) < .5 for head in heads):
        return "unknown"
    slots = min(_slot_count(float(head[layout._QUEUE['head_slack']]) * scale) for head in heads)
    if slots == 0:
        return "unknown"
    return "near" if slots <= 3 else "other"


def _remote_ages(actor, t, agent, mask, config, ages):
    """Count each eligible Route agent-slot × legal remote destination once."""
    horizon = config.environment.episode_horizon
    ru = config.environment.ru_count
    for target in _node_ids(mask.route_mask, mask.route_domain):
        public = actor.neighbor_public_features[0, t, agent, target]
        edge = actor.edge_features[0, t, agent, target]
        # Match ActorObservationTensorizer._public_matrix and _edge_matrix.
        message = (_slot_count(float(public[15]) * horizon - 1)
                   if float(public[16]) > .5 else None)
        csi = (_slot_count(float(edge[3 + 2 * ru]) * horizon)
               if float(edge[2 + 2 * ru]) > .5 else None)
        for key, value in (("message", message), ("csi", csi)):
            ages[key]["invalid" if value is None else str(value)] += 1


def _new_counts():
    return dict(decisions=0, flips=0, baseline_ties=0, ablated_ties=0,
                sum_baseline_margin=0., sum_ablated_margin=0.)


def _describe(counts):
    n = counts['decisions']
    return {**counts,
            'flip_rate': counts['flips'] / n if n else None,
            'baseline_margin_mean': counts['sum_baseline_margin'] / n if n else None,
            'ablated_margin_mean': counts['sum_ablated_margin'] / n if n else None,
            'margin_change_mean': ((counts['sum_ablated_margin'] - counts['sum_baseline_margin']) / n
                                   if n else None)}


def summarize_episode(rows, chunks, config):
    """Summarize the scored active/multichoice rows of one ordered ReplaySequence episode."""
    chunks = list(chunks)
    if not chunks or chunks[0].first_slot != 0:
        raise ValueError('episode needs the first decision slot')
    episode = chunks[0].episode
    slots = []
    for chunk in chunks:
        if chunk.episode != episode or chunk.first_slot != len(slots):
            raise ValueError('expected one contiguous episode')
        slots.extend((chunk, t) for t in range(chunk.length))
    if len(slots) != config.environment.episode_horizon:
        raise ValueError('expected a complete replay episode')
    layout = RouteOptionFeatureExtractor(MAPPOTensorSpec.from_config(config))
    scale = max(1, config.environment.maximum_task_slack_slots)
    shared = config.training.qmix.c_feature_backbone_mode == 'shared_single_v1'
    counts = {(('Shared' if shared else lane), branch, urgency): _new_counts()
              for branch, lane in (('Route', 'Route'), ('TX', 'Main'), ('CPU', 'Main'))
              for urgency in STRATA}
    ages = {'message': Counter(), 'csi': Counter()}
    seen = set()
    for row in rows:
        slot, agent, branch, lane = row['slot'], row['agent'], row['branch'], row['lane']
        key = (slot, agent, branch)
        if (row['episode'] != episode or row['legal_count'] < 2 or key in seen
                or not 0 <= slot < len(slots) or not 0 <= agent < layout.uav_count):
            raise ValueError('invalid, duplicated, or non-multichoice scoring row')
        seen.add(key)
        chunk, t = slots[slot]
        mask = chunk.contracts[0][t][agent]
        if mask.uav_id != agent:
            raise ValueError('agent and stored action mask identity differ')
        stratum = _urgency(branch, chunk.actor, t, agent, mask, layout, scale)
        if branch == 'Route':
            _remote_ages(chunk.actor, t, agent, mask, config, ages)
        baseline, ablated = float(row['baseline_margin']), float(row['ablated_margin'])
        if not np.isfinite(baseline) or not np.isfinite(ablated):
            raise ValueError('non-finite candidate score margin')
        for urgency in ('all', stratum):
            dst = counts[lane, branch, urgency]
            dst['decisions'] += 1
            dst['flips'] += int(row['flipped'])
            dst['baseline_ties'] += int(row['baseline_tie'])
            dst['ablated_ties'] += int(row['ablated_tie'])
            dst['sum_baseline_margin'] += baseline
            dst['sum_ablated_margin'] += ablated
    return {'episode': episode, 'groups': [
        {'lane': lane, 'branch': branch, 'urgency': urgency, **_describe(values)}
        for (lane, branch, urgency), values in counts.items()],
        'route_remote_age_counts': {kind: dict(freq) for kind, freq in ages.items()}}


def _near_vs_other(groups, lane, branch):
    near = groups[lane, branch, 'near']
    other = groups[lane, branch, 'other']
    pairs = [(n, o) for n, o in zip(near, other, strict=True) if n['decisions'] and o['decisions']]
    result = {'lane': lane, 'branch': branch, 'episode_count': len(near),
              'episodes_with_near': sum(bool(n['decisions']) for n in near),
              'episodes_with_other': sum(bool(o['decisions']) for o in other),
              'paired_episodes': len(pairs), 'difference_pp': None, 'ci95_pp': None}
    if not pairs:
        return {**result, 'status': 'no_episodes_with_both_strata'}
    counts = np.array([[n['flips'], n['decisions'], o['flips'], o['decisions']]
                       for n, o in pairs], dtype=np.int64)

    def difference(totals):
        return 100 * (totals[..., 0] / totals[..., 1] - totals[..., 2] / totals[..., 3])

    result['difference_pp'] = float(difference(counts.sum(axis=0)))
    if len(pairs) == 1:
        return {**result, 'status': 'single_paired_episode'}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(pairs), size=(BOOTSTRAP_DRAWS, len(pairs)))
    values = difference(counts[indices].sum(axis=1))
    return {**result, 'status': 'estimated', 'ci95_pp': np.quantile(values, [.025, .975]).tolist()}


def summarize_condition(episode_summaries):
    """Combine one actor/donor combination without pooling training seeds or replay donors."""
    summaries = sorted(episode_summaries, key=lambda item: item['episode'])
    episodes = [summary['episode'] for summary in summaries]
    if not summaries or len(set(episodes)) != len(episodes):
        raise ValueError('expected a non-empty set of distinct replay episodes')
    groups = defaultdict(list)
    ages = {'message': Counter(), 'csi': Counter()}
    for summary in summaries:
        current = {(row['lane'], row['branch'], row['urgency']): row for row in summary['groups']}
        if len(current) != len(summary['groups']) or (groups and set(current) != set(groups)):
            raise ValueError('inconsistent group identities across episodes')
        for key, row in current.items():
            groups[key].append(row)
        for kind, counter in ages.items():
            counter.update(summary['route_remote_age_counts'][kind])
    totals = []
    for (lane, branch, urgency), records in groups.items():
        pooled = {name: sum(r[name] for r in records) for name in _new_counts()}
        totals.append({'lane': lane, 'branch': branch, 'urgency': urgency,
                       'episodes_with_decisions': sum(r['decisions'] > 0 for r in records),
                       **_describe(pooled)})
    return {'episodes': episodes, 'groups': totals,
            'near_vs_other': [_near_vs_other(groups, lane, branch)
                              for lane, branch, urgency in groups if urgency == 'all'],
            'bootstrap': {'unit': 'paired replay episode with decisions in both strata',
                          'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'estimand': 'near minus other, pooled decision flip rates, percentage points'},
            'urgency_definition': 'Near = 1–3 inclusive slots, other >3. Route uses the unbound head; '
                                  'TX/CPU use minimum head slack over legal non-idle queues.',
            'route_remote_age_counts': {kind: dict(freq) for kind, freq in ages.items()}}
