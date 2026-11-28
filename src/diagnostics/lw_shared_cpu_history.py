"""Reconstruct CPU decision history and assess factual completion risk offline."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from b_dual_gru_campaign import csv_text, digest


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
PREFIX = "lw_shared_cpu_history_20261127"
SEEDS = tuple(range(2026112000, 2026112010))
HORIZON = 500
HISTORY_WINDOW = 8
HISTORY_PRIOR_COUNT = 8


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def matches(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=2e-5)


def cohorts(task, slot):
    source, destination = task["source_uav"], task["destination"]
    if destination is None:
        return None
    transition = task["binding_slot"] if source == destination else task["cpu_entry_slot"]
    if transition is None:
        return None
    first = transition + 1
    terminal = task["completion_slot"] if task["outcome"] == "done" else min(task["deadline_slot"], HORIZON - 1)
    return first <= slot <= terminal


def head_record(task, slot, remaining, grants, max_cycles, proposal):
    required = math.ceil(remaining / max_cycles)
    deadline_left = task["deadline_slot"] - slot + 1
    eligible = (task["binding_slot"] if task["source_uav"] == task["destination"] else task["cpu_entry_slot"]) + 1
    previous = grants[-1] if grants else None
    recent = sum(t >= slot - HISTORY_WINDOW for t in grants)
    return {
        "task_id": task["task_id"], "outcome": task["outcome"], "remaining_cycles": remaining,
        "deadline_slots_left": deadline_left, "required_slots_at_hardware_peak": required,
        "margin_at_hardware_peak": deadline_left - required,
        "required_slots_at_proposed_frequency": math.ceil(remaining / (max_cycles * proposal)) if proposal else None,
        "cpu_queue_age_slots": slot - eligible, "prior_grants": len(grants),
        "unserved_slots_since_last_grant": slot - previous - 1 if previous is not None else None,
        "unserved_slots_since_last_grant_or_entry": slot - previous - 1 if previous is not None else slot - eligible,
        "prior_8_slot_grants": recent,
    }


def reconstruct(episode, trace, capacity):
    seed = episode["evaluation_seed"]
    if (seed, episode["action_trace_sha256"]) != (trace["scene_seed"], trace["action_trace_sha256"]):
        raise ValueError("Task ledger and CPU slot trace differ")
    tasks = {t["task_id"]: t for t in episode["tasks"]}
    remaining = {tid: float(task["cpu_cycles"]) for tid, task in tasks.items()}
    grants = defaultdict(list)
    schedule = defaultdict(list)
    for task in tasks.values():
        for slot in range(HORIZON):
            if cohorts(task, slot):
                schedule[slot, task["destination"]].append(task)
    expected_grid = [(slot, uav) for slot in range(HORIZON) for uav in range(len(capacity))]
    if [(r["slot"], r["uav"]) for r in trace["slots"]] != expected_grid:
        raise ValueError(f"Unexpected CPU slot order in {seed}")
    pairs = []
    totals = Counter()
    for row in trace["slots"]:
        slot, uav = row["slot"], row["uav"]
        ordered = sorted(schedule[slot, uav], key=lambda task: (task["deadline_slot"], task["task_id"]))
        heads = {}
        for task in ordered:
            heads.setdefault(task["source_uav"], task["task_id"])
        local_tasks = [t["task_id"] for t in ordered if t["source_uav"] == uav]
        if (heads.get(uav) != row["local_head"] or local_tasks != row["local_tasks"]
                or len(local_tasks) != row["local_queue_length"]
                or not matches(sum(remaining[tid] for tid in local_tasks), row["local_remaining_cycles"])):
            raise ValueError(f"Local queue reconstruction mismatch at {seed}/{slot}/{uav}")
        chosen, proposed = row["selected_queue"], row["proposed_frequency"]
        remote_sources = [source for source in heads if source != uav]
        if row["remote_legal"] and not remote_sources:
            raise ValueError("Recorded legal remote queue has no reconstructed head")
        if row["local_legal"] and row["remote_legal"]:
            totals["slots_with_both_queues_legal"] += 1
            # A chosen remote source is legal. Otherwise the aggregate mask identifies it
            # only if exactly one remote source has an eligible queue head.
            remote_source = chosen if chosen in remote_sources else remote_sources[0] if len(remote_sources) == 1 else None
            if remote_source is not None:
                decision = {"evaluation_seed": seed, "slot": slot, "uav": uav,
                            "observed_selected_queue": chosen, "remote_source": remote_source,
                            "observed_served_task": row["served_task"]}
                for role, source in (("local", uav), ("remote", remote_source)):
                    tid = heads[source]
                    group = head_record(tasks[tid], slot, remaining[tid], grants[tid], capacity[uav],
                                        proposed if source == chosen else None)
                    decision.update({f"{role}_{key}": value for key, value in group.items()})
                pairs.append(decision)
        served = row["served_task"]
        if served is not None:
            cycles = row["served_cycles"]
            if served != heads.get(chosen) or cycles <= 0 or cycles > remaining[served] + 2e-5:
                raise ValueError(f"CPU service does not agree with the reconstructed EDF head at {seed}/{slot}/{uav}")
            if row["executed_frequency_hz"] * 0.02 > capacity[uav] * proposed + 2e-5:
                raise ValueError("Executed frequency exceeds the recorded proposal")
            remaining[served] = max(0.0, remaining[served] - cycles)
            grants[served].append(slot)
            totals["positive_cpu_service_events"] += 1
        totals["verified_slot_uav_records"] += 1
    if not all(matches(remaining[tid], task["remaining_cycles"]) for tid, task in tasks.items()):
        raise ValueError(f"Task CPU work does not reconcile in scene {seed}")
    totals["verified_task_cycle_ledgers"] = len(tasks)
    totals["verified_local_remote_pairs"] = len(pairs)
    return pairs, totals


def first_task_samples(pairs, tight=False):
    seen = {}
    for pair in pairs:
        for role in ("local", "remote"):
            base = {key[len(role) + 1:]: value for key, value in pair.items()
                    if key.startswith(role + "_") and key != "remote_source"}
            if tight and not 0 <= base["margin_at_hardware_peak"] <= 10:
                continue
            key = pair["evaluation_seed"], base["task_id"]
            if key not in seen:
                seen[key] = {"evaluation_seed": key[0], "slot": pair["slot"], "role": role, **base}
    return list(seen.values())


def grouped_key(row):
    margin = row["margin_at_hardware_peak"]
    work = row["required_slots_at_hardware_peak"]
    return (row["role"], np.searchsorted([0, 4, 11], margin, side="right"),
            np.searchsorted([4, 11], work, side="right"))


def history_features(row):
    gap = row["unserved_slots_since_last_grant"]
    return {
        "since_last_grant": "never" if gap is None else "0_to_2" if gap <= 2 else "3_to_7" if gap <= 7 else "8_plus",
        "waiting_or_queue_age": np.searchsorted([3, 8], row["unserved_slots_since_last_grant_or_entry"], side="right"),
        "recent_grants": min(row["prior_8_slot_grants"], 3),
    }


def factual_risk(samples):
    # Every probability for a scene is estimated only from other development scenes.
    rows = [dict(row) for row in samples if row["outcome"] in {"done", "expired"}]
    for row in rows:
        row["group"], row["success"] = grouped_key(row), int(row["outcome"] == "done")
        row["features"] = history_features(row)
        if row["margin_at_hardware_peak"] < 0 and row["success"]:
            raise ValueError("A completed task exceeded the reconstructed hardware capacity")
    predictions = ("physical", "since_last_grant", "waiting_or_queue_age", "recent_grants")
    losses = {model: defaultdict(list) for model in predictions}
    for scene in SEEDS:
        train = [row for row in rows if row["evaluation_seed"] != scene]
        base, history = defaultdict(list), defaultdict(list)
        for row in train:
            base[row["group"]].append(row["success"])
            for feature, value in row["features"].items():
                history[row["group"], feature, value].append(row["success"])
        for row in rows:
            if row["evaluation_seed"] != scene:
                continue
            physically_impossible = row["margin_at_hardware_peak"] < 0
            factual = base[row["group"]]
            expected = 0.0 if physically_impossible else (sum(factual) + 1) / (len(factual) + 2)
            row["physical_prediction"] = expected
            losses["physical"][scene].append((expected - row["success"]) ** 2)
            for feature, value in row["features"].items():
                observed = history[row["group"], feature, value]
                p = (sum(observed) + HISTORY_PRIOR_COUNT * expected) / (len(observed) + HISTORY_PRIOR_COUNT)
                row[f"{feature}_prediction"] = p
                losses[feature][scene].append((p - row["success"]) ** 2)
    n = np.array([len(losses["physical"][scene]) for scene in SEEDS])
    baseline = np.array([sum(losses["physical"][scene]) for scene in SEEDS])
    draws = np.random.default_rng(20261119).integers(len(SEEDS), size=(10000, len(SEEDS)))
    result = {}
    for name, scene_losses in losses.items():
        totals = np.array([sum(scene_losses[scene]) for scene in SEEDS])
        delta = baseline - totals
        intervals = delta[draws].sum(axis=1) / n[draws].sum(axis=1)
        result[name] = {"brier": float(totals.sum() / n.sum()),
                        "brier_improvement": float(delta.sum() / n.sum()),
                        "paired_95_interval": np.quantile(intervals, [0.025, 0.975]).tolist(),
                        "scene_brier_better_tied_worse": [int((delta > 1e-12).sum()),
                            int((abs(delta) <= 1e-12).sum()), int((delta < -1e-12).sum())]}
    for row in rows:
        for key in ("group", "features", "success"):
            del row[key]
    return rows, {"terminal_samples": len(rows), "done": sum(r["outcome"] == "done" for r in rows),
                  "excluded_truncations": len(samples) - len(rows), "models": result}


def intervention_context(episodes, arm, capacity):
    rows = []
    for episode in episodes:
        seed = episode["evaluation_seed"]
        tasks = {t["task_id"]: t for t in episode["tasks"]}
        for event in episode["cpu_priority_events"]:
            remote = event["remote_head_task_id"]
            if remote is None:
                continue
            slot, uav = event["slot"], event["uav_id"]
            local_task, remote_task = tasks[event["local_head_task_id"]], tasks[remote]
            remote_left = remote_task["deadline_slot"] - slot + 1
            rr = remote_left - event["remote_margin_slots"]
            local_rate = capacity[uav] * event["local_frequency"]
            remote_rate = capacity[uav] * event["original_frequency"]
            lr = event["local_required_slots"]
            rows.append({
                "arm": arm, "evaluation_seed": seed, "slot": slot, "uav": uav,
                "local_task_id": local_task["task_id"], "local_outcome": local_task["outcome"],
                "local_inclusive_deadline_slots": event["remaining_slots"], "local_required_at_proposed_frequency": lr,
                "local_work_lower_bound_exclusive_cycles": (lr - 1) * local_rate,
                "local_work_upper_bound_inclusive_cycles": lr * local_rate,
                "local_had_cpu_service_before": local_task["cpu_entry_slot"] is not None and local_task["cpu_entry_slot"] < slot,
                "remote_task_id": remote, "remote_outcome": remote_task["outcome"],
                "remote_inclusive_deadline_slots": remote_left, "remote_required_at_proposed_frequency": rr,
                "remote_work_lower_bound_exclusive_cycles": (rr - 1) * remote_rate,
                "remote_work_upper_bound_inclusive_cycles": rr * remote_rate,
                "remote_cpu_queue_age": slot - remote_task["cpu_entry_slot"] - 1,
                "remote_physical_margin_slots": event["remote_margin_slots"],
            })
    return rows


def main():
    original = LOGS / "lw_task_expiry_diagnostic_20261127_baseline_tasks.jsonl"
    trace = LOGS / "lw_compute_service_diagnostic_20261127_shared_trace.jsonl"
    priority = LOGS / "lw_shared_cpu_last_chance_20261127_episodes.jsonl"
    guard = LOGS / "lw_shared_cpu_repeat_guard_20261127_episodes.jsonl"
    priority_receipt = read(LOGS / "lw_shared_cpu_last_chance_20261127_validation.json")
    guard_receipt = read(LOGS / "lw_shared_cpu_repeat_guard_20261127_validation.json")
    reference_hashes = {original: priority_receipt["baseline_raw_sha256"], priority: priority_receipt["sha256"][priority.name],
                        guard: guard_receipt["sha256"][guard.name],
                        trace: read(LOGS / "lw_compute_service_diagnostic_20261127_shared_trace_validation.json")["raw_sha256"]}
    if any(digest(path) != sha for path, sha in reference_hashes.items()):
        raise ValueError("Saved CPU or evaluation trace changed")
    run = read(LOGS / "experiment_batches.json")["runs"]["d_shared_seed42"]
    if run["checkpoint_sha256"] != priority_receipt["checkpoint_sha256"] or prior_mismatch(priority_receipt, guard_receipt):
        raise ValueError("The three variants must use the same frozen D-Shared actor")
    snapshot = ROOT / run["snapshot"]
    environment = read(snapshot)["environment"]
    if environment["slot_duration_s"] != 0.02 or environment["episode_horizon"] != HORIZON:
        raise ValueError("Saved CPU reconstruction expects 500 slots of 20 ms")
    capacity = [environment["reference_cpu_frequency_hz"] * environment["profile_ratios"][profile][0] *
                (1 + perturbation[0]) * environment["slot_duration_s"] for profile, perturbation in zip(
                   environment["profile_assignment"], environment["profile_perturbations"], strict=True)]
    episodes, traces, priority_episodes, guard_episodes = map(lines, (original, trace, priority, guard))
    for arm in (episodes, priority_episodes, guard_episodes):
        if tuple(row["evaluation_seed"] for row in arm) != SEEDS:
            raise ValueError("Source episode sequence differs from the registered scenarios")
    totals, contexts = Counter(), []
    for a, b in zip(episodes, traces, strict=True):
        pairs, counts = reconstruct(a, b, capacity)
        contexts.extend(pairs)
        totals.update(counts)
    case_rows = intervention_context(priority_episodes, "local_priority", capacity) + intervention_context(
        guard_episodes, "repeat_guard", capacity)
    for a, b, c in zip(episodes, priority_episodes, guard_episodes, strict=True):
        if any(len({r[key] for r in (a, b, c)}) != 1 for key in ("external_trace_sha256", "arrival_trace_sha256")):
            raise ValueError("Candidate episodes have unmatched exogenous inputs")
    primary, summary = factual_risk(first_task_samples(contexts))
    tight, tight_summary = factual_risk(first_task_samples(contexts, tight=True))
    proof = {"status": "PASS", "scope": "B-trained seed42 40k D-Shared on ten saved LW scenarios",
             "new_rollouts": 0, "training_updates": 0, "sources_sha256": {
                path.relative_to(ROOT).as_posix(): value for path, value in reference_hashes.items()},
             "source_configuration_file_sha256": digest(snapshot), "analysis_source_sha256": digest(Path(__file__)),
             "coverage": dict(totals), "slot_duration_s": environment["slot_duration_s"], "hardware_peak_cycles_per_slot": capacity,
             "intervention_coverage": dict(Counter(r["arm"] for r in case_rows)),
             "risk_target": "factual on-time completion under the original policy, excluding truncations",
             "history_window_slots": HISTORY_WINDOW, "history_shrinkage_pseudocount": HISTORY_PRIOR_COUNT,
             "first_competition": summary, "first_competition_with_peak_margin_0_to_10": tight_summary}
    payloads = {"baseline_decision_pairs.csv": csv_text(contexts), "intervention_context.csv": csv_text(case_rows),
                "task_risk.csv": csv_text([{"cohort": label, **row} for label, group in (
                    ("first_competition", primary), ("first_peak_margin_0_to_10", tight)) for row in group])}
    proof["sha256"] = {f"{PREFIX}_{name}": hashlib.sha256(content.encode()).hexdigest() for name, content in payloads.items()}
    payloads["summary.json"] = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(tuple((LOGS / f"{PREFIX}_{name}", content) for name, content in payloads.items()),
                            group_name="Offline D-Shared CPU service history")
    print(payloads["summary.json"])


def prior_mismatch(priority, guard):
    return any(priority[k] != guard[k] for k in ("checkpoint_sha256", "actor_sha256", "baseline_raw_sha256"))


if __name__ == "__main__":
    main()
