"""Frozen, scene-paired CPU action ranking with and without waiting history."""

from collections import Counter, defaultdict
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import lw_shared_cpu_history as diagnosis
import lw_shared_cpu_last_chance as shared


PREFIX = "lw_shared_cpu_wait_risk_20261127"
LOGS, ROOT, SEEDS = shared.LOGS, shared.ROOT, shared.SEEDS
read, jsonl, digest = shared.read, shared.jsonl, shared.digest
PAIRED = shared.paired_runner
ARMS = ("physical", "wait_history")
MAX_CANDIDATE_MARGIN = 10


class RiskTable:
    """The predeclared factual strata, excluding the entire evaluated scene."""

    def __init__(self, rows, excluded_scene, use_history):
        self.excluded_scene = excluded_scene
        self.use_history = use_history
        self.physical = defaultdict(Counter)
        self.history = defaultdict(Counter)
        self.used_scenes = set()
        for row in rows:
            if row["evaluation_seed"] == excluded_scene:
                continue
            key = diagnosis.grouped_key(row)
            wait_bin = self.wait_bin(row["unserved_slots_since_last_grant_or_entry"])
            outcome = row["outcome"]
            self.physical[key][outcome] += 1
            self.history[key, wait_bin][outcome] += 1
            self.used_scenes.add(row["evaluation_seed"])

    @staticmethod
    def wait_bin(wait_slots):
        return int(wait_slots >= 3) + int(wait_slots >= 8)

    def probability(self, role, remaining, deadline, max_cycles, wait_slots):
        if remaining <= 0:
            return 1.0
        if deadline <= 0:
            return 0.0
        required = math.ceil(remaining / max_cycles)
        if required > deadline:
            return 0.0
        key = diagnosis.grouped_key({
            "role": role, "margin_at_hardware_peak": deadline - required,
            "required_slots_at_hardware_peak": required,
        })
        group = self.physical.get(key)
        if not group:
            return None
        prior = (group["done"] + 1) / (group.total() + 2)
        if not self.use_history:
            return prior
        history = self.history.get((key, self.wait_bin(wait_slots)), Counter())
        count = diagnosis.HISTORY_PRIOR_COUNT
        return (history["done"] + count * prior) / (history.total() + count)

    def benefit(self, role, cycles, deadline, max_cycles, preferred_level, wait_slots):
        served = self.probability(role, max(0.0, cycles - max_cycles * preferred_level),
                                  deadline - 1, max_cycles, 0)
        waited = self.probability(role, cycles, deadline - 1, max_cycles, wait_slots + 1)
        if served is None or waited is None:
            return None
        return max(0.0, served - waited)


def best_atoms(mask, scores, support):
    levels = tuple(v for v in mask.cpu_frequency_domain if v > 0)
    atoms = {}
    for qi, source in enumerate(mask.cpu_queue_domain[1:]):
        start = 1 + qi * len(levels)
        legal = [(scores[i], level) for i, level in enumerate(levels, start) if support[i]]
        if legal:
            atoms[source] = max(legal, key=lambda atom: atom[0])
    return atoms


def choose_queue(proposal, mask, scores, support, delta_t, table, wait_by_source):
    original = proposal.cpu_queue
    local = mask.uav_id
    if original == mask.cpu_idle_action or not mask.cpu_queue_mask[mask.cpu_queue_domain.index(local)]:
        return proposal, None
    atoms = best_atoms(mask, scores, support)
    if original not in atoms or atoms[original][1] != proposal.cpu_frequency:
        raise ValueError("Recorded CPU proposal differs from its original best legal frequency")
    if original == local:
        alternatives = [source for source in atoms if source != local]
    else:
        alternatives = [local] if local in atoms else []
    if not alternatives:
        return proposal, None

    def benefit(source):
        qi = mask.cpu_queue_domain.index(source) - 1
        cycles, deadline, fmax = mask.cpu_deadline_context[qi]
        fcycles = fmax * delta_t
        level = atoms[source][1]
        role = "local" if source == local else "remote"
        delta = table.benefit(role, cycles, deadline, fcycles, level, wait_by_source[source])
        margin = deadline - math.ceil(cycles / fcycles)
        return delta, margin

    current_benefit, current_margin = benefit(original)
    if current_benefit is None:
        return proposal, "unseen_original_stratum"
    candidates = []
    for source in alternatives:
        delta, margin = benefit(source)
        if delta is not None and 0 <= margin <= MAX_CANDIDATE_MARGIN and delta > current_benefit + 1e-12:
            candidates.append((delta, atoms[source][0], source, margin))
    if not candidates:
        return proposal, "no_positive_net_gain_in_window"
    predicted, _, source, margin = max(candidates, key=lambda a: a[:2])
    actual = replace(proposal, cpu_queue=source, cpu_frequency=atoms[source][1])
    if not mask.is_legal(actual):
        raise ValueError("Risk comparison selected an illegal CPU queue/frequency")
    return actual, {"uav_id": local, "original_source": original, "chosen_source": source,
                    "original_benefit": current_benefit, "chosen_benefit": predicted,
                    "original_hardware_margin": current_margin, "chosen_hardware_margin": margin,
                    "original_wait_slots": wait_by_source[original], "chosen_wait_slots": wait_by_source[source]}


def evaluate_arm(runner, config, contract, baseline, qmix_runner, run_episode, tables, arm):
    observed, pending = [], []

    class HistoryEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.last_grant = {}
            observed.append(self)

        def terminal_tasks(self):
            return [task.snapshot() for _, task in sorted(self.lifecycle.tasks.items())]

        def step(self, proposals):
            slot = self.slot
            result = super().step(proposals)
            executed = {}
            for row in result.info["service"]["cpu"]:
                if row["service_cycles"] > 0:
                    self.last_grant[row["task_id"]] = slot
                    executed[row["executor_uav"]] = row["task_id"]
            for event in pending:
                event["settlement"]["chosen_head_served"] = executed.get(event["uav_id"]) == event["chosen_task_id"]
            pending.clear()
            return result

    def action(proposal, mask, scores, support, delta_t, _capacity):
        if proposal.cpu_queue == mask.cpu_idle_action:
            return proposal, None
        env, = observed
        obs = env.current_observations[mask.uav_id]
        heads = obs.private_queues.cpu_by_source.head_task_id
        waits = {}
        for qi, source in enumerate(mask.cpu_queue_domain[1:], 1):
            if not mask.cpu_queue_mask[qi]:
                continue
            tid = int(heads[source])
            task = env.lifecycle.tasks[tid]
            if task.destination != mask.uav_id or task.source_uav != source:
                raise ValueError("Risk scoring can only use the current UAV's own CPU heads")
            last = env.last_grant.get(tid)
            queue_entry = task.binding_slot if source == mask.uav_id else task.cpu_entry_slot
            waits[source] = env.slot - (last if last is not None else queue_entry) - 1
            if waits[source] < 0:
                raise ValueError("CPU waiting clock precedes the local queue entry")
        choice, detail = choose_queue(proposal, mask, scores, support, delta_t, tables[env.config.seed], waits)
        if isinstance(detail, dict):
            detail["chosen_task_id"] = int(heads[choice.cpu_queue])
            detail["original_task_id"] = int(heads[proposal.cpu_queue])
            detail["settlement"] = {}
            pending.append(detail)
        return choice, detail

    with (patch.object(qmix_runner, "U2UMECEnvironment", HistoryEnvironment),
          patch.object(PAIRED, "prioritize", new=action)):
        rows = PAIRED.evaluate(runner, run_episode, config, contract, baseline, None, observed)
    for row in rows:
        row["model"] = f"d_shared_cpu_risk_{arm}"
        row["evaluation_run_id"] = row["evaluation_run_id"].removesuffix(
            "__cpu_local_priority_20261127") + f"__cpu_risk_{arm}_20261127"
        for event in row["cpu_priority_events"]:
            if not event["settlement"]:
                raise ValueError("Changed CPU proposal has no execution record")
    return rows


def load_samples():
    samples_file = LOGS / f"{diagnosis.PREFIX}_task_risk.csv"
    samples_digest = digest(samples_file)
    receipt = read(LOGS / f"{diagnosis.PREFIX}_summary.json")
    if (receipt["status"] != "PASS" or samples_digest != receipt["sha256"][samples_file.name]
            or digest(Path(diagnosis.__file__)) != receipt["analysis_source_sha256"]):
        raise ValueError("Offline risk evidence differs from the validated file")
    with samples_file.open(encoding="utf-8", newline="") as stream:
        rows = [
            {"evaluation_seed": int(row["evaluation_seed"]), "role": row["role"], "outcome": row["outcome"],
             "margin_at_hardware_peak": int(row["margin_at_hardware_peak"]),
             "required_slots_at_hardware_peak": int(row["required_slots_at_hardware_peak"]),
             "unserved_slots_since_last_grant_or_entry": int(row["unserved_slots_since_last_grant_or_entry"])}
            for row in csv.DictReader(stream) if row["cohort"] == "first_competition"
        ]
    if len(rows) != receipt["first_competition"]["terminal_samples"]:
        raise ValueError("Risk sample count differs from the offline audit")
    return rows, samples_digest


def main():
    run = read(LOGS / "experiment_batches.json")["runs"][PAIRED.RUNS["shared"]]
    checkpoint = ROOT / run["checkpoint"]
    manifest = shared.RUNTIME / "manifest.json"
    historical = read(shared.HISTORICAL)
    old_priority = read(LOGS / f"{shared.PREFIX}_validation.json")
    old_guard = read(LOGS / "lw_shared_cpu_repeat_guard_20261127_validation.json")
    baseline_file = LOGS / "lw_task_expiry_diagnostic_20261127_baseline_tasks.jsonl"
    if ((run["training_seed"], run["steps"], old_priority["status"]) != (42, 40_000, "PASS")
            or digest(baseline_file) != old_priority["baseline_raw_sha256"]
            or digest(Path(PAIRED.__file__)) != old_priority["paired_runner_sha256"]
            or digest(checkpoint) != old_priority["checkpoint_sha256"]
            or run["checkpoint_sha256"] != old_priority["checkpoint_sha256"]
            or digest(manifest) != shared.MANIFEST_SHA256
            or any(digest(shared.RUNTIME / key) != sha for key, sha in read(manifest)["files"].items())):
        raise ValueError("Saved D-Shared evaluation, model, or runtime differs from its registration")
    files = {key: LOGS / f"{PREFIX}_{key}" for key in (
        "physical_episodes.jsonl", "wait_history_episodes.jsonl", "by_scene.csv", "task_pairs.csv", "validation.json")}
    samples, sample_digest = load_samples()
    tables = {arm: {seed: RiskTable(samples, seed, arm == "wait_history") for seed in SEEDS} for arm in ARMS}
    for by_seed in tables.values():
        if any(table.used_scenes != set(SEEDS) - {seed} for seed, table in by_seed.items()):
            raise ValueError("A risk table includes its own evaluation scene or has missing source scenes")
    baseline = jsonl(baseline_file)
    if tuple(row["evaluation_seed"] for row in baseline) != SEEDS:
        raise ValueError("Incorrect LW baseline evaluation scenes")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(shared.RUNTIME))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    require_artifact_targets_absent(tuple(files.values()), group_name="D-Shared wait-risk frozen comparison")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(shared.RUNTIME):
        raise ValueError("Evaluation escaped the frozen D-Shared runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != old_priority["source_config_hash"]:
        raise ValueError("D-Shared config changed")
    config = screen["target_config"](source, "LW", SEEDS)
    contract = screen["identity"](screen["environment_contract"](config))
    if contract != historical["environment_contracts"]["LW"]:
        raise ValueError("LW evaluation contract changed")
    runner = qmix_runner.QMIXEvaluationRunner(screen["target_config"](source, "B", SEEDS), checkpoint,
                                               device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if runner.agent.training or any(p.requires_grad for p in runner.agent.parameters()) or actor != old_priority["actor_sha256"]:
        raise ValueError("Original actor is not frozen or differs from its registered state")
    print("Verified the D-Shared checkpoint and nine reference scenes per fold", flush=True)
    results = {}
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        for arm in ARMS:
            print(f"Starting {arm} comparison arm", flush=True)
            results[arm] = evaluate_arm(runner, config, contract, baseline, qmix_runner,
                                        screen["run_episode"], tables[arm], arm)
    if digest(checkpoint) != old_priority["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor or runner.agent.training:
        raise ValueError("Frozen actor changed")
    physical, history = (results[arm] for arm in ARMS)
    original_pairs, original_scenes = PAIRED.pair_results(baseline, history)
    physical_pairs, physical_scenes = PAIRED.pair_results(baseline, physical)
    history_pairs, history_scenes = PAIRED.pair_results(physical, history)
    rows_by_scene = [{"evaluation_seed": a["evaluation_seed"], "generated": a["generated"],
                      "original_completed": a["baseline_completed"], "physical_completed": b["priority_completed"],
                      "history_completed": a["priority_completed"], "history_minus_physical": c["completed_delta"],
                      "physical_cpu_queue_changes": b["cpu_choices_changed"], "history_cpu_queue_changes": a["cpu_choices_changed"]}
                     for a, b, c in zip(original_scenes, physical_scenes, history_scenes, strict=True)]
    task_pairs = [{**c, "original_location": a["baseline_location"], "original_outcome": a["baseline_outcome"]}
                  for a, c in zip(original_pairs, history_pairs, strict=True)]
    coverage = {}
    for arm, episodes in results.items():
        events = [event for row in episodes for event in row["cpu_priority_events"]]
        coverage[arm] = {"cpu_queue_changed": len(events),
                         "changed_head_served": sum(event["settlement"]["chosen_head_served"] for event in events),
                         "remote_to_local": sum(event["chosen_source"] == event["uav_id"] for event in events),
                         "local_to_remote": sum(event["original_source"] == event["uav_id"] for event in events)}
    proof = {
        "status": "PASS", "training_seed": 42, "source_training_steps": 40_000, "training_updates": 0, "exploration": False,
        "checkpoint_sha256": old_priority["checkpoint_sha256"], "source_config_hash": source.config_hash, "actor_sha256": actor,
        "evaluation_source_sha256": digest(Path(__file__)), "risk_implementation_sha256": digest(Path(diagnosis.__file__)),
        "baseline_raw_sha256": digest(baseline_file), "risk_samples_sha256": sample_digest,
        "evaluation_seeds": SEEDS, "new_control_checks": 2, "new_treatment_episodes": 20, "paired_tasks": len(task_pairs),
        "risk_samples": len(samples), "fit_protocol": "task first known competition from the other nine scenes in each fold",
        "surrogate": "one-slot serve versus wait using the frozen queue frequency and hardware peak deadline strata",
        "candidate_peak_margin_window": [0, MAX_CANDIDATE_MARGIN], "coverage": coverage,
        "original": screen["summarize"](baseline), "physical": screen["summarize"](physical),
        "wait_history": screen["summarize"](history), "prior_local_priority": old_priority["priority"],
        "prior_repeat_guard": old_guard["guard"],
        "physical_vs_original": PAIRED.statistics(physical_scenes, physical_pairs),
        "history_vs_original": PAIRED.statistics(original_scenes, original_pairs),
        "history_vs_physical": PAIRED.statistics(history_scenes, history_pairs),
    }
    payloads = {f"{arm}_episodes.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in results[arm])
                for arm in ARMS}
    payloads.update({"by_scene.csv": PAIRED.csv_text(rows_by_scene), "task_pairs.csv": PAIRED.csv_text(task_pairs)})
    proof["sha256"] = {files[key].name: hashlib.sha256(value.encode()).hexdigest() for key, value in payloads.items()}
    payloads["validation.json"] = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    atomic_write_text_group(tuple((path, payloads[key]) for key, path in files.items()),
                            group_name="D-Shared wait-risk frozen comparison")
    print(payloads["validation.json"], flush=True)


if __name__ == "__main__":
    main()
