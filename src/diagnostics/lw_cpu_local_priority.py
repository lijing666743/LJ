"""Paired frozen LW evaluation with a bounded local CPU queue score bonus."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from b_lw_dual_gru_cross import BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES
from lw_compute_service_diagnostic import LOGS, LW, ROOT, RUNS, SEEDS, csv_text, digest, jsonl, read
from lw_task_expiry_diagnostic import INITIAL_TASK_FIELDS, REPRODUCED


PREFIX = "lw_cpu_local_priority_20261127"
LAST_SLOTS = 3
BONUS_FRACTION = 0.05


def target_file(suffix):
    return LOGS / f"{PREFIX}_{suffix}"


def prioritize(proposal, mask, scores, support, delta_t, capacity):
    """Shift the local queue score without altering its frequency ordering."""
    local = mask.uav_id
    if proposal.cpu_queue == local:
        return proposal, None
    li = mask.cpu_queue_domain.index(local)
    cycles, slack, fmax = mask.cpu_deadline_context[li - 1]
    if not mask.cpu_queue_mask[li] or not 1 <= slack <= LAST_SLOTS:
        return proposal, None
    frequencies = tuple(level for level in mask.cpu_frequency_domain if level > 0)
    start = 1 + (li - 1) * len(frequencies)
    local_scores = [(scores[i], level) for i, level in enumerate(frequencies, start) if support[i]]
    if not local_scores:
        return proposal, None
    local_score, level = max(local_scores, key=lambda atom: atom[0])
    _, slack_after_service = capacity(cycles, slack, level * fmax, delta_t)
    if slack_after_service < 0:
        return proposal, "capacity_screened"
    valid_scores = [score for score, legal in zip(scores, support, strict=True) if legal]
    best = max(valid_scores)
    # An exact score tie keeps the original proposal when the bonus is zero.
    bonus = BONUS_FRACTION * (best - min(valid_scores))
    gap = best - local_score
    if gap >= bonus:
        return proposal, "outside_bonus"
    actual = replace(proposal, cpu_queue=local, cpu_frequency=level)
    if not mask.is_legal(actual):
        raise ValueError("Local CPU bonus selected an action outside the source masks")
    return actual, {"uav_id": local, "original_queue": proposal.cpu_queue,
                    "original_frequency": proposal.cpu_frequency, "local_frequency": level,
                    "remaining_slots": slack, "score_gap": gap, "score_bonus": bonus}


def task_observer(native_environment, observed):
    """Collect the same terminal task and last-three-slot fields as the baseline."""
    class ObservedEnvironment(native_environment):
        def __init__(self, config):
            super().__init__(config)
            self.near_ids = set()
            observed.append(self)

        def step(self, proposals):
            self.near_ids.update(task.task_id for task in self.lifecycle.active_tasks()
                                 if 1 <= task.deadline_slot - self.slot + 1 <= LAST_SLOTS)
            return super().step(proposals)

        def terminal_tasks(self):
            rows = []
            for tid, task in sorted(self.lifecycle.tasks.items()):
                rows.append({**task.snapshot(), "active_in_last_three_slots": tid in self.near_ids})
            return rows

    return ObservedEnvironment


def evaluate(runner, run_episode, config, contract, references, feasibility, observed):
    native = runner.agent.actions
    events, counts = [], Counter()
    current_slot = 0

    def actions(batch, hidden, contracts):
        nonlocal current_slot
        output = native(batch, hidden, contracts)
        scores = output.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = output.credit_values["cpu_support"][0, 0].tolist()
        original = output.proposals[0][0]
        modified = []
        for p, mask, q, valid in zip(original, contracts[0][0], scores, support, strict=True):
            choice, event = prioritize(p, mask, q, valid, config.environment.slot_duration_s, feasibility)
            modified.append(choice)
            if isinstance(event, dict):
                events.append({"slot": current_slot, **event})
                counts["changed"] += 1
            elif event is not None:
                counts[event] += 1
        current_slot += 1
        return replace(output, proposals=((tuple(modified),),))

    control = run_episode(runner, config, "dual_gru", "LW", SEEDS[0], contract)
    environment, = observed
    control["tasks"] = environment.terminal_tasks()
    if any(control[field] != references[0][field] for field in (*REPRODUCED, "tasks")):
        raise ValueError("Control replay did not reproduce the original episode")
    print(f"{SEEDS[0]} control matches the archived trajectory and tasks", flush=True)
    rows = []
    with patch.object(runner.agent, "actions", new=actions):
        for seed, baseline in zip(SEEDS, references, strict=True):
            current_slot = 0
            observed.clear()
            events.clear()
            counts.clear()
            row = run_episode(runner, config, "dual_gru_local_cpu_priority", "LW", seed, contract)
            environment, = observed
            row["tasks"] = environment.terminal_tasks()
            row["evaluation_run_id"] += "__cpu_local_priority_20261127"
            if current_slot != 500:
                raise ValueError("Missing CPU decisions")
            for field in ("external_trace_sha256", "arrival_trace_sha256", "environment_contract_sha256"):
                if row[field] != baseline[field]:
                    raise ValueError(f"Unpaired exogenous input at {seed}: {field}")
            if (row["action_trace_sha256"] != baseline["action_trace_sha256"]) != bool(events):
                raise ValueError(f"Intervention action trace does not agree with its events at {seed}")
            row["cpu_priority_events"] = list(events)
            row["cpu_priority_counts"] = dict(counts)
            rows.append(row)
            print(f"{seed} treated {row['metrics']['completed']}/{row['metrics']['generated']} on time, "
                  f"baseline {baseline['metrics']['completed']}, changed {len(events)} CPU choices", flush=True)
    return rows


def pair_results(baseline, treatment):
    paired, by_scene = [], []
    for a, b in zip(baseline, treatment, strict=True):
        base = {t["task_id"]: t for t in a["tasks"]}
        treated = {t["task_id"]: t for t in b["tasks"]}
        if (base.keys() != treated.keys() or len(base) != a["metrics"]["generated"]
                or len(treated) != b["metrics"]["generated"]):
            raise ValueError("Evaluation task IDs differ")
        scene = {"evaluation_seed": a["evaluation_seed"], "generated": len(base),
                 "cpu_choices_changed": len(b["cpu_priority_events"])}
        scene_tasks = []
        for tid in sorted(base):
            before, after = base[tid], treated[tid]
            identity = {key: before[key] for key in INITIAL_TASK_FIELDS}
            if identity != {key: after[key] for key in INITIAL_TASK_FIELDS}:
                raise ValueError(f"Task attributes differ for {a['evaluation_seed']}/{tid}")
            record = {"evaluation_seed": a["evaluation_seed"], **identity}
            for arm, task in (("baseline", before), ("priority", after)):
                destination = task["destination"]
                location = ("unbound" if destination is None else
                            "local" if destination == task["source_uav"] else "remote")
                record.update({f"{arm}_destination": destination, f"{arm}_location": location,
                               f"{arm}_outcome": task["outcome"]})
            scene_tasks.append(record)
        for arm, row in (("baseline", a), ("priority", b)):
            for metric, outcome in (("completed", "done"), ("expired", "expired"), ("truncated", "truncated")):
                by_location = Counter(r[f"{arm}_location"] for r in scene_tasks if r[f"{arm}_outcome"] == outcome)
                if sum(by_location.values()) != row["metrics"][metric]:
                    raise ValueError("Task outcomes differ from the canonical episode metrics")
                scene[f"{arm}_{metric}"] = row["metrics"][metric]
                for location in ("local", "remote", "unbound"):
                    scene[f"{arm}_{location}_{metric}"] = by_location[location]
        scene["completed_delta"] = scene["priority_completed"] - scene["baseline_completed"]
        paired.extend(scene_tasks)
        by_scene.append(scene)
    return paired, by_scene


def statistics(by_scene, paired):
    import numpy as np

    delta = np.array([r["completed_delta"] for r in by_scene])
    tasks = np.array([r["generated"] for r in by_scene])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(delta), size=(BOOTSTRAP_SAMPLES, len(delta)))
    samples = delta[draws].sum(axis=1) / tasks[draws].sum(axis=1) * 100
    groups = {}
    for r in paired:
        budget = r["deadline_budget_slots"]
        group = "1_to_20" if budget <= 20 else "21_to_50" if budget <= 50 else "51_plus"
        count = groups.setdefault(group, Counter())
        count["generated"] += 1
        for arm in ("baseline", "priority"):
            count[f"{arm}_completed"] += r[f"{arm}_outcome"] == "done"
    return {"completed_delta": int(delta.sum()), "completion_rate_delta_pp": float(delta.sum() / tasks.sum() * 100),
            "paired_interval_95_pp": np.quantile(samples, [0.025, 0.975]).tolist(),
            "scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "task_deadline_groups": groups,
            "location_and_outcome_counts": {field: sum(r[field] for r in by_scene)
                                            for field in by_scene[0] if field.startswith(("baseline_", "priority_"))}}


def main():
    run = read(LOGS / "experiment_batches.json")["runs"][RUNS["dual"]]
    runtime = ROOT / run["frozen_runtime"]
    reference_file = LW / "dual_gru_evaluation.jsonl"
    reference_proof = read(LW / "dual_gru_evaluation_validation.json")
    preflight = read(ROOT / run["preflight"])
    hashes = preflight["runtime_source_hashes"]
    checkpoint = ROOT / run["checkpoint"]
    previous_trace = LOGS / "lw_compute_service_diagnostic_20261127_dual_trace.jsonl"
    trace_proof = read(LOGS / "lw_compute_service_diagnostic_20261127_dual_trace_validation.json")
    if ((run["training_seed"], run["steps"], reference_proof["network_updates"]) != (42, 40_000, 0)
            or reference_proof["status"] != "PASS" or reference_proof["exploration"]
            or reference_proof["checkpoint_sha256"] != run["checkpoint_sha256"]
            or reference_proof["actor_sha256"] != trace_proof["actor_sha256"]
            or digest(reference_file) != reference_proof["raw_sha256"]
            or digest(previous_trace) != trace_proof["raw_sha256"]
            or digest(checkpoint) != run["checkpoint_sha256"]
            or any(digest(runtime / path) != recorded for path, recorded in hashes.items())):
        raise ValueError("The source, checkpoint, or frozen evaluation has changed")
    references = jsonl(reference_file)
    if (tuple(row["evaluation_seed"] for row in references) != SEEDS or
            any((a["evaluation_seed"], a["action_trace_sha256"]) != (b["scene_seed"], b["action_trace_sha256"])
                for a, b in zip(references, jsonl(previous_trace), strict=True))):
        raise ValueError("Archived baseline did not match the prior CPU traces")

    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.evaluation.cfc_qmix_lw_report import evaluation_target
    from src.models.integrated_scheduler import cpu_deadline_feasibility
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    files = {key: target_file(key) for key in ("episodes.jsonl", "by_scene.csv", "task_pairs.csv", "validation.json")}
    require_artifact_targets_absent(tuple(files.values()), group_name="Frozen LW CPU local priority")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Runner resolved outside the registered frozen runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != reference_proof["source_config_hash"]:
        raise ValueError("Checkpoint configuration changed")
    config = evaluation_target(source, "LW", SEEDS)
    contract = screen["identity"](screen["environment_contract"](config))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if runner.agent.training or any(p.requires_grad for p in runner.agent.parameters()) or actor != reference_proof["actor_sha256"]:
        raise ValueError("Actor differs from archived frozen parameters")
    print("Verified LW seed42 40k, ten archived scenarios, and four absent output paths", flush=True)
    observed = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", task_observer(qmix_runner.U2UMECEnvironment, observed)),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        treatment = evaluate(runner, screen["run_episode"], config, contract, references, cpu_deadline_feasibility, observed)
    if digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor:
        raise ValueError("Frozen checkpoint or actor changed")
    paired, scene = pair_results(references, treatment)
    summary = {"status": "PASS", "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": actor,
               "evaluation_source_sha256": digest(Path(__file__)),
               "source_config_hash": source.config_hash, "baseline_raw_sha256": reference_proof["raw_sha256"],
               "training_seed": run["training_seed"], "source_training_steps": run["steps"],
               "evaluation_seeds": SEEDS, "new_control_episodes": 1, "reused_control_episodes": len(references),
               "new_treatment_episodes": len(treatment), "paired_tasks": len(paired),
               "training_updates": 0, "exploration": False, "last_slots": LAST_SLOTS,
               "legal_cpu_q_span_bonus_fraction": BONUS_FRACTION,
               "capacity_screen": "original best legal positive local frequency with uninterrupted service",
               "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES,
               "baseline": screen["summarize"](references), "priority": screen["summarize"](treatment),
               "changed_from": dict(Counter("idle" if e["original_queue"] == "idle" else "remote"
                                            for row in treatment for e in row["cpu_priority_events"])),
               "cpu_priority_counts": {key: sum(row["cpu_priority_counts"].get(key, 0) for row in treatment)
                                       for key in ("changed", "outside_bonus", "capacity_screened")},
               **statistics(scene, paired)}
    payloads = {"episodes.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in treatment),
                "by_scene.csv": csv_text(scene), "task_pairs.csv": csv_text(paired)}
    summary["sha256"] = {files[key].name: hashlib.sha256(content.encode()).hexdigest()
                         for key, content in payloads.items()}
    payloads["validation.json"] = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    atomic_write_text_group(tuple((path, payloads[key]) for key, path in files.items()),
                            group_name="Frozen LW CPU local priority")
    print(payloads["validation.json"], flush=True)


if __name__ == "__main__":
    main()
