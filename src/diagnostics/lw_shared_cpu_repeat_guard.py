"""Protect remote queue heads from repeated last-chance CPU displacements."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import lw_shared_cpu_last_chance as shared


PREFIX = "lw_shared_cpu_repeat_guard_20261127"
LOGS, ROOT, SEEDS = shared.LOGS, shared.ROOT, shared.SEEDS
read, jsonl, digest = shared.read, shared.jsonl, shared.digest


class DisplacementHistory:
    """Remember an override until that queue head actually receives CPU service."""

    def __init__(self):
        self.unserved = set()

    def can_displace(self, task_id):
        if task_id in self.unserved:
            return False
        self.unserved.add(task_id)
        return True

    def observe_service(self, records):
        for row in records:
            if row["service_cycles"] > 0:
                self.unserved.discard(row["task_id"])


def evaluate_guard(runner, config, contract, baseline, qmix_runner, feasibility, run_episode):
    current_environment = None
    native_choose = shared.dual_rule.choose_local

    class GuardEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            nonlocal current_environment
            super().__init__(cfg)
            self.displacements = DisplacementHistory()
            self.blocked = []
            self.pending = []
            current_environment = self

        def step(self, proposals):
            result = super().step(proposals)
            rows = result.info["service"]["cpu"]
            self.displacements.observe_service(rows)
            if self.pending:
                served = {row["executor_uav"]: row["task_id"] for row in rows if row["service_cycles"] > 0}
                for event in self.pending:
                    event["served_protected_head"] = served.get(event["uav_id"]) == event["remote_head_task_id"]
                self.pending.clear()
            return result

    def guard_choice(proposal, mask, scores, support, delta_t, capacity):
        alternative, event = native_choose(proposal, mask, scores, support, delta_t, capacity)
        remote_source = proposal.cpu_queue
        if not isinstance(event, dict) or not isinstance(remote_source, int):
            return alternative, event
        env = current_environment
        obs = env.current_observations[mask.uav_id]
        remote_task = int(obs.private_queues.cpu_by_source.head_task_id[remote_source])
        if remote_task < 0:
            raise ValueError("Legal selected remote queue has no task")
        if env.displacements.can_displace(remote_task):
            return alternative, event
        blocked = {"slot": env.slot, "uav_id": mask.uav_id, "remote_head_task_id": remote_task,
                   "remote_margin_slots": event["remote_margin_slots"]}
        env.blocked.append(blocked)
        env.pending.append(blocked)
        return proposal, "repeat_displacement_protected"

    def capture_episode(*args):
        row = run_episode(*args)
        row["repeat_protection_events"] = current_environment.blocked
        if current_environment.pending:
            raise ValueError("Missing execution result for a protected remote head")
        return row

    with (patch.object(qmix_runner, "U2UMECEnvironment", GuardEnvironment),
          patch.object(shared.dual_rule, "choose_local", new=guard_choice)):
        rows, interventions = shared.evaluate_shared(runner, config, contract, baseline, qmix_runner,
                                                    feasibility, capture_episode)
    for row in rows:
        row["model"] = "d_shared_cpu_repeat_guard"
        row["evaluation_run_id"] = row["evaluation_run_id"].removesuffix(
            "__shared_cpu_last_chance_20261127") + "__shared_cpu_repeat_guard_20261127"
    return rows, interventions


def validate_protection(rows, interventions):
    allowed, protected = Counter(), Counter()
    for row in rows:
        seed = row["evaluation_seed"]
        by_slot = {}
        for event in row["cpu_priority_events"]:
            remote = event["remote_head_task_id"]
            if remote is not None:
                by_slot.setdefault(event["slot"], []).append((False, remote))
                allowed[seed] += 1
        for event in row["repeat_protection_events"]:
            by_slot.setdefault(event["slot"], []).append((True, event["remote_head_task_id"]))
            protected[seed] += 1
        if row["cpu_priority_counts"].get("repeat_displacement_protected", 0) != protected[seed]:
            raise ValueError("Protected decision count differs from the captured events")
        # A protected head must have been displaced at least once in this episode.
        previously_displaced = set()
        for events in (by_slot[slot] for slot in sorted(by_slot)):
            if any(is_protection and tid not in previously_displaced for is_protection, tid in events):
                raise ValueError("A task was protected before its first displacement")
            previously_displaced.update(tid for is_protection, tid in events if not is_protection)
    if sum(allowed.values()) != sum(event["remote_head_task_id"] is not None for event in interventions):
        raise ValueError("Recorded remote interventions do not reconcile across scenes")


def main():
    paired = shared.paired_runner
    run = read(LOGS / "experiment_batches.json")["runs"][paired.RUNS["shared"]]
    checkpoint = ROOT / run["checkpoint"]
    manifest = shared.RUNTIME / "manifest.json"
    historical = read(shared.HISTORICAL)
    baseline_file = LOGS / "lw_task_expiry_diagnostic_20261127_baseline_tasks.jsonl"
    priority_file = LOGS / f"{shared.PREFIX}_episodes.jsonl"
    prior = read(LOGS / f"{shared.PREFIX}_validation.json")
    if ((run["training_seed"], run["steps"], prior["status"], prior["training_updates"]) != (42, 40_000, "PASS", 0)
            or digest(Path(shared.__file__)) != prior["evaluation_source_sha256"]
            or digest(Path(shared.dual_rule.__file__)) != prior["last_chance_rule_sha256"]
            or digest(Path(paired.__file__)) != prior["paired_runner_sha256"]
            or digest(baseline_file) != prior["baseline_raw_sha256"]
            or digest(priority_file) != prior["sha256"][priority_file.name]
            or digest(checkpoint) != prior["checkpoint_sha256"]
            or prior["checkpoint_sha256"] != run["checkpoint_sha256"]
            or digest(manifest) != shared.MANIFEST_SHA256
            or any(digest(shared.RUNTIME / key) != sha for key, sha in read(manifest)["files"].items())):
        raise ValueError("Frozen checkpoint, archived control, or priority implementation changed")
    baseline, priority = jsonl(baseline_file), jsonl(priority_file)
    if any(tuple(row["evaluation_seed"] for row in rows) != SEEDS for rows in (baseline, priority)):
        raise ValueError("Controls must use the same ten LW development scenarios")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(shared.RUNTIME))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.integrated_scheduler import cpu_deadline_feasibility
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    files = {key: LOGS / f"{PREFIX}_{key}" for key in (
        "episodes.jsonl", "by_scene.csv", "task_pairs.csv", "validation.json")}
    require_artifact_targets_absent(tuple(files.values()), group_name="Frozen LW D-Shared repeat guard")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(shared.RUNTIME):
        raise ValueError("Evaluation escaped the archived D-Shared runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != prior["source_config_hash"] or source.config_hash != run["config_hash"]:
        raise ValueError("D-Shared checkpoint configuration changed")
    config = screen["target_config"](source, "LW", SEEDS)
    contract = screen["identity"](screen["environment_contract"](config))
    if contract != historical["environment_contracts"]["LW"] or any(
        row["environment_contract_sha256"] != contract for row in baseline + priority
    ):
        raise ValueError("Archived evaluations use different LW action or environment settings")
    runner = qmix_runner.QMIXEvaluationRunner(screen["target_config"](source, "B", SEEDS), checkpoint,
                                               device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (actor != prior["actor_sha256"] or runner.agent.training or
            any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("Actor differs from the original frozen checkpoint")
    print("Verified the D-Shared checkpoint, both existing controls, and the registered LW scenes", flush=True)
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        guard, interventions = evaluate_guard(runner, config, contract, baseline, qmix_runner,
                                              cpu_deadline_feasibility, screen["run_episode"])
    if digest(checkpoint) != prior["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor or runner.agent.training:
        raise ValueError("Frozen D-Shared actor changed")
    validate_protection(guard, interventions)
    for original, previous, current in zip(baseline, priority, guard, strict=True):
        for key in ("external_trace_sha256", "arrival_trace_sha256", "environment_contract_sha256"):
            if len({original[key], previous[key], current[key]}) != 1:
                raise ValueError("The three arms have different exogenous inputs")
        if bool(current["repeat_protection_events"]) != (previous["action_trace_sha256"] != current["action_trace_sha256"]):
            raise ValueError("Protection recording differs from the treatment trace")
    control_pairs, control_scenes = paired.pair_results(baseline, guard)
    priority_pairs, priority_scenes = paired.pair_results(priority, guard)
    action_protections = [(row["evaluation_seed"], event) for row in guard for event in row["repeat_protection_events"]]
    rows_by_scene = [{
        "evaluation_seed": a["evaluation_seed"], "generated": a["generated"],
        "original_completed": a["baseline_completed"], "priority_completed": b["baseline_completed"],
        "guard_completed": a["priority_completed"],
        "guard_vs_original": a["completed_delta"], "guard_vs_priority": b["completed_delta"],
        "cpu_choices_displaced": a["cpu_choices_changed"],
        "repeat_displacements_blocked": len(row["repeat_protection_events"]),
        "blocked_head_received_service": sum(e["served_protected_head"] for e in row["repeat_protection_events"]),
        "original_remote_expired": a["baseline_remote_expired"], "priority_remote_expired": b["baseline_remote_expired"],
        "guard_remote_expired": a["priority_remote_expired"],
    } for a, b, row in zip(control_scenes, priority_scenes, guard, strict=True)]
    task_pairs = [{**left, "unguarded_destination": right["baseline_destination"],
                   "unguarded_location": right["baseline_location"], "unguarded_outcome": right["baseline_outcome"]}
                  for left, right in zip(control_pairs, priority_pairs, strict=True)]
    proof = {
        "status": "PASS", "training_seed": 42, "source_training_steps": 40_000,
        "checkpoint_sha256": prior["checkpoint_sha256"], "actor_sha256": actor,
        "source_config_hash": source.config_hash, "evaluation_source_sha256": digest(Path(__file__)),
        "rule_source_sha256": prior["last_chance_rule_sha256"], "paired_runner_sha256": prior["paired_runner_sha256"],
        "baseline_raw_sha256": digest(baseline_file), "unguarded_raw_sha256": digest(priority_file),
        "evaluation_seeds": SEEDS, "new_control_episodes": 1, "new_treatment_episodes": len(guard),
        "reused_control_episodes": 20, "paired_tasks": len(task_pairs), "training_updates": 0, "exploration": False,
        "coverage": {"cpu_displacements": len(interventions), "repeat_displacements_blocked": len(action_protections),
                     "unique_protected_remote_heads": len({(seed, event["remote_head_task_id"]) for seed, event in action_protections}),
                     "blocked_head_received_service": sum(e["served_protected_head"] for _, e in action_protections)},
        "original": screen["summarize"](baseline), "unguarded": screen["summarize"](priority),
        "guard": screen["summarize"](guard),
        "unguarded_vs_original": {k: prior[k] for k in ("completed_delta", "completion_rate_delta_pp",
                                                       "paired_interval_95_pp", "scene_win_tie_loss", "location_and_outcome_counts")},
        "guard_vs_original": paired.statistics(control_scenes, control_pairs),
        "guard_vs_unguarded": paired.statistics(priority_scenes, priority_pairs),
    }
    payloads = {"episodes.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in guard),
                "by_scene.csv": paired.csv_text(rows_by_scene), "task_pairs.csv": paired.csv_text(task_pairs)}
    proof["sha256"] = {files[key].name: hashlib.sha256(value.encode()).hexdigest() for key, value in payloads.items()}
    payloads["validation.json"] = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    atomic_write_text_group(tuple((path, payloads[key]) for key, path in files.items()),
                            group_name="Frozen LW D-Shared repeat guard")
    print(payloads["validation.json"], flush=True)


if __name__ == "__main__":
    main()
