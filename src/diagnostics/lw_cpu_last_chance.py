"""Frozen CPU queue priority based on the local head's last feasible service slot."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import lw_cpu_local_priority as previous


PREFIX = "lw_cpu_last_chance_20261127"


def choose_local(proposal, mask, scores, support, delta_t, capacity):
    """Prefer a last-chance local head when the alternative can wait."""
    local = mask.uav_id
    if proposal.cpu_queue == local:
        return proposal, None
    li = mask.cpu_queue_domain.index(local)
    if not mask.cpu_queue_mask[li]:
        return proposal, None
    frequencies = tuple(level for level in mask.cpu_frequency_domain if level > 0)
    start = 1 + (li - 1) * len(frequencies)
    local_atoms = [(scores[i], level) for i, level in enumerate(frequencies, start) if support[i]]
    if not local_atoms:
        return proposal, None
    _, frequency = max(local_atoms, key=lambda atom: atom[0])
    cycles, slack, fmax = mask.cpu_deadline_context[li - 1]
    required, local_margin = capacity(cycles, slack, frequency * fmax, delta_t)
    if local_margin != 0:
        return proposal, "local_already_late" if local_margin < 0 else "local_can_wait"
    remote_margin = None
    if proposal.cpu_queue != mask.cpu_idle_action:
        qi = mask.cpu_queue_domain.index(proposal.cpu_queue)
        cycles, remote_slots, fmax = mask.cpu_deadline_context[qi - 1]
        _, remote_margin = capacity(cycles, remote_slots, proposal.cpu_frequency * fmax, delta_t)
        if remote_margin < 1:
            return proposal, "remote_cannot_wait"
    actual = replace(proposal, cpu_queue=local, cpu_frequency=frequency)
    if not mask.is_legal(actual):
        raise ValueError("Queue priority selected an illegal proposal")
    return actual, {"uav_id": local, "original_queue": proposal.cpu_queue,
                    "original_frequency": proposal.cpu_frequency, "local_frequency": frequency,
                    "remaining_slots": slack, "local_required_slots": required,
                    "local_margin_slots": local_margin, "remote_margin_slots": remote_margin}


def task_outcomes(paired, rows):
    paired_by_id = {(p["evaluation_seed"], p["task_id"]): p for p in paired}
    changed_outcomes = Counter()
    head_transitions = {}
    for pair in paired:
        if pair["baseline_outcome"] != pair["priority_outcome"]:
            changed_outcomes[f"{pair['baseline_outcome']}_to_{pair['priority_outcome']}"] += 1
    for field in ("local_head_task_id", "remote_head_task_id"):
        keys = {(row["evaluation_seed"], event[field]) for row in rows for event in row["cpu_priority_events"]
                if event[field] is not None}
        transitions = Counter()
        for key in keys:
            pair = paired_by_id[key]
            transitions[f"{pair['baseline_outcome']}_to_{pair['priority_outcome']}"] += 1
        head_transitions[field] = {"unique_tasks": len(keys), "outcomes": dict(transitions)}
    return {"paired_outcome_changes": dict(changed_outcomes), "head_transitions": head_transitions}


def main():
    root, logs = previous.ROOT, previous.LOGS
    read, digest, jsonl = previous.read, previous.digest, previous.jsonl
    run = read(logs / "experiment_batches.json")["runs"][previous.RUNS["dual"]]
    runtime = root / run["frozen_runtime"]
    checkpoint = root / run["checkpoint"]
    source_proof = read(previous.LW / "dual_gru_evaluation_validation.json")
    previous_proof = read(previous.target_file("validation.json"))
    reference_file = previous.LW / "dual_gru_evaluation.jsonl"
    source_hashes = read(root / run["preflight"])["runtime_source_hashes"]
    baseline = jsonl(reference_file)
    if ((run["training_seed"], run["steps"], source_proof["network_updates"]) != (42, 40_000, 0)
            or source_proof["status"] != "PASS" or source_proof["exploration"]
            or previous_proof["status"] != "PASS" or previous_proof["training_updates"]
            or tuple(row["evaluation_seed"] for row in baseline) != previous.SEEDS
            or previous_proof["evaluation_source_sha256"] != digest(Path(previous.__file__))
            or previous_proof["baseline_raw_sha256"] != source_proof["raw_sha256"]
            or digest(reference_file) != source_proof["raw_sha256"]
            or digest(checkpoint) != run["checkpoint_sha256"]
            or run["checkpoint_sha256"] != source_proof["checkpoint_sha256"]
            or any(digest(runtime / path) != sha for path, sha in source_hashes.items())):
        raise ValueError("Prior LW checkpoint, source, or frozen evaluation differs from its registration")
    screen = runpy.run_path(str(root / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.evaluation.cfc_qmix_lw_report import evaluation_target
    from src.models.integrated_scheduler import cpu_deadline_feasibility
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    files = {key: logs / f"{PREFIX}_{key}" for key in ("episodes.jsonl", "by_scene.csv", "task_pairs.csv", "validation.json")}
    require_artifact_targets_absent(tuple(files.values()), group_name="Frozen LW CPU last chance")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Runner resolved outside the registered frozen runtime")
    torch.set_num_threads(1)
    source = load_run_config(root / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != source_proof["source_config_hash"]:
        raise ValueError("Checkpoint configuration changed")
    config = evaluation_target(source, "LW", previous.SEEDS)
    contract = screen["identity"](screen["environment_contract"](config))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if runner.agent.training or any(p.requires_grad for p in runner.agent.parameters()) or actor != source_proof["actor_sha256"]:
        raise ValueError("Frozen actor differs from the registered weights")
    print("Verified LW seed42 40k, original task traces, and independent output paths", flush=True)
    observed, pending_events = [], []
    observer = previous.task_observer(qmix_runner.U2UMECEnvironment, observed)

    class ServiceObserver(observer):
        def step(self, proposals):
            result = super().step(proposals)
            if pending_events:
                by_uav = {rec["executor_uav"]: rec for rec in result.info["service"]["cpu"]}
                for event in pending_events:
                    rec = by_uav.get(event["uav_id"])
                    event["actual_service"].update(
                        served_task_id=rec["task_id"] if rec and rec["service_cycles"] > 0 else None,
                        executed_frequency_hz=rec["executed_frequency_hz"] if rec else 0.0,
                        service_cycles=rec["service_cycles"] if rec else 0.0,
                    )
                pending_events.clear()
            return result

    def record_choice(proposal, mask, scores, support, delta_t, capacity):
        choice, event = choose_local(proposal, mask, scores, support, delta_t, capacity)
        if isinstance(event, dict):
            env, = observed
            obs = env.current_observations[mask.uav_id]
            heads = obs.private_queues.cpu_by_source.head_task_id
            remote = proposal.cpu_queue
            event["local_head_task_id"] = int(heads[mask.uav_id])
            event["remote_head_task_id"] = int(heads[remote]) if isinstance(remote, int) else None
            # The paired runner copies the event envelope before the environment steps.
            event["actual_service"] = {}
            pending_events.append(event)
        return choice, event

    with (patch.object(qmix_runner, "U2UMECEnvironment", ServiceObserver),
          patch.object(previous, "prioritize", new=record_choice),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        treated = previous.evaluate(runner, screen["run_episode"], config, contract, baseline,
                                    cpu_deadline_feasibility, observed)
    if (pending_events or digest(checkpoint) != run["checkpoint_sha256"] or runner.agent.training or
            state_digest(runner.agent.state_dict()) != actor):
        raise ValueError("Incomplete service telemetry or altered frozen actor")
    for row in treated:
        row["model"] = "dual_gru_cpu_last_chance"
        row["evaluation_run_id"] = row["evaluation_run_id"].removesuffix("__cpu_local_priority_20261127") + "__cpu_last_chance_20261127"
    paired, scenes = previous.pair_results(baseline, treated)
    events = [event for row in treated for event in row["cpu_priority_events"]]
    coverage = Counter()
    for row in treated:
        coverage.update(row["cpu_priority_counts"])
    if coverage["changed"] != len(events) or any(not event["actual_service"] for event in events):
        raise ValueError("Intervention count or CPU service recording is incomplete")
    proof = {
        "status": "PASS", "training_seed": 42, "source_training_steps": 40_000,
        "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": actor,
        "source_config_hash": source.config_hash, "baseline_raw_sha256": source_proof["raw_sha256"],
        "evaluation_source_sha256": digest(Path(__file__)), "paired_runner_sha256": digest(Path(previous.__file__)),
        "evaluation_seeds": previous.SEEDS, "new_control_episodes": 1, "reused_control_episodes": len(baseline),
        "new_treatment_episodes": len(treated), "paired_tasks": len(paired), "training_updates": 0, "exploration": False,
        "rule": "legal local head at zero service margin; displace only idle or a legal remote head with at least one slot of margin",
        "rate_basis": "original within-queue legal frequency preference, uninterrupted service estimate",
        "bootstrap_seed": previous.BOOTSTRAP_SEED, "bootstrap_samples": previous.BOOTSTRAP_SAMPLES,
        "cpu_priority_counts": dict(coverage), "changed_from": dict(Counter(
            "idle" if event["remote_head_task_id"] is None else "remote" for event in events)),
        "changed_before_last_three_slots": sum(event["remaining_slots"] > 3 for event in events),
        "changed_with_local_head_served": sum(event["actual_service"]["served_task_id"] == event["local_head_task_id"]
                                             for event in events),
        "baseline": screen["summarize"](baseline), "priority": screen["summarize"](treated),
        **previous.statistics(scenes, paired), **task_outcomes(paired, treated),
    }
    payloads = {"episodes.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in treated),
                "by_scene.csv": previous.csv_text(scenes), "task_pairs.csv": previous.csv_text(paired)}
    proof["sha256"] = {files[key].name: hashlib.sha256(data.encode()).hexdigest() for key, data in payloads.items()}
    payloads["validation.json"] = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    atomic_write_text_group(tuple((path, payloads[key]) for key, path in files.items()), group_name="Frozen LW CPU last chance")
    print(payloads["validation.json"], flush=True)


if __name__ == "__main__":
    main()
