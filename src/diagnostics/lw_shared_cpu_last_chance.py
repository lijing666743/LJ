"""Apply the validated CPU last-chance rule to frozen D-Shared on LW."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import lw_cpu_last_chance as dual_rule
import lw_cpu_local_priority as paired_runner
from lw_task_expiry_diagnostic import HISTORICAL, INITIAL_TASK_FIELDS, MANIFEST_SHA256, RUNTIME


PREFIX = "lw_shared_cpu_last_chance_20261127"
LOGS = paired_runner.LOGS
ROOT = paired_runner.ROOT
SEEDS = paired_runner.SEEDS
read, jsonl, digest = paired_runner.read, paired_runner.jsonl, paired_runner.digest


def architecture_contrasts(shared_base, shared_priority, dual_base, dual_priority):
    import numpy as np

    completed, sizes = [], []
    scene_rows = []
    for sb, sp, db, dp in zip(shared_base, shared_priority, dual_base, dual_priority, strict=True):
        for field in ("evaluation_seed", "external_trace_sha256", "arrival_trace_sha256"):
            if len({row[field] for row in (sb, sp, db, dp)}) != 1:
                raise ValueError(f"Architecture comparison has an unmatched scenario: {field}")
        metrics = [row["metrics"] for row in (sb, sp, db, dp)]
        counts = [m["completed"] for m in metrics]
        generated = {m["generated"] for m in metrics}
        if len(generated) != 1:
            raise ValueError("Architecture comparison has different task counts")
        n = generated.pop()
        completed.append(counts)
        sizes.append(n)
        scene_rows.append({"evaluation_seed": sb["evaluation_seed"], "generated": n,
                           "shared_original": counts[0], "shared_priority": counts[1],
                           "dual_original": counts[2], "dual_priority": counts[3],
                           "shared_gain": counts[1] - counts[0], "dual_gain": counts[3] - counts[2]})
    sb, sp, db, dp = np.array(completed).T
    n = np.array(sizes)
    draws = np.random.default_rng(paired_runner.BOOTSTRAP_SEED).integers(
        len(n), size=(paired_runner.BOOTSTRAP_SAMPLES, len(n)))
    sizes_sampled = n[draws].sum(axis=1)
    contrasts = {}
    for key, delta in (("dual_minus_shared_original", db - sb), ("dual_minus_shared_priority", dp - sp),
                       ("dual_minus_shared_gain", (dp - db) - (sp - sb))):
        values = delta[draws].sum(axis=1) * 100 / sizes_sampled
        contrasts[key] = {"completed_delta": int(delta.sum()), "delta_pp": float(delta.sum() * 100 / n.sum()),
                          "paired_interval_95_pp": np.quantile(values, [0.025, 0.975]).tolist(),
                          "scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]}
    return scene_rows, contrasts


def evaluate_shared(runner, config, contract, baseline, qmix_runner, feasibility, run_episode):
    observed, pending = [], []

    class ServiceObserver(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            observed.append(self)

        def step(self, proposals):
            result = super().step(proposals)
            if pending:
                services = {row["executor_uav"]: row for row in result.info["service"]["cpu"]}
                for event in pending:
                    row = services.get(event["uav_id"])
                    event["actual_service"]["served_task_id"] = row["task_id"] if row and row["service_cycles"] > 0 else None
                    event["actual_service"]["service_cycles"] = row["service_cycles"] if row else 0.0
                    event["actual_service"]["executed_frequency_hz"] = row["executed_frequency_hz"] if row else 0.0
                pending.clear()
            return result

        def terminal_tasks(self):
            return [task.snapshot() for _, task in sorted(self.lifecycle.tasks.items())]

    def record_choice(proposal, mask, scores, support, delta_t, capacity):
        choice, event = dual_rule.choose_local(proposal, mask, scores, support, delta_t, capacity)
        if isinstance(event, dict):
            env, = observed
            heads = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
            source = proposal.cpu_queue
            event.update(local_head_task_id=int(heads[mask.uav_id]),
                         remote_head_task_id=int(heads[source]) if isinstance(source, int) else None,
                         actual_service={})
            pending.append(event)
        return choice, event

    with (patch.object(qmix_runner, "U2UMECEnvironment", ServiceObserver),
          patch.object(paired_runner, "prioritize", new=record_choice)):
        treated = paired_runner.evaluate(runner, run_episode, config, contract, baseline, feasibility, observed)
    events = [event for row in treated for event in row["cpu_priority_events"]]
    if pending or any(not event["actual_service"] for event in events):
        raise ValueError("Incomplete CPU service trace")
    for row in treated:
        row["model"] = "d_shared_cpu_last_chance"
        row["evaluation_run_id"] = row["evaluation_run_id"].removesuffix("__cpu_local_priority_20261127") + "__shared_cpu_last_chance_20261127"
    return treated, events


def main():
    runs = read(LOGS / "experiment_batches.json")["runs"]
    run = runs[paired_runner.RUNS["shared"]]
    checkpoint = ROOT / run["checkpoint"]
    source_proof = read(HISTORICAL)
    reference = LOGS / "lw_task_expiry_diagnostic_20261127_baseline_tasks.jsonl"
    reference_proof = read(LOGS / "lw_task_expiry_diagnostic_20261127_queue_validation.json")
    manifest = RUNTIME / "manifest.json"
    base_dual_file = paired_runner.LW / "dual_gru_evaluation.jsonl"
    prior = read(LOGS / f"{dual_rule.PREFIX}_validation.json")
    treated_dual_file = LOGS / f"{dual_rule.PREFIX}_episodes.jsonl"
    dual_runtime = ROOT / runs[paired_runner.RUNS["dual"]]["frozen_runtime"]
    scheduler = "src/models/integrated_scheduler.py"
    if ((run["training_seed"], run["steps"], prior["status"], prior["training_updates"]) != (42, 40_000, "PASS", 0)
            or digest(reference) != reference_proof["replay_raw_sha256"]
            or digest(base_dual_file) != prior["baseline_raw_sha256"]
            or digest(treated_dual_file) != prior["sha256"][treated_dual_file.name]
            or digest(Path(dual_rule.__file__)) != prior["evaluation_source_sha256"]
            or digest(Path(paired_runner.__file__)) != prior["paired_runner_sha256"]
            or digest(RUNTIME / scheduler) != digest(dual_runtime / scheduler)
            or digest(checkpoint) != run["checkpoint_sha256"]
            or run["checkpoint_sha256"] != source_proof["checkpoint_sha256"]
            or digest(manifest) != MANIFEST_SHA256
            or any(digest(RUNTIME / key) != sha for key, sha in read(manifest)["files"].items())):
        raise ValueError("Frozen inputs or the shared CPU rule differ from their accepted registrations")
    baseline, dual_base, dual_priority = map(jsonl, (reference, base_dual_file, treated_dual_file))
    for rows in (baseline, dual_base, dual_priority):
        if tuple(row["evaluation_seed"] for row in rows) != SEEDS:
            raise ValueError("Incorrect LW scene identity or order")
    for s, d in zip(baseline, dual_base, strict=True):
        for left, right in zip(s["tasks"], d["tasks"], strict=True):
            if any(left[field] != right[field] for field in INITIAL_TASK_FIELDS):
                raise ValueError("Shared and dual models have different exogenous tasks")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(RUNTIME))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.integrated_scheduler import cpu_deadline_feasibility
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    files = {key: LOGS / f"{PREFIX}_{key}" for key in (
        "episodes.jsonl", "by_scene.csv", "task_pairs.csv", "architecture_by_scene.csv", "validation.json")}
    require_artifact_targets_absent(tuple(files.values()), group_name="Frozen LW D-Shared CPU last chance")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(RUNTIME):
        raise ValueError("Evaluation escaped the archived D-Shared source runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != source_proof["source_config_hash"]:
        raise ValueError("D-Shared configuration differs from the original B checkpoint")
    config = screen["target_config"](source, "LW", SEEDS)
    environment = screen["environment_contract"](config)
    contract = screen["identity"](environment)
    if contract != source_proof["environment_contracts"]["LW"]:
        raise ValueError("LW environment differs from the archived D-Shared evaluation")
    environment["environment"]["shadowing_correlation_distance_m"] = float(
        environment["environment"]["shadowing_correlation_distance_m"])
    if any(row["environment_contract_sha256"] != screen["identity"](environment) for row in dual_base + dual_priority):
        raise ValueError("D-Shared and dual GRU evaluation contracts differ beyond numeric serialization")
    runner = qmix_runner.QMIXEvaluationRunner(screen["target_config"](source, "B", SEEDS), checkpoint,
                                               device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if runner.agent.training or any(p.requires_grad for p in runner.agent.parameters()) or actor != source_proof["agent_state_sha256"]:
        raise ValueError("D-Shared frozen actor does not match the original weights")
    print("Verified B-trained D-Shared seed42 40k and the same CPU rule and LW scenes", flush=True)
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        treated, events = evaluate_shared(runner, config, contract, baseline, qmix_runner,
                                          cpu_deadline_feasibility, screen["run_episode"])
    if digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor or runner.agent.training:
        raise ValueError("Frozen D-Shared actor changed")
    pairs, scenes = paired_runner.pair_results(baseline, treated)
    cross_scenes, contrasts = architecture_contrasts(baseline, treated, dual_base, dual_priority)
    coverage = Counter()
    for row in treated:
        coverage.update(row["cpu_priority_counts"])
    if coverage["changed"] != len(events):
        raise ValueError("CPU decision change counts do not reconcile")
    proof = {
        "status": "PASS", "model": "B-trained D-Shared evaluated in LW",
        "training_seed": 42, "source_training_steps": 40_000, "training_updates": 0, "exploration": False,
        "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": actor, "source_config_hash": source.config_hash,
        "evaluation_source_sha256": digest(Path(__file__)), "last_chance_rule_sha256": digest(Path(dual_rule.__file__)),
        "paired_runner_sha256": digest(Path(paired_runner.__file__)), "baseline_raw_sha256": digest(reference),
        "dual_priority_raw_sha256": digest(treated_dual_file), "evaluation_seeds": SEEDS,
        "new_control_episodes": 1, "new_treatment_episodes": len(treated), "paired_tasks": len(pairs),
        "rule": prior["rule"], "rate_basis": prior["rate_basis"],
        "bootstrap_seed": paired_runner.BOOTSTRAP_SEED, "bootstrap_samples": paired_runner.BOOTSTRAP_SAMPLES,
        "baseline": screen["summarize"](baseline), "priority": screen["summarize"](treated),
        "dual_baseline": screen["summarize"](dual_base), "dual_priority": screen["summarize"](dual_priority),
        "cpu_priority_counts": dict(coverage),
        "changed_before_last_three_slots": sum(e["remaining_slots"] > 3 for e in events),
        "changed_with_local_head_served": sum(e["actual_service"]["served_task_id"] == e["local_head_task_id"] for e in events),
        **paired_runner.statistics(scenes, pairs), **dual_rule.task_outcomes(pairs, treated),
        "architecture_contrasts": contrasts,
    }
    payloads = {"episodes.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in treated),
                "by_scene.csv": paired_runner.csv_text(scenes), "task_pairs.csv": paired_runner.csv_text(pairs),
                "architecture_by_scene.csv": paired_runner.csv_text(cross_scenes)}
    proof["sha256"] = {files[key].name: hashlib.sha256(value.encode()).hexdigest() for key, value in payloads.items()}
    payloads["validation.json"] = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    atomic_write_text_group(tuple((path, payloads[key]) for key, path in files.items()),
                            group_name="Frozen LW D-Shared CPU last chance")
    print(payloads["validation.json"], flush=True)


if __name__ == "__main__":
    main()
