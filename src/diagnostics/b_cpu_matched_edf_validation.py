"""Validate the frozen matched EDF policy on a fresh set of B scenes."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import b_cpu_matched_edf as matched


ROOT, LOGS, SEEDS = matched.ROOT, matched.LOGS, matched.SEEDS
read, jsonl, digest = matched.read, matched.jsonl, matched.digest
PREFIX = "b_cpu_matched_edf_validation_20261127"
SCENES = tuple(range(2026112800, 2026112820))
ARMS = ("original", matched.RULE)
MODEL = "d_shared"
TASK_FIELDS = matched.baseline.matched.TASK_FIELDS
SCREEN = ROOT / "src/evaluation/cfc_qmix_complexity.py"


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def proposed_plan():
    previous, table = matched.checked_plan()
    if set(SCENES).intersection(previous["evaluation_seeds"]) or set(SCENES).intersection(table.used_scenes):
        raise ValueError("Validation scenes overlap the rule selection or calibration scenes")
    jobs = {}
    for seed in SEEDS:
        _, physical, archived, proof = matched.baseline.references(MODEL, seed)
        jobs[str(seed)] = {
            "checkpoint_sha256": proof["checkpoint_sha256"],
            "actor_sha256": proof["actor_sha256"],
            "source_config_hash": archived["source_training_config_hash"],
            "runtime_manifest_sha256": archived["job"]["runtime_manifest_sha256"],
            "environment_contract_sha256": physical[0]["environment_contract_sha256"],
        }
    if len({job["environment_contract_sha256"] for job in jobs.values()}) != 1:
        raise ValueError("The three archived B checkpoints have different environment contracts")
    return {
        "status": "registered", "scope": "fresh B development validation, separate from final holdout",
        "scenario_seed_selection": "Fixed consecutive seeds before evaluation, historical seed fields checked",
        "evaluation_seeds": list(SCENES), "training_seeds": list(SEEDS), "training_steps": 40_000,
        "training_updates": 0, "exploration": False, "arms": list(ARMS), "model": MODEL,
        "source_sha256": digest(Path(__file__)), "old_protocol_sha256": digest(matched.output("protocol.json")),
        "rule_sha256": previous["diagnostic_sha256"], "risk_samples_sha256": previous["risk_samples_sha256"],
        "environment_screen_sha256": digest(SCREEN), "jobs": jobs,
        "primary_contrast": "matched EDF minus original on-time completion rate, paired by scene and seed",
        "cost_metrics": ["completed-task weighted delay", "common-task paired delay",
                         "energy per completed task", "total energy", "expiration and truncation"],
    }, table


def check_protocol():
    expected, table = proposed_plan()
    if read(output("protocol.json")) != expected:
        raise ValueError("The preregistered validation scope or source changed")
    return expected, table


def verify_pair(original, changed):
    for key in ("evaluation_seed", "evaluation_config_hash", "environment_contract_sha256",
                "external_trace_sha256", "arrival_trace_sha256"):
        if original[key] != changed[key]:
            raise ValueError(f"Paired scenes have different {key}")
    if original["metrics"]["generated"] != changed["metrics"]["generated"]:
        raise ValueError("Generated task counts differ across arms")
    if (original["action_trace_sha256"] != changed["action_trace_sha256"]) != bool(changed["cpu_queue_changes"]):
        raise ValueError("Recorded CPU changes do not reconcile with action traces")
    for first, second in zip(original["tasks"], changed["tasks"], strict=True):
        if any(first[key] != second[key] for key in TASK_FIELDS):
            raise ValueError("Paired scenes have different task identities")


def worker(seed, arm):
    plan, table = check_protocol()
    job = plan["jobs"][str(seed)]
    _, archived, _ = matched.baseline.shared.baseline(seed)
    run = read(LOGS / "experiment_batches.json")["runs"][f"{MODEL}_seed{seed}"]
    checkpoint = ROOT / run["checkpoint"]
    runtime = LOGS / ".repro/metadata/reference/frozen_runtime" / Path(archived["job"]["runtime"]).name
    manifest = runtime / "manifest.json"
    print(f"seed{seed} {arm}: verifying the registered 40k checkpoint", flush=True)
    if ((run["training_seed"], run["steps"]) != (seed, 40_000)
            or digest(checkpoint) != job["checkpoint_sha256"]
            or digest(manifest) != job["runtime_manifest_sha256"]
            or any(digest(runtime / key) != value for key, value in read(manifest)["files"].items())):
        raise ValueError("The frozen checkpoint or its runtime differs from registration")
    screen = runpy.run_path(str(SCREEN))
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Evaluation loaded a different runtime")
    name = f"seed{seed}_{arm}"
    raw, receipt = (output(f"{name}_{suffix}") for suffix in ("episodes.jsonl", "validation.json"))
    require_artifact_targets_absent((raw, receipt), group_name=name)
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != job["source_config_hash"]:
        raise ValueError("The source training configuration changed")
    config = screen["target_config"](source, "B", SCENES)
    contract = screen["identity"](screen["environment_contract"](config))
    if contract != job["environment_contract_sha256"]:
        raise ValueError("B validation changed the historical environment contract")
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != seed or actor != job["actor_sha256"] or runner.agent.training
            or any(param.requires_grad for param in runner.agent.parameters())):
        raise ValueError("Actor differs from the original frozen checkpoint")

    observed, events = [], []
    native = runner.agent.actions

    class RecordedEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            observed.append(self)

    def actions(batch, hidden, masks):
        result = native(batch, hidden, masks)
        if arm == "original":
            return result
        scores = result.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = result.credit_values["cpu_support"][0, 0].tolist()
        env, = observed
        chosen = []
        for proposal, mask, q, allowed in zip(result.proposals[0][0], masks[0][0], scores, support, strict=True):
            task_ids = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
            changed, event = matched.choose_queue(proposal, mask, q, allowed, config.environment.slot_duration_s,
                                                 task_ids, table)
            if isinstance(event, dict):
                events.append({"slot": env.slot, **event})
            chosen.append(changed)
        return replace(result, proposals=((tuple(chosen),),))

    rows = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", RecordedEnvironment),
          patch.object(runner.agent, "actions", new=actions),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        for scenario in SCENES:
            observed.clear()
            events.clear()
            row = screen["run_episode"](runner, config, f"{MODEL}_{arm}", "B", scenario, contract)
            row["evaluation_run_id"] += f"__{arm}_validation_20261127"
            env, = observed
            row["tasks"] = [task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())]
            row["cpu_queue_changes"] = list(events)
            outcomes = Counter(task["outcome"] for task in row["tasks"])
            if any(outcomes[status] != row["metrics"][metric] for status, metric in (
                    ("done", "completed"), ("expired", "expired"), ("truncated", "truncated"))):
                raise ValueError("Task snapshots do not reconcile with episode metrics")
            rows.append(row)
            print(f"{name} scene {scenario}: {row['metrics']['completed']}/{row['metrics']['generated']} on time",
                  flush=True)
    if (digest(checkpoint) != job["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor
            or runner.agent.training or plan != read(output("protocol.json"))):
        raise ValueError("Frozen actor or protocol changed during evaluation")
    serialized = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    proof = {"status": "PASS", "training_seed": seed, "arm": arm, "training_steps": 40_000,
             "training_updates": 0, "exploration": False, "evaluation_seeds": SCENES,
             "protocol_sha256": digest(output("protocol.json")), "job": job,
             "slot_duration_s": config.environment.slot_duration_s,
             "raw_sha256": hashlib.sha256(serialized.encode()).hexdigest()}
    atomic_write_text_group(((raw, serialized), (receipt, json.dumps(proof, indent=2) + "\n")), group_name=name)
    print(f"{name}: verified {len(rows)} frozen episodes", flush=True)


def aggregate():
    plan, _ = check_protocol()
    protocol_sha = digest(output("protocol.json"))
    screen = runpy.run_path(str(SCREEN))
    paired = matched.baseline.matched.PAIRED
    rng = np.random.default_rng(paired.BOOTSTRAP_SEED)
    draws = paired.BOOTSTRAP_SAMPLES
    scene_ids = rng.integers(len(SCENES), size=(draws, len(SCENES)))
    seed_ids = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))
    groups, receipts, csv_rows, previous = {}, {}, [], None
    for seed in SEEDS:
        arms = {}
        for arm in ARMS:
            name = f"seed{seed}_{arm}"
            path, val = (output(f"{name}_{suffix}") for suffix in ("episodes.jsonl", "validation.json"))
            proof = read(val)
            if ((proof["status"], proof["training_seed"], proof["arm"], proof["training_steps"],
                 proof["training_updates"], proof["exploration"]) != ("PASS", seed, arm, 40_000, 0, False)
                    or proof["protocol_sha256"] != protocol_sha or proof["raw_sha256"] != digest(path)
                    or proof["job"] != plan["jobs"][str(seed)] or proof["slot_duration_s"] != 0.02):
                raise ValueError(f"Invalid frozen receipt for {name}")
            arms[arm] = jsonl(path)
            if tuple(row["evaluation_seed"] for row in arms[arm]) != SCENES:
                raise ValueError(f"Unexpected scene order for {name}")
            receipts[val.name] = digest(val)
        groups[seed] = arms
        trace = [(row["external_trace_sha256"], row["metrics"]["generated"]) for row in arms["original"]]
        if previous is not None and trace != previous:
            raise ValueError("Exogenous traces differ across training seeds")
        previous = trace
        for original, changed in zip(*(arms[arm] for arm in ARMS), strict=True):
            verify_pair(original, changed)
            delay = [b["completion_slot"] - a["completion_slot"]
                     for a, b in zip(original["tasks"], changed["tasks"], strict=True)
                     if a["outcome"] == b["outcome"] == "done"]
            row = {"training_seed": seed, "evaluation_seed": original["evaluation_seed"],
                   "generated": original["metrics"]["generated"], "external_trace_sha256": original["external_trace_sha256"],
                   "common_completed": len(delay), "common_completion_slot_delta_sum": sum(delay),
                   "cpu_queue_changes": len(changed["cpu_queue_changes"])}
            for arm, record in zip(ARMS, (original, changed), strict=True):
                row.update({f"{arm}_{metric}": record["metrics"][metric] for metric in matched.baseline.METRICS})
            csv_rows.append(row)

    def matrix(key):
        return np.array([row[key] for row in csv_rows]).reshape(len(SEEDS), len(SCENES))

    def resample_sum(values):
        return values[seed_ids[:, :, None], scene_ids[:, None, :]].sum(axis=(1, 2))

    generated, common = matrix("generated"), matrix("common_completed")
    delta = matrix(f"{matched.RULE}_completed") - matrix("original_completed")
    delay = 20 * matrix("common_completion_slot_delta_sum")
    n_common = resample_sum(common)
    delays = resample_sum(delay)
    comparison = {
        "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / generated.sum()),
        "interval_95_pp": np.quantile(100 * resample_sum(delta) / resample_sum(generated), [0.025, 0.975]).tolist(),
        "by_seed_completed_delta": dict(zip(map(str, SEEDS), delta.sum(axis=1).tolist(), strict=True)),
        "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        "common_completed": int(common.sum()),
        "common_delay_delta_ms": float(delay.sum() / common.sum()) if common.sum() else None,
        "common_delay_interval_95_ms": np.quantile(delays[n_common > 0] / n_common[n_common > 0], [0.025, 0.975]).tolist()
        if (n_common > 0).any() else None,
    }
    table = paired.csv_text(csv_rows)
    report = {"status": "PASS", "new_frozen_episodes": len(csv_rows) * len(ARMS), "training_updates": 0,
              "protocol_sha256": protocol_sha, "scenario_csv_sha256": hashlib.sha256(table.encode()).hexdigest(),
              "receipt_sha256": receipts, "bootstrap_seed": paired.BOOTSTRAP_SEED, "bootstrap_draws": draws,
              "pooled": {arm: screen["summarize"]([row for seed in SEEDS for row in groups[seed][arm]]) for arm in ARMS},
              "by_seed": {str(seed): {arm: screen["summarize"](rows) for arm, rows in arms.items()}
                          for seed, arms in groups.items()}, "comparison": comparison}
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output("by_scene.csv"), table),
                             (output("summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name="Matched EDF fresh B validation")
    print(f"Verified {len(csv_rows)} paired training seed and scene combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if (args.seed is None) != (args.arm is None) or (args.register and args.seed is not None):
        parser.error("Use --register, --seed and --arm, or no flags to aggregate")
    if args.register:
        plan, _ = proposed_plan()
        with output("protocol.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        print("Registered the twenty fresh B development-validation scenes", flush=True)
    elif args.seed is None:
        aggregate()
    else:
        worker(args.seed, args.arm)
