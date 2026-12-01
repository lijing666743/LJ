"""Reproduce B-trained D-Shared's LW evaluation and pair task expirations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

from b_dual_gru_campaign import csv_text, digest
from b_lw_dual_gru_cross import archived_results, pairing_checks, RUN_KEYS


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
PREFIX = "lw_task_expiry_diagnostic_20261127"
RUNTIME = LOGS / ".repro/metadata/reference/frozen_runtime/d_shared40k_20261024"
MANIFEST_SHA256 = "09c8cb589ef74730e7bb5e53f1e28636df2f36986d4a3e7fe7466a6b986491a8"
HISTORICAL = LOGS / "complexity/cfc-qmix/complexity-v1-02/screen/D-Shared/validation.json"
SEEDS = tuple(range(2026112000, 2026112010))
REPRODUCED = ("external_trace_sha256", "arrival_trace_sha256", "action_trace_sha256",
              "hidden_trace_sha256", "environment_contract_sha256", "metrics")
INITIAL_TASK_FIELDS = ("task_id", "source_uav", "data_bits", "cpu_cycles", "arrival_slot",
                       "deadline_slot", "deadline_budget_slots")
STAGES = ("unbound", "remote_before_cpu", "cpu_no_service", "cpu_received_service")
GROUPS = ("all", "deadline_1_to_20", "deadline_21_to_50", "deadline_51_plus")


def out(name):
    return LOGS / f"{PREFIX}_{name}"


def read(path):
    return json.loads(path.read_bytes())


def expiry_stage(task):
    if task["outcome"] != "expired":
        return ""
    if task["binding_slot"] is None:
        return "unbound"
    # For a local task, the queue is entered at binding. Its CPU entry marker
    # is first recorded during service, unlike the marker for a remote task.
    if task["destination"] != task["source_uav"] and task["cpu_entry_slot"] is None:
        return "remote_before_cpu"
    if task["remaining_cycles"] < task["cpu_cycles"]:
        return "cpu_received_service"
    return "cpu_no_service"


def pair_tasks(baseline, dual):
    pairs = []
    for shared_row, dual_row in zip(baseline, dual, strict=True):
        seed = shared_row["evaluation_seed"]
        if (seed != dual_row["evaluation_seed"]
                or shared_row["external_trace_sha256"] != dual_row["external_trace_sha256"]):
            raise ValueError(f"Task records have different external trajectories at {seed}")
        shared_tasks, dual_tasks = shared_row["tasks"], dual_row["tasks"]
        if [t["task_id"] for t in shared_tasks] != [t["task_id"] for t in dual_tasks]:
            raise ValueError(f"Task ID ledger differs at {seed}")
        for shared, candidate in zip(shared_tasks, dual_tasks, strict=True):
            if any(shared[field] != candidate[field] for field in INITIAL_TASK_FIELDS):
                raise ValueError(f"Shared task has different exogenous attributes at {seed}/{shared['task_id']}")
            deadline = shared["deadline_budget_slots"]
            group = GROUPS[1] if deadline <= 20 else GROUPS[2] if deadline <= 50 else GROUPS[3]
            pair = {"scene_seed": seed, **{field: shared[field] for field in INITIAL_TASK_FIELDS},
                    "deadline_group": group}
            for name, task in (("shared", shared), ("dual", candidate)):
                pair[f"{name}_expiry_stage"] = expiry_stage(task)
                for field in ("outcome", "destination", "binding_slot", "cpu_entry_slot",
                              "completion_slot", "remaining_bits", "remaining_cycles"):
                    pair[f"{name}_{field}"] = task[field]
            pairs.append(pair)
    return pairs


def summarize(pairs):
    stage_rows, outcome_rows = [], []
    for group in GROUPS:
        tasks = pairs if group == "all" else [row for row in pairs if row["deadline_group"] == group]
        flows = Counter((row["shared_outcome"], row["dual_outcome"]) for row in tasks)
        for (shared, dual), count in sorted(flows.items()):
            outcome_rows.append({"deadline_group": group, "generated": len(tasks),
                                 "shared_outcome": shared, "dual_outcome": dual, "count": count})
        for stage in STAGES:
            shared_count = sum(row["shared_expiry_stage"] == stage for row in tasks)
            dual_count = sum(row["dual_expiry_stage"] == stage for row in tasks)
            shared_finishes = sum(row["shared_outcome"] == "done" and row["dual_expiry_stage"] == stage for row in tasks)
            dual_finishes = sum(row["dual_outcome"] == "done" and row["shared_expiry_stage"] == stage for row in tasks)
            stage_rows.append({"deadline_group": group, "stage": stage, "generated": len(tasks),
                               "shared_expired": shared_count, "dual_expired": dual_count,
                               "dual_minus_shared_expired": dual_count - shared_count,
                               "shared_done_dual_expired": shared_finishes,
                               "dual_done_shared_expired": dual_finishes,
                               "shared_expired_on_local_path": sum(
                                   row["shared_expiry_stage"] == stage and row["shared_destination"] == row["source_uav"]
                                   for row in tasks
                               ),
                               "dual_expired_on_local_path": sum(
                                   row["dual_expiry_stage"] == stage and row["dual_destination"] == row["source_uav"]
                                   for row in tasks
                               )})
        for model in ("shared", "dual"):
            if (sum(row[f"{model}_expired"] for row in stage_rows if row["deadline_group"] == group)
                    != sum(row[f"{model}_outcome"] == "expired" for row in tasks)):
                raise ValueError(f"Unaccounted expiration in {group} for {model}")
    return stage_rows, outcome_rows


def reclassify(historical, dual):
    from src.artifacts import atomic_write_text_group

    receipt = out("validation.json")
    replay = read(receipt)
    raw = out("baseline_tasks.jsonl")
    if (replay["status"] != "PASS" or replay["network_updates"] != 0 or replay["new_frozen_episodes"] != 10
            or digest(raw) != replay["files_sha256"][raw.name]):
        raise ValueError("The already accepted task replay changed")
    baseline = [json.loads(line) for line in raw.read_bytes().splitlines()]
    for row, previous in zip(baseline, historical, strict=True):
        if row["evaluation_seed"] != previous["evaluation_seed"] or any(
                row[field] != previous[field] for field in REPRODUCED):
            raise ValueError("The accepted replay no longer matches its historical episode")
    pairs = pair_tasks(baseline, dual)
    stages, outcomes = summarize(pairs)
    if len(pairs) != replay["paired_tasks"] or len(pairs) != 1852:
        raise ValueError("Reclassification differs from the accepted task ledger")
    outputs = {"queue_task_pairs.csv": csv_text(pairs), "queue_expiry_stages.csv": csv_text(stages),
               "queue_outcome_transitions.csv": csv_text(outcomes)}
    result = {
        **replay, "replay_receipt": receipt.relative_to(ROOT).as_posix(), "replay_receipt_sha256": digest(receipt),
        "replay_raw": raw.relative_to(ROOT).as_posix(), "replay_raw_sha256": digest(raw),
        "classification": "Local tasks enter the local compute queue at binding; remote tasks enter CPU after TX.",
        "stages": stages, "outcome_transitions": outcomes,
        "files_sha256": {out(name).name: hashlib.sha256(value.encode()).hexdigest()
                         for name, value in outputs.items()},
    }
    outputs["queue_validation.json"] = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write_text_group(((out(name), text) for name, text in outputs.items()),
                            group_name="LW expiry by actual queue stage")
    print(f"PASS: {len(pairs)} existing task pairs classified by actual queue stage", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--reclassify-existing", action="store_true")
    args = parser.parse_args()
    runs = read(LOGS / "experiment_batches.json")["runs"]
    selected = {key: runs[alias] for key, alias in RUN_KEYS.items()}
    cells, sources = archived_results(selected)
    historical, dual = (cells[train, model, "LW"] for train, model in (("B", "shared"), ("LW", "dual_gru")))
    if args.reclassify_existing:
        sys.path.insert(0, str(RUNTIME))
        reclassify(historical, dual)
        return
    proof = read(HISTORICAL)
    model = selected["B", "shared"]
    checkpoint = ROOT / model["checkpoint"]
    manifest = RUNTIME / "manifest.json"
    if digest(manifest) != MANIFEST_SHA256 or digest(checkpoint) != proof["checkpoint_sha256"]:
        raise ValueError("D-Shared frozen manifest or checkpoint differs")
    fingerprints = read(manifest)["files"]
    if any(digest(RUNTIME / path) != sha for path, sha in fingerprints.items()):
        raise ValueError("D-Shared frozen source differs")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    pairing_checks(dual, historical, "LW", SimpleNamespace(record_metrics=screen["record_metrics"]))
    sys.path.insert(0, str(RUNTIME))

    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    if not Path(qmix_runner.__file__).resolve().is_relative_to(RUNTIME):
        raise RuntimeError("D-Shared evaluation escaped its archived runtime")
    files = ("baseline_tasks.jsonl", "task_pairs.csv", "expiry_stages.csv", "outcome_transitions.csv", "validation.json")
    require_artifact_targets_absent((out(name) for name in files), group_name="LW task diagnostic")
    source = load_run_config(ROOT / model["snapshot"])
    if source.config_hash != proof["source_config_hash"] or source.seed != 42:
        raise ValueError("D-Shared evaluation source snapshot differs")
    target = screen["target_config"](source, "LW", SEEDS)
    contract = screen["identity"](screen["environment_contract"](target))
    if contract != proof["environment_contracts"]["LW"]:
        raise ValueError("Original LW evaluation contract differs")
    if args.check_only:
        print("PASS: 10 matched historical scene pairs and D-Shared source verified")
        return
    torch.set_num_threads(1)
    runner = qmix_runner.QMIXEvaluationRunner(screen["target_config"](source, "B", SEEDS),
                                               checkpoint, device="cpu", expected_training_steps=40000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.agent.training or any(p.requires_grad for p in runner.agent.parameters())
            or actor != proof["agent_state_sha256"] or runner.checkpoint_hash != proof["checkpoint_sha256"]):
        raise ValueError("D-Shared actor differs from the archived frozen weights")
    native = qmix_runner.U2UMECEnvironment
    observed = []

    class ObservedEnvironment(native):
        def __init__(self, config):
            super().__init__(config)
            observed.append(self)

    baseline = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", ObservedEnvironment),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        for seed, previous in zip(SEEDS, historical, strict=True):
            observed.clear()
            row = screen["run_episode"](runner, target, "D-Shared", "LW", seed, contract)
            if any(row[field] != previous[field] for field in REPRODUCED):
                fields = [name for name in REPRODUCED if row[name] != previous[name]]
                raise ValueError(f"Historical D-Shared result differs for {seed}: {fields}")
            environment, = observed
            tasks = [task.snapshot() for _, task in sorted(environment.lifecycle.tasks.items())]
            outcomes = Counter(task["outcome"] for task in tasks)
            counts = (len(tasks), outcomes["done"], outcomes["expired"], outcomes["truncated"])
            if counts != tuple(row["metrics"][key] for key in ("generated", "completed", "expired", "truncated")):
                raise ValueError(f"Task ledger did not reproduce episode outcomes for {seed}")
            baseline.append({**row, "tasks": tasks})
            print(f"LW {seed}: archived {counts[1]}/{counts[0]} reproduced, {len(tasks)} tasks captured", flush=True)
    if (runner.agent.training or state_digest(runner.agent.state_dict()) != actor
            or digest(checkpoint) != proof["checkpoint_sha256"]):
        raise ValueError("Source checkpoint or frozen actor changed")
    pairs = pair_tasks(baseline, dual)
    stages, outcomes = summarize(pairs)
    contents = {
        "baseline_tasks.jsonl": "".join(json.dumps(row, allow_nan=False) + "\n" for row in baseline),
        "task_pairs.csv": csv_text(pairs), "expiry_stages.csv": csv_text(stages),
        "outcome_transitions.csv": csv_text(outcomes),
    }
    result = {
        "status": "PASS", "condition": "LW", "seeds": SEEDS, "training_seed": 42, "training_steps": 40_000,
        "new_frozen_episodes": len(baseline), "reused_dual_episodes": len(dual), "paired_tasks": len(pairs),
        "network_updates": 0, "exploration": False, "device": "cpu",
        "historical_reproduced_fields": REPRODUCED,
        "shared_checkpoint_sha256": proof["checkpoint_sha256"],
        "dual_checkpoint_sha256": selected["LW", "dual_gru"]["checkpoint_sha256"],
        "actor_sha256": actor, "frozen_runtime_manifest_sha256": MANIFEST_SHA256,
        "sources": [s for s in sources if (s["training_condition"], s["model"]) in {("B", "shared"), ("LW", "dual_gru")}],
        "stages": stages, "outcome_transitions": outcomes,
        "files_sha256": {out(name).name: hashlib.sha256(value.encode()).hexdigest()
                         for name, value in contents.items()},
    }
    contents["validation.json"] = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write_text_group(((out(name), contents[name]) for name in files), group_name="LW task diagnostic")
    print(f"PASS: {len(baseline)} matched replays, {len(pairs)} task pairs", flush=True)


if __name__ == "__main__":
    main()
