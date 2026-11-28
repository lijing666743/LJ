"""Summarize outcome changes and late queue decisions from the frozen diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


CONTRASTS = (("0.05", "0.10"), ("0.05", "0"), ("0", "0.10"))
MILESTONES = ("final_status", "terminal_stage", "destination_uav", "route_bind_slot",
              "tx_first_service_slot", "tx_complete_slot", "cpu_first_service_slot", "done_slot", "expired_slot")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_tasks(arm):
    receipt = read_json(arm / "validation.json")
    path = arm / "tasks.jsonl"
    if receipt["status"] != "PASS" or digest(path) != receipt["tasks_sha256"]:
        raise ValueError(f"Invalid task evidence in {arm}")
    tasks = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["evaluation_seed"], row["task_id"])
            if key in tasks:
                raise ValueError(f"Duplicate task {key}")
            tasks[key] = row
    if len(tasks) != receipt["metrics"]["generated"]:
        raise ValueError(f"Incorrect count in {arm}")
    return tasks


def expiration_queues(tasks):
    queues = Counter()
    for task in tasks.values():
        if task["final_status"] != "EXPIRED":
            continue
        stage = task["expire_stage"]
        source, destination = task["source_uav"], task["destination_uav"]
        if stage == "UNBOUND":
            queue = f"UNBOUND source={source}"
        elif stage.startswith("TX_"):
            queue = f"TX sender={source} receiver={destination}"
        else:
            queue = f"CPU executor={destination} source={source}"
        queues[queue] += 1
    return dict(sorted(queues.items()))


def late_decisions(tasks):
    tx, cpu = Counter(), Counter()
    for task in tasks.values():
        task_id = task["task_id"]
        for decision in task["near_deadline_decisions"]:
            if decision["stage"] == "tx" and decision["tx_head"] == task_id:
                legal, proposal = decision["tx_legal_destinations"], decision["tx_proposal"]
                target = decision["destination_uav"]
                tx["tx_queue_head_slots"] += 1
                if target not in legal:
                    tx["own_link_not_legal"] += 1
                    continue
                tx["own_link_legal"] += 1
                if proposal == "idle":
                    tx["wait_with_own_link_legal"] += 1
                elif proposal != target:
                    tx["chose_another_destination"] += 1
                elif decision["tx_rejection"] is not None:
                    tx["own_link_rejected"] += 1
                elif decision["tx_bits"] <= 0:
                    tx["own_link_proposed_without_bits"] += 1
                else:
                    tx["own_link_served"] += 1
            if decision["stage"] in {"cpu", "local"} and decision["cpu_head"] == task_id:
                cpu["cpu_queue_head_slots"] += 1
                queue = decision["cpu_task_queue"]
                if queue not in decision["cpu_feasible_queues"]:
                    continue
                cpu["own_queue_capacity_feasible"] += 1
                cpu["chose_own_queue"] += int(decision["cpu_queue_proposal"] == queue)
                cpu["actually_served"] += int(decision["cpu_cycles"] > 0)
    return {"tx": dict(tx), "cpu": dict(cpu)}


def analyze_pair(variant, reference, changed_writer, variant_name, reference_name):
    rescued, lost = Counter(), Counter()
    transitions = Counter()
    for (scene, task_id), before in reference.items():
        after = variant[(scene, task_id)]
        if before["final_status"] == after["final_status"]:
            continue
        transitions[f'{before["final_status"]} -> {after["final_status"]}'] += 1
        if after["final_status"] == "DONE":
            rescued[f'{before["final_status"]}/{before["terminal_stage"]}'] += 1
        elif before["final_status"] == "DONE":
            lost[f'{after["final_status"]}/{after["terminal_stage"]}'] += 1
        changed_writer.writerow({
            "coefficient": variant_name, "reference": reference_name, "scene": scene, "task_id": task_id,
            "source_uav": before["source_uav"], "deadline_slot": before["deadline_slot"],
            **{f"reference_{key}": before[key] for key in MILESTONES},
            **{f"variant_{key}": after[key] for key in MILESTONES},
        })
    return {"coefficient": variant_name, "reference": reference_name, "status_transitions": dict(transitions),
            "rescued_by_reference_terminal_stage": dict(rescued), "lost_by_variant_terminal_stage": dict(lost),
            "net_completed": sum(rescued.values()) - sum(lost.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--dashboard", type=Path, required=True)
    args = parser.parse_args()
    receipt = read_json(args.logs / "validation.json")
    if receipt["status"] != "PASS" or receipt["actual_evaluation_episodes"] != 60:
        raise ValueError("Need an accepted three-arm frozen comparison")
    coefficients = ("0.10", "0.05", "0")
    by_arm = {key: read_tasks(args.logs / f"reverse-{key}") for key in coefficients}
    if any(tasks.keys() != by_arm["0.10"].keys() for tasks in by_arm.values()):
        raise ValueError("Task identities are not paired")
    stage = {key: dict(Counter(task["expire_stage"] for task in tasks.values() if task["final_status"] == "EXPIRED"))
             for key, tasks in by_arm.items()}
    changed_csv = args.dashboard / "task_outcome_changes.csv"
    analysis_json = args.logs / "task_analysis.json"
    if changed_csv.exists() or analysis_json.exists():
        raise FileExistsError("Task analysis outputs already exist")
    fields = ["coefficient", "reference", "scene", "task_id", "source_uav", "deadline_slot"]
    fields += [f"{prefix}_{name}" for prefix in ("reference", "variant") for name in MILESTONES]
    with changed_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        pairs = [analyze_pair(by_arm[key], by_arm[reference], writer, key, reference) for key, reference in CONTRASTS]
        expected = [item["completed_delta"] for item in receipt["paired_contrasts"]]
        if [item["net_completed"] for item in pairs] != expected:
            raise ValueError("Paired task transitions do not reconstruct the episode results")
    report = {
        "status": "PASS", "validation_sha256": digest(args.logs / "validation.json"),
        "analysis_source_sha256": digest(Path(__file__)), "expired_by_stage": stage,
        "expired_by_queue": {key: expiration_queues(tasks) for key, tasks in by_arm.items()}, "outcome_changes": pairs,
        "near_deadline_queue_head_slots": {key: late_decisions(tasks) for key, tasks in by_arm.items()},
        "task_outcome_changes_sha256": digest(changed_csv),
    }
    with analysis_json.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
