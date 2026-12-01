"""Trace CPU queue choices and local routing on the approved frozen LW pair."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import runpy
from unittest.mock import patch

from b_dual_gru_campaign import csv_text, digest
from lw_task_expiry_diagnostic import HISTORICAL, MANIFEST_SHA256, REPRODUCED, ROOT, RUNTIME, SEEDS


LOGS = ROOT / "logs"
PREFIX = "lw_compute_service_diagnostic_20261127"
PREVIOUS = LOGS / "lw_task_expiry_diagnostic_20261127_queue_validation.json"
LW = LOGS / "lw_dual_gru_campaign_20261125"
RUNS = {"shared": "d_shared_seed42", "dual": "lw_dual_gru_seed42"}


def out(name):
    return LOGS / f"{PREFIX}_{name}"


def read(path):
    return json.loads(Path(path).read_bytes())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]


def verify_inputs():
    prior = read(PREVIOUS)
    runs = read(LOGS / "experiment_batches.json")["runs"]
    references = {"shared": (ROOT / prior["replay_raw"], prior["replay_raw_sha256"])}
    dual = next(item for item in prior["sources"] if item["model"] == "dual_gru")
    references["dual"] = ROOT / dual["raw"], dual["raw_sha256"]
    for model, (path, checksum) in references.items():
        run = runs[RUNS[model]]
        if digest(path) != checksum or run["checkpoint_sha256"] != prior[f"{model}_checkpoint_sha256"]:
            raise ValueError(f"Task diagnostic inputs changed for {model}")
    return {model: runs[key] for model, key in RUNS.items()}, references


def traced_environment(native, observed):
    class Observer(native):
        def __init__(self, config):
            super().__init__(config)
            self.cpu_route_trace = []
            observed.append(self)

        def step(self, proposals):
            proposals = tuple(proposals)
            slot = self.slot
            observations = self.current_observations
            start = {}
            for obs in observations:
                uav = obs.uav_id
                queue = self.lifecycle.queues.local.get(uav, ())
                local = tuple(queue)
                mask = obs.action_masks
                legal = [source for source, allowed in zip(mask.cpu_queue_domain, mask.cpu_queue_mask, strict=True)
                         if allowed and source != mask.cpu_idle_action]
                start[uav] = {
                    "uav": uav,
                    "local_tasks": [t.task_id for t in local if t.can_service(slot)],
                    "local_queue_length": len(local),
                    "local_remaining_cycles": sum(t.remaining_cycles for t in local),
                    "local_head": local[0].task_id if local and local[0].can_service(slot) else None,
                    "local_legal": uav in legal or "local" in legal,
                    "remote_legal": any(src != uav and src != "local" for src in legal),
                }
            result = super().step(proposals)
            info = result.info
            cpu_by_uav = {r["executor_uav"]: r for r in info["service"]["cpu"]}
            by_route = {r["uav_id"]: r for r in info["service"]["routing"]}
            for proposal in proposals:
                uav = proposal.uav_id
                applied = by_route[uav]
                service = cpu_by_uav.get(uav)
                start[uav].update(
                    slot=slot, selected_queue=proposal.cpu_queue, proposed_frequency=proposal.cpu_frequency,
                    served_task=service["task_id"] if service and service["service_cycles"] > 0 else None,
                    served_cycles=service["service_cycles"] if service else 0.0,
                    executed_frequency_hz=service["executed_frequency_hz"] if service else 0.0,
                    bound_task=applied["task_id"] if applied["applied"] else None,
                    bound_destination=applied.get("destination") if applied["applied"] else None,
                )
            self.cpu_route_trace.extend(start.values())
            return result

    return Observer


def capture(model, run, reference):
    runtime = RUNTIME if model == "shared" else ROOT / run["frozen_runtime"]
    if model == "shared":
        manifest = runtime / "manifest.json"
        if digest(manifest) != MANIFEST_SHA256:
            raise ValueError("Archived D-Shared source manifest changed")
        hashes = read(manifest)["files"]
    else:
        hashes = read(LOGS / "lw_shared_graph_dual_gru_seed42_40k_20261125_preflight.json")["runtime_source_hashes"]
    if any(digest(runtime / path) != sha for path, sha in hashes.items()):
        raise ValueError(f"Archived source changed for {model}")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(runtime))

    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    torch.set_num_threads(1)
    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Frozen evaluator resolved outside the registered source")
    source = load_run_config(ROOT / run["snapshot"])
    checkpoint = ROOT / run["checkpoint"]
    if source.config_hash != run["config_hash"] or digest(checkpoint) != run["checkpoint_sha256"]:
        raise ValueError("Checkpoint or configuration differs from the registered source")
    if model == "shared":
        target = screen["target_config"](source, "LW", SEEDS)
        original = screen["target_config"](source, "B", SEEDS)
        expected_actor = read(HISTORICAL)["agent_state_sha256"]
    else:
        from src.evaluation.cfc_qmix_lw_report import evaluation_target
        original = target = evaluation_target(source, "LW", SEEDS)
        expected_actor = read(LW / "dual_gru_evaluation_validation.json")["actor_sha256"]
    runner = qmix_runner.QMIXEvaluationRunner(original, checkpoint, device="cpu", expected_training_steps=40_000)
    if (runner.agent.training or any(p.requires_grad for p in runner.agent.parameters())
            or state_digest(runner.agent.state_dict()) != expected_actor):
        raise ValueError("CPU telemetry actor does not match the prior frozen evaluation")

    raw = out(f"{model}_trace.jsonl")
    receipt = out(f"{model}_trace_validation.json")
    require_artifact_targets_absent((raw, receipt), group_name="LW CPU and Route trace")
    contract = screen["identity"](screen["environment_contract"](target))
    observed, episodes = [], []
    with (
        patch.object(qmix_runner, "U2UMECEnvironment", traced_environment(qmix_runner.U2UMECEnvironment, observed)),
        patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
        patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
    ):
        for seed, previous in zip(SEEDS, jsonl(reference), strict=True):
            observed.clear()
            row = screen["run_episode"](runner, target, model, "LW", seed, contract)
            if seed != previous["evaluation_seed"] or any(row[field] != previous[field] for field in REPRODUCED):
                raise ValueError(f"{model} did not reproduce the archived LW episode at {seed}")
            environment, = observed
            slots = environment.cpu_route_trace
            if len(slots) != 2000:
                raise ValueError("Slot trace did not cover all four UAVs over 500 slots")
            episodes.append({"scene_seed": seed, "action_trace_sha256": row["action_trace_sha256"], "slots": slots})
            print(f"{model} LW {seed}: actions reproduced, slots captured", flush=True)
    if (digest(checkpoint) != run["checkpoint_sha256"] or runner.agent.training
            or state_digest(runner.agent.state_dict()) != expected_actor):
        raise ValueError("Frozen actor or source checkpoint changed")
    content = "".join(json.dumps(row, allow_nan=False) + "\n" for row in episodes)
    manifest = {"status": "PASS", "reproduced_episodes": len(episodes), "network_updates": 0,
                "model": model, "checkpoint_sha256": run["checkpoint_sha256"],
                "actor_sha256": expected_actor, "raw_sha256": hashlib.sha256(content.encode()).hexdigest()}
    atomic_write_text_group(((raw, content), (receipt, json.dumps(manifest, indent=2) + "\n")),
                            group_name="LW CPU and Route trace")


def stage_stats(trace):
    tasks, bindings, events = defaultdict(Counter), {}, {}
    for episode in trace:
        seed = episode["scene_seed"]
        for slot in episode["slots"]:
            event = seed, slot["slot"], slot["uav"]
            events[event] = slot
            bound = slot["bound_task"]
            if bound is not None:
                key = seed, bound
                if key in bindings:
                    raise ValueError("A task has more than one binding")
                bindings[key] = slot
            for task in slot["local_tasks"]:
                tasks[seed, task]["eligible_queue_slots"] += 1
                if task == slot["local_head"] and slot["local_legal"]:
                    tasks[seed, task]["legal_head_slots"] += 1
                    queue = slot["selected_queue"]
                    choice = "local" if queue == slot["uav"] or queue == "local" else "idle" if queue == "idle" else "remote"
                    tasks[seed, task][f"head_chose_{choice}"] += 1
                    if slot["remote_legal"]:
                        tasks[seed, task]["head_with_remote_alternative"] += 1
            if slot["served_task"] is not None:
                service = tasks[seed, slot["served_task"]]
                service["service_slots"] += 1
                service["service_cycles"] += slot["served_cycles"]
                service["service_frequency_hz_sum"] += slot["executed_frequency_hz"]
    return tasks, bindings, events


def report(runs, references):
    from statistics import median
    from src.artifacts import atomic_write_text_group

    evidence, timed, bound, slots = {}, {}, {}, {}
    for model in RUNS:
        path = out(f"{model}_trace.jsonl")
        proof = read(out(f"{model}_trace_validation.json"))
        if (proof["status"] != "PASS" or proof["reproduced_episodes"] != 10 or proof["network_updates"]
                or proof["checkpoint_sha256"] != runs[model]["checkpoint_sha256"] or digest(path) != proof["raw_sha256"]):
            raise ValueError(f"CPU/Route trace is inconsistent for {model}")
        frozen = jsonl(references[model][0])
        trace = jsonl(path)
        if any((row["scene_seed"], row["action_trace_sha256"]) !=
               (old["evaluation_seed"], old["action_trace_sha256"]) for row, old in zip(trace, frozen, strict=True)):
            raise ValueError(f"Trace actions differ from the matched archive for {model}")
        evidence[model] = proof
        timed[model], bound[model], slots[model] = stage_stats(trace)

    prior = read(PREVIOUS)
    pair_file = LOGS / "lw_task_expiry_diagnostic_20261127_queue_task_pairs.csv"
    if digest(pair_file) != prior["files_sha256"][pair_file.name]:
        raise ValueError("Paired task data changed")
    import csv
    with pair_file.open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    analysis = []
    for row in pairs:
        key = int(row["scene_seed"]), int(row["task_id"])
        item = {field: row[field] for field in ("scene_seed", "task_id", "source_uav",
                                                "deadline_group", "shared_outcome", "dual_outcome")}
        for model in RUNS:
            route = bound[model].get(key)
            destination = row[f"{model}_destination"]
            if (str(route["bound_destination"]) if route else "") != destination:
                raise ValueError(f"Route trace does not match the historical task {model} {key}")
            item[f"{model}_local"] = destination == row["source_uav"]
            item[f"{model}_route_backlog"] = route["local_queue_length"] if route else None
            for count in ("eligible_queue_slots", "legal_head_slots", "head_chose_local", "head_chose_remote",
                          "head_chose_idle", "head_with_remote_alternative", "service_slots", "service_cycles",
                          "service_frequency_hz_sum"):
                item[f"{model}_{count}"] = timed[model][key][count]
        analysis.append(item)
    cohort = [row for row in analysis if row["deadline_group"] == "deadline_21_to_50"]
    common = [row for row in cohort if row["shared_local"] and row["dual_local"]]
    summary = {"paired_tasks": len(analysis), "middle_deadline_tasks": len(cohort),
               "middle_both_local_tasks": len(common), "models": {}}
    for model in RUNS:
        local = [row for row in cohort if row[f"{model}_local"]]
        stats = {"middle_local_tasks": len(local),
                 "middle_local_nonempty_at_binding": sum(row[f"{model}_route_backlog"] > 0 for row in local),
                 "middle_local_backlog_at_binding_median": median(row[f"{model}_route_backlog"] for row in local),
                 "middle_both_local_completed": sum(row[f"{model}_outcome"] == "done" for row in common)}
        for field in ("eligible_queue_slots", "legal_head_slots", "head_chose_local", "head_chose_remote",
                      "head_chose_idle", "head_with_remote_alternative", "service_slots", "service_cycles",
                      "service_frequency_hz_sum"):
            stats[f"middle_both_local_{field}"] = sum(row[f"{model}_{field}"] for row in common)
        summary["models"][model] = stats
    selected = {}
    middle_by_scene = {(int(row["scene_seed"]), int(row["task_id"])) for row in common}
    for key in slots["shared"].keys() & slots["dual"].keys():
        a, b = (slots[model][key] for model in RUNS)
        if a["local_legal"] and b["local_legal"] and a["local_head"] == b["local_head"] and (
                key[0], a["local_head"]) in middle_by_scene:
            selected[key] = a, b
    summary["same_legal_local_head_slots"] = len(selected)
    summary["same_legal_local_head_choice"] = {
        model: dict(Counter(
            "local" if event["selected_queue"] in (event["uav"], "local")
            else "idle" if event["selected_queue"] == "idle" else "remote"
            for pair in selected.values() for event in [pair[i]]
        )) for i, model in enumerate(RUNS)
    }
    proof = {"status": "PASS", "new_frozen_episodes": 20, "training_updates": 0,
             "models": evidence, "summary": summary}
    contents = csv_text(analysis)
    proof["task_metrics_sha256"] = hashlib.sha256(contents.encode()).hexdigest()
    atomic_write_text_group(((out("task_metrics.csv"), contents),
                             (out("validation.json"), json.dumps(proof, indent=2) + "\n")),
                            group_name="LW CPU and Route diagnostics")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=RUNS)
    args = parser.parse_args()
    runs, references = verify_inputs()
    if args.worker:
        capture(args.worker, runs[args.worker], references[args.worker][0])
        return
    if out("validation.json").exists() or out("task_metrics.csv").exists():
        raise FileExistsError("CPU diagnostic outputs already exist")
    for model in RUNS:
        if not out(f"{model}_trace_validation.json").is_file():
            subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()),
                            "--worker", model], cwd=ROOT, check=True)
    sys.path.insert(0, str(RUNTIME))
    report(runs, references)


if __name__ == "__main__":
    main()
