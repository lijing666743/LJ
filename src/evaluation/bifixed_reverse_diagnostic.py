"""Run the approved D-BiFixed coefficient diagnostic in its frozen runtime."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch


EXPERIMENT = Path("ablations/d-bifixed/v1")
COEFFICIENTS = ("0.10", "0.05", "0")
DEADLINE_WINDOW_SLOTS = 3
TASK_METRICS = {"DONE": "completed", "EXPIRED": "expired", "TRUNCATED": "truncated"}


def write_line(stream, record):
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def observe_near_deadline(before, observations, info, capacity_atoms, delta_t):
    """Join slot-start queues and masks to the executed action and actual service."""
    slot = info["slot"]
    tx_bits = {service["task_id"]: service["amount"]
               for link in info["service"]["links"] for service in link["task_services"]}
    cpu_cycles = {item["task_id"]: item["service_cycles"] for item in info["service"]["cpu"]}
    rejections = {item["uav_id"]: item["reason"] for item in info["rejection"]}
    feasible = {}
    for task_id, task in before.items():
        slack = task["deadline_slot"] - slot + 1
        if not 0 < slack <= DEADLINE_WINDOW_SLOTS:
            continue
        stage, source, destination = task["status"], task["source_uav"], task["destination"]
        row = {"slot": slot, "slack_slots": slack, "stage": stage,
               "destination_uav": destination, "remaining_bits": task["remaining_bits"],
               "remaining_cycles": task["remaining_cycles"],
               "tx_bits": tx_bits.get(task_id, 0.0), "cpu_cycles": cpu_cycles.get(task_id, 0.0)}
        if stage == "unbound":
            row["route_proposal"] = info["proposal"][source]["route"]
        elif stage == "tx":
            obs = observations[source]
            mask = obs.action_masks
            legal = [target for target, allowed in zip(mask.tx_select_domain[1:], mask.tx_select_mask[1:],
                                                        strict=True) if allowed]
            proposal = info["proposal"][source]["tx_select"]
            executed = info["executed"][source]["communication"]
            row.update(tx_head=int(obs.private_queues.tx_by_destination.head_task_id[destination]),
                       tx_legal_destinations=legal, tx_proposal=proposal,
                       tx_accepted=executed["accepted"], tx_rejection=rejections.get(source),
                       tx_executed_head=executed["head_task_id"])
        elif stage in {"local", "cpu"}:
            obs = observations[destination]
            if destination not in feasible:
                feasible[destination] = sorted({
                    atom["queue"] for atom in capacity_atoms(obs.action_masks, delta_t)
                    if atom["capacity_feasible"]
                })
            proposal = info["proposal"][destination]
            executed = info["executed"][destination]["cpu"]
            row.update(cpu_executor=destination, cpu_task_queue=source,
                       cpu_head=int(obs.private_queues.cpu_by_source.head_task_id[source]),
                       cpu_feasible_queues=feasible[destination], cpu_queue_proposal=proposal["cpu_queue"],
                       cpu_frequency_proposal=proposal["cpu_frequency"],
                       cpu_queue_executed=executed["queue_source_uav"],
                       cpu_frequency_executed_hz=executed["executed_frequency_hz"],
                       cpu_executed_head=executed["head_task_id"])
        yield task_id, row


def terminal_counts(tasks, metrics):
    outcomes = Counter(task["final_status"] for task in tasks)
    expected = Counter({state: metrics[key] for state, key in TASK_METRICS.items()})
    if len(tasks) != metrics["generated"] or outcomes != expected:
        raise ValueError("Task telemetry disagrees with episode outcomes")


def paired_report(arms):
    import numpy as np

    base = arms["0.10"]
    generated = np.array([row["metrics"]["generated"] for row in base])
    resamples = np.random.default_rng(20261123).integers(len(base), size=(10000, len(base)))
    contrasts = []
    for variant, reference in (("0.05", "0.10"), ("0.05", "0"), ("0", "0.10")):
        diff = np.array([a["metrics"]["completed"] - b["metrics"]["completed"] for a, b in
                         zip(arms[variant], arms[reference], strict=True)])
        low, high = np.percentile(100 * diff[resamples].sum(axis=1) / generated[resamples].sum(axis=1),
                                  [2.5, 97.5])
        contrasts.append({"coefficient": variant, "reference": reference,
                          "completed_delta": int(diff.sum()), "completion_delta_pp": float(100 * diff.sum() / generated.sum()),
                          "paired_scene_bootstrap_ci95_pp": [float(low), float(high)],
                          "scene_wins": int((diff > 0).sum()), "scene_ties": int((diff == 0).sum()),
                          "scene_losses": int((diff < 0).sum())})
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-name", default="reverse-coefficient-20261123")
    args = parser.parse_args()
    if not args.output_name.startswith("reverse-coefficient-") or not args.output_name.replace("-", "").isalnum():
        parser.error("output name must be a reverse-coefficient child directory")

    workspace = args.workspace.resolve()
    experiment = workspace / "logs" / EXPERIMENT
    runtime = experiment / "runtime"
    sys.path.insert(0, str(runtime))

    import torch
    from src.config import load_run_config
    from src.evaluation import cfc_qmix_complexity as screen, qmix_runner
    from src.evaluation.cfc_qmix_bifixed_eval import METHOD, SCENES, below
    from src.evaluation.development_bridge import read_rows, validate_pair, validate_rows
    from src.evaluation.qmix_cpu_deadline_diagnostic import capacity_atoms
    from src.evaluation.service_telemetry import EvaluationServiceTelemetryCollector, snapshot_tasks
    from src.models.c_feature_qmix_bidirectional import BIDIRECTIONAL_MODE
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    torch.set_num_threads(1)
    manifest = screen.read_json(runtime / "manifest.json")
    for name in ("env/environment", "evaluation/qmix_runner", "evaluation/service_telemetry",
                 "models/c_feature_qmix_bidirectional", "models/c_feature_qmix_cross_residual"):
        relative = f"src/{name}.py"
        if screen.digest(runtime / relative) != manifest["files"][relative]:
            raise ValueError(f"Frozen runtime changed: {relative}")
    registered = manifest["stages"]["40000"]
    accepted = screen.read_json(workspace / "logs/train_d_bifixed_seed42_40k_validation.json")
    historical = screen.read_json(experiment / "development20/comparison.json")
    historical_raw = experiment / "development20/episodes.jsonl"
    checkpoint = below(workspace, registered["checkpoint"])
    if (accepted["status"], historical["status"], accepted["factual_steps"], accepted["seed"],
            tuple(manifest["evaluation_scenes"]), screen.digest(checkpoint), screen.digest(historical_raw)) != (
            "PASS", "PASS", 40000, 42, SCENES, historical["checkpoint_sha256"], historical["raw_sha256"]):
        raise ValueError("Historical reference or checkpoint failed preflight")
    reference = read_rows(historical_raw)
    validate_rows(reference, SCENES, METHOD)
    source = load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
    config = screen.evaluation_config(source, SCENES)
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40000)
    actor_hash = state_digest(runner.agent.state_dict())
    if (runner.source_seed, runner.backbone_mode, runner.source_config_hash, actor_hash,
            runner.checkpoint_hash) != (42, BIDIRECTIONAL_MODE, registered["config_hash"],
                                        historical["actor_sha256"], accepted["checkpoint_sha256"]):
        raise ValueError("Loaded actor identity failed preflight")
    if any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32 for p in runner.agent.parameters()):
        raise ValueError("Expected frozen CPU float32 actor")

    output = experiment / args.output_name
    dashboard = workspace / "dashboard_logs" / EXPERIMENT / args.output_name
    if output.exists() or dashboard.exists():
        raise FileExistsError("Diagnostic output already exists")
    output.mkdir(parents=True)
    screen.write_json(output / "protocol.json", {
        "kind": "paired_frozen_development", "training_seed": 42, "checkpoint_steps": 40000,
        "training_run_id": registered["run_id"], "training_config_hash": runner.source_config_hash,
        "checkpoint_sha256": runner.checkpoint_hash, "actor_sha256": actor_hash,
        "runtime_manifest_sha256": screen.digest(runtime / "manifest.json"),
        "diagnostic_source_sha256": screen.digest(Path(__file__)),
        "historical_episodes_sha256": historical["raw_sha256"], "scenes": SCENES,
        "main_to_route": "0.10", "route_to_main": COEFFICIENTS,
        "deadline_window_inclusive_slots": DEADLINE_WINDOW_SLOTS,
        "decision_rule": "frozen_greedy_cpu_float32", "torch_version": str(torch.__version__),
        "bootstrap_unit": "paired_scene", "bootstrap_samples": 10000, "bootstrap_seed": 20261123,
    })
    print(f"Checkpoint and historical reference verified. Output: {output}", flush=True)

    environment = qmix_runner.U2UMECEnvironment

    class ObservedEnvironment(environment):
        def reset(self, *reset_args, **reset_kwargs):
            result = super().reset(*reset_args, **reset_kwargs)
            self.observations_for_probe = result.observations
            self.service_probe = EvaluationServiceTelemetryCollector(
                evaluation_run_id=diagnostic_id, method_id=METHOD, evaluation_seed=self.config.seed, episode_id=0)
            self.near_deadline = defaultdict(list)
            captured_environments.append(self)
            return result

        def step(self, proposals):
            before = snapshot_tasks(self.lifecycle.active_tasks())
            result = super().step(proposals)
            for task_id, decision in observe_near_deadline(
                    before, self.observations_for_probe, result.info, capacity_atoms, config.environment.slot_duration_s):
                self.near_deadline[task_id].append(decision)
            self.service_probe.observe_step(before=before, after=snapshot_tasks(self.lifecycle.tasks.values()),
                                            step_info=result.info)
            self.observations_for_probe = result.observations
            return result

    def reverse_input(donor, receiving):
        if coefficient == "0":
            return receiving
        adapter = runner.agent.main_cross_residual
        return receiving + float(coefficient) * adapter.projection(donor.detach()).tanh()

    arms = {}
    task_index = {}
    for coefficient in COEFFICIENTS:
        diagnostic_id = f"{runner.run_id}__{args.output_name}__reverse-{coefficient}"
        arm = output / f"reverse-{coefficient}"
        arm.mkdir()
        rows = []
        tasks_by_scene = {}
        with ExitStack() as stack:
            episodes = stack.enter_context((arm / "episodes.jsonl").open("x", encoding="utf-8"))
            tasks_file = stack.enter_context((arm / "tasks.jsonl").open("x", encoding="utf-8"))
            stack.enter_context(patch.object(qmix_runner, "U2UMECEnvironment", ObservedEnvironment))
            stack.enter_context(patch.object(torch.optim.Adam, "step", side_effect=AssertionError("No optimizer steps")))
            stack.enter_context(patch.object(QMIXTrainer, "train", side_effect=AssertionError("No training")))
            if coefficient != "0.10":
                stack.enter_context(patch.object(runner.agent.main_cross_residual, "forward", reverse_input))
            for seed, archived in zip(SCENES, reference, strict=True):
                captured_environments = []
                record = runner.episode(METHOD, seed).artifact_record(diagnostic_id)
                observed, = captured_environments
                tasks = observed.service_probe.task_records()
                validate_rows([record], [seed], METHOD)
                validate_pair([record], [archived])
                terminal_counts(tasks, record["metrics"])
                if coefficient == "0.10":
                    comparable = ("action_trace_sha256", "hidden_trace_sha256", "metrics", "invariants")
                    if any(record[key] != archived[key] for key in comparable):
                        differences = [key for key in comparable if record[key] != archived[key]]
                        raise ValueError(f"Historical 0.10 reference mismatch in scene {seed}: {differences}")
                identities = {}
                for task in tasks:
                    task_id = task["task_id"]
                    identities[task_id] = tuple(task[key] for key in (
                        "source_uav", "generation_slot", "deadline_slot", "input_bits", "required_cycles"))
                    write_line(tasks_file, {**task, "near_deadline_decisions": observed.near_deadline[task_id]})
                if coefficient != "0.10" and identities != task_index[seed]:
                    raise ValueError(f"Generated task identities differ at {seed}")
                tasks_by_scene[seed] = identities
                rows.append(record)
                write_line(episodes, record)
                episodes.flush()
                tasks_file.flush()
                counts = record["metrics"]
                print(f"reverse={coefficient} scene={seed} completed={counts['completed']}/{counts['generated']}", flush=True)

        if runner.agent.training or state_digest(runner.agent.state_dict()) != actor_hash:
            raise ValueError(f"Actor changed during arm {coefficient}")
        if coefficient == "0.10":
            task_index = tasks_by_scene
        arms[coefficient] = rows
        screen.write_json(arm / "validation.json", {
            "status": "PASS", "evaluation_run_id": diagnostic_id, "scenes": SCENES,
            "coefficient": coefficient, "historical_action_and_hidden_traces_matched": coefficient == "0.10",
            "episodes_sha256": screen.digest(arm / "episodes.jsonl"), "tasks_sha256": screen.digest(arm / "tasks.jsonl"),
            "metrics": screen.summarize(rows),
        })
        print(f"PASS reverse={coefficient}: {screen.summarize(rows)['completed']} completed", flush=True)

    if screen.digest(checkpoint) != runner.checkpoint_hash or screen.digest(historical_raw) != historical["raw_sha256"]:
        raise ValueError("Checkpoint or historical episodes changed during diagnostics")
    summary = [{"route_to_main": key, **screen.summarize(rows)} for key, rows in arms.items()]
    dashboard.mkdir(parents=True)
    screen.write_csv(dashboard / "model_summary.csv", summary)
    screen.write_csv(dashboard / "per_scene.csv", [
        {"route_to_main": key, "scene": row["evaluation_seed"], "external_trace_sha256": row["external_trace_sha256"],
         **row["metrics"]} for key, rows in arms.items() for row in rows
    ])
    screen.write_json(output / "validation.json", {
        "status": "PASS", "actual_evaluation_episodes": sum(map(len, arms.values())), "optimizer_updates": 0,
        "historical_baseline_reproduced": True, "checkpoint_sha256": runner.checkpoint_hash,
        "actor_sha256": actor_hash, "summary": summary, "paired_contrasts": paired_report(arms),
        "model_summary_sha256": screen.digest(dashboard / "model_summary.csv"),
        "per_scene_sha256": screen.digest(dashboard / "per_scene.csv"),
    })
    print(f"PASS: {output / 'validation.json'}", flush=True)


if __name__ == "__main__":
    main()
