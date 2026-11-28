"""Run one pinned LW policy and record read-only task and Route telemetry."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding="utf-8-sig"))
    args.runtime = args.runtime.resolve()
    if "src" in sys.modules:
        raise RuntimeError("The evaluator must start in its own runtime")
    sys.path.insert(0, str(args.runtime))

    import torch
    from src.config import load_run_config
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation import qmix_runner
    from src.evaluation.cfc_qmix_lw_report import evaluation_target
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer
    if not Path(qmix_runner.__file__).resolve().is_relative_to(args.runtime):
        raise ValueError("Scientific imports escaped the pinned runtime")
    torch.set_num_threads(1)

    checkpoint = Path(record["checkpoint_path"])
    source = load_run_config(record["snapshot"])
    seeds = tuple(record["seeds"])
    if seeds != screen.SCREEN_SEEDS:
        raise ValueError("Unregistered LW evaluation scenarios")
    if (source.config_hash, source.seed, source.training.qmix.c_feature_backbone_mode,
            source.training.qmix.max_training_environment_steps, screen.digest(checkpoint)) != (
            record["config_hash"], 42, record["backbone"], 40000, record["checkpoint_sha256"]):
        raise ValueError("Training checkpoint source differs from the registered LW 40k identity")
    cfg = evaluation_target(source, "LW", seeds)
    runner = qmix_runner.QMIXEvaluationRunner(cfg, checkpoint, device="cpu", expected_training_steps=40000)
    if runner.checkpoint_hash != record["checkpoint_sha256"] or any(
        p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32 for p in runner.agent.parameters()
    ):
        raise ValueError("The evaluation actor is outside the frozen CPU contract")
    contract = screen.identity(screen.environment_contract(cfg))
    actor_before = state_digest(runner.agent.state_dict())
    action_call = runner.agent.actions
    extractor = runner.agent.backbone.route_decoder.physical_extractor
    native_environment = qmix_runner.U2UMECEnvironment
    margin_memory = hasattr(runner.agent, "route_memory_observer")
    raw = args.output.with_suffix(".jsonl")
    proof = args.output.with_name(args.output.name + "_validation.json")
    screen_check_fields = ("external_trace_sha256", "action_trace_sha256", "hidden_trace_sha256", "metrics")

    class Trace:
        def __init__(self):
            self.env = None
            self.margin = None
            self.memory = None
            self.near_ids = set()
            self.decisions = []
            self.available_gate = []

        def observe_gate(self, step, inputs, shift, update, previous, hidden):
            if step != 0 or inputs.features.shape[:2] != (1, 1):
                raise ValueError("Closed-loop trace requires one actor slot at a time")
            self.memory = (shift[0, :, 0].tolist(), update[0].mean(-1).tolist(),
                           torch.linalg.vector_norm(hidden[0] - previous[0], dim=-1).tolist())

        def actions(self, batch, hidden, contracts):
            relation = extractor.extract(batch.self_features, batch.neighbor_public_features, batch.edge_features)
            mask = batch.action_masks["route"]
            legal = torch.cat((mask[..., 1:2], mask[..., 3:]), dim=-1)
            valid = legal & relation.raw["service_valid"]
            self.margin = (
                relation.node_ids.tolist(), valid[0, 0].tolist(),
                relation.raw["slack_margin_s"][0, 0].tolist(),
            )
            self.memory = None
            return action_call(batch, hidden, contracts)

        def capture(self, env, proposals):
            if self.margin is None:
                raise ValueError("Evaluation environment step has no actor trace")
            self.env = env
            self.near_ids.update(task.task_id for task in env.lifecycle.active_tasks()
                                 if 1 <= task.deadline_slot - env.slot + 1 <= 3)
            node_ids, valid, seconds = self.margin
            for obs, action in zip(env.current_observations, proposals, strict=True):
                head = obs.private_queues.unbound
                if not obs.action_masks.route_branch_active or head.head_task_id < 0:
                    continue
                i = obs.uav_id
                route = action.route
                selected = i if route == "local" else route if isinstance(route, int) else None
                supported = {node: seconds[i][j] for j, node in enumerate(node_ids[i]) if valid[i][j]}
                yes = any(value >= 0 for value in supported.values())
                no = any(value < 0 for value in supported.values())
                group = "mixed" if yes and no else "all_feasible" if yes else "all_late" if no else "missing"
                row = {
                    "slot": env.slot, "uav": i, "task_id": head.head_task_id,
                    "deadline_remaining_slots": env.lifecycle.tasks[head.head_task_id].deadline_slot - env.slot + 1,
                    "action": "remote" if isinstance(route, int) else route,
                    "selected_node": selected, "selected_margin_s": supported.get(selected),
                    "service_group": group, "valid_candidate_margins_s": supported,
                }
                if self.memory is not None:
                    row.update(update_shift=self.memory[0][i], retain_weight_mean=self.memory[1][i],
                               route_state_change_l2=self.memory[2][i])
                    if supported:
                        self.available_gate.append(self.memory[0][i])
                self.decisions.append(row)

        def terminal(self, metrics):
            tasks = [task.snapshot() for _, task in sorted(self.env.lifecycle.tasks.items())]
            outcomes = Counter(task["outcome"] for task in tasks)
            if (len(tasks), outcomes["done"], outcomes["expired"], outcomes["truncated"]) != (
                metrics["generated"], metrics["completed"], metrics["expired"], metrics["truncated"]
            ):
                raise ValueError("Task records disagree with canonical evaluation metrics")
            for task in tasks:
                task["active_in_last_three_slots"] = task["task_id"] in self.near_ids
            final = {task["task_id"]: task["outcome"] for task in tasks}
            for row in self.decisions:
                row["eventual_outcome"] = final[row["task_id"]]
            return tasks

    historic = {}
    if record.get("historical_raw"):
        previous = Path(record["historical_raw"])
        if screen.digest(previous) != record["historical_raw_sha256"]:
            raise ValueError("Historical evaluation changed before comparison")
        historic = {row["evaluation_seed"]: row for row in
                    (json.loads(line) for line in previous.read_text(encoding="utf-8").splitlines())}
        if set(historic) != set(seeds):
            raise ValueError("Historical evaluation does not cover exactly the registered scenarios")

    if raw.exists() or proof.exists():
        raise FileExistsError("Evaluation batch is immutable")
    bridges = []
    with raw.open("x", encoding="utf-8", newline="\n") as stream, \
            patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Evaluation cannot optimize")), \
            patch.object(QMIXTrainer, "train", side_effect=AssertionError("Evaluation cannot train")):
        for seed in seeds:
            trace = Trace()

            class ObservedEnvironment(native_environment):
                def step(self, proposals):
                    trace.capture(self, proposals)
                    return super().step(proposals)

            if margin_memory:
                runner.agent.route_memory_observer = trace.observe_gate
            with patch.object(qmix_runner, "U2UMECEnvironment", ObservedEnvironment), \
                    patch.object(runner.agent, "actions", trace.actions):
                row = screen.run_episode(runner, cfg, record["model"], "LW", seed, contract)
            row["tasks"] = trace.terminal(row["metrics"])
            row["route_decisions"] = trace.decisions
            if historic:
                matches = [field for field in screen_check_fields if row[field] == historic[seed][field]]
                if "external_trace_sha256" not in matches:
                    raise ValueError("Baseline environment differs from the archived evaluation")
                bridges.append({"seed": seed, "matched_fields": matches})
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f'{record["model"]} LW {seed} {row["metrics"]["completed"]}/{row["metrics"]["generated"]}', flush=True)
    if margin_memory:
        runner.agent.route_memory_observer = None
    if runner.agent.training or state_digest(runner.agent.state_dict()) != actor_before or screen.digest(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Weights or source checkpoint changed during the frozen evaluation")
    screen.write_json(proof, {
        "status": "PASS", "model": record["model"], "episodes": len(seeds),
        "source_config_hash": source.config_hash, "checkpoint_sha256": runner.checkpoint_hash,
        "actor_sha256": actor_before, "raw": str(raw), "raw_sha256": screen.digest(raw),
        "training_steps": 0, "network_updates": 0, "exploration": False,
        "historical_bridge": bridges, "gate_telemetry": margin_memory,
    })


if __name__ == "__main__":
    main()
