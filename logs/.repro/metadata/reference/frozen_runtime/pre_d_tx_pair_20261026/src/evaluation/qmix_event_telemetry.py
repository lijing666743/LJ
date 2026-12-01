"""Passive Route Q and factual task/service records for event-off evaluation."""
from __future__ import annotations

import math

from .service_telemetry import EvaluationServiceTelemetryCollector, snapshot_tasks


class EventEvaluationTelemetry:
    """Observe existing tensors and transitions without model/RNG calls."""

    def __init__(self, config, *, method_id, evaluation_seed, evaluation_run_id=None):
        self.config = config
        self.identity = {"evaluation_run_id": evaluation_run_id or config.run_id,
                         "method_id": method_id, "evaluation_seed": int(evaluation_seed)}
        self.service = EvaluationServiceTelemetryCollector(**self.identity, episode_id=0)
        self.routes = []
        self.before = None
        self.last_metrics = None
        self.slot_count = 0

    def before_step(self, *, environment, observations, proposals, output):
        if self.before is not None:
            raise ValueError("unpaired telemetry before_step")
        self.before = snapshot_tasks(environment.lifecycle.tasks.values())
        values = output.credit_values["route"][0, 0].detach().cpu().tolist()
        indices = output.indices["route"][0, 0].detach().cpu().tolist()
        for observation, proposal, scores, selected in zip(observations, proposals, values, indices, strict=True):
            mask = observation.action_masks
            if not mask.route_branch_active:
                continue
            legal = [bool(value) for value in mask.route_mask]
            if len(legal) != len(scores) or not legal[selected]:
                raise ValueError("telemetry selected Route is illegal")
            if any(not math.isfinite(score) for score, allowed in zip(scores, legal) if allowed):
                raise ValueError("nonfinite legal Route Q in frozen evaluation")
            alternatives = [score for index, (score, allowed) in enumerate(zip(scores, legal))
                            if allowed and index != selected]
            task_id = int(observation.private_queues.unbound.head_task_id)
            self.routes.append({**self.identity, "slot": int(environment.slot),
                "source_uav": int(observation.uav_id), "task_id": task_id,
                "route": proposal.route, "chosen_index": int(selected),
                "legal_mask": legal,
                "route_q": [float(score) if math.isfinite(score) else None for score in scores],
                "chosen_q": float(scores[selected]),
                "chosen_minus_best_alternative_q": None if not alternatives else float(scores[selected] - max(alternatives)),
                "score_semantics": "raw_Q_not_probability"})

    def observe_step(self, *, environment, result):
        if self.before is None:
            raise ValueError("telemetry step lacks before state")
        self.service.observe_step(before=self.before,
            after=snapshot_tasks(environment.lifecycle.tasks.values()), step_info=result.info)
        self.before = None
        self.last_metrics = environment.metrics.snapshot()
        self.slot_count += 1

    def to_record(self):
        if self.before is not None or self.last_metrics is None:
            raise ValueError("telemetry episode is incomplete")
        tasks = self.service.task_records()
        counts = {outcome: sum(row["final_status"] == outcome for row in tasks)
                  for outcome in ("DONE", "EXPIRED", "TRUNCATED")}
        metrics = self.last_metrics
        if (len(tasks) != metrics["generated_task_count"]
                or counts["DONE"] != metrics["completed_task_count"]
                or sum(counts.values()) != len(tasks)):
            raise ValueError("telemetry task outcomes do not conserve terminal metrics")
        cpu = math.fsum(row["cpu_energy_j"] for row in self.service.cpu_slots)
        # A link can serve several tasks in one slot. Count its energy once.
        tx_by_link = {}
        for row in self.service.tx_slots:
            key = row["slot"], row["uav_id"]
            if key in tx_by_link and tx_by_link[key] != row["tx_energy_j"]:
                raise ValueError("inconsistent repeated link debit")
            tx_by_link[key] = row["tx_energy_j"]
        tx = math.fsum(tx_by_link.values())
        if not math.isclose(cpu + tx, metrics["total_active_energy_j"], abs_tol=1e-9):
            raise ValueError("telemetry CPU/TX energy does not conserve metrics")
        return {"schema": "qmix_event_off_factual_telemetry.v1", **self.identity,
                "route_event_supervision_mode": "event_q_off_v1",
                "network_updates": 0, "slots": self.slot_count,
                "generated": len(tasks), "outcomes": counts,
                "route_active_decisions": len(self.routes),
                "unique_route_tasks": len({(row["source_uav"], row["task_id"]) for row in self.routes}),
                "local_bindings": sum(row["route"] == "local" for row in self.routes),
                "defer_decisions": sum(row["route"] == "defer" for row in self.routes),
                "remote_bindings": sum(isinstance(row["route"], int) for row in self.routes),
                "cpu_energy_j": cpu, "tx_energy_j": tx,
                "tasks": tasks, "route_decisions": self.routes,
                "cpu_slots": self.service.cpu_slots, "tx_slots": self.service.tx_slots,
                "boundary": "Passive new event-off frozen records; no recovered historical event-on behavior"}


def validate_event_telemetry(telemetry_records, episode_records):
    """Compare saved passive records with independently built episode metrics."""
    learned = {row["evaluation_seed"]: row for row in episode_records
               if row["method_id"] == "c_feature_credit_qmix"}
    if (len(telemetry_records) != len(learned)
            or len({row["evaluation_seed"] for row in telemetry_records}) != len(learned)
            or {row["evaluation_seed"] for row in telemetry_records} != set(learned)):
        raise ValueError("event telemetry scene coverage differs")
    tasks = decisions = 0
    for row in telemetry_records:
        expected = learned[row["evaluation_seed"]]
        metrics = expected["metrics"]
        if (row["schema"] != "qmix_event_off_factual_telemetry.v1"
                or row["method_id"] != expected["method_id"]
                or row["evaluation_run_id"] != expected["evaluation_run_id"]
                or row["route_event_supervision_mode"] != "event_q_off_v1"
                or row["network_updates"] != 0 or row["slots"] != expected["episode_horizon"]
                or row["generated"] != metrics["generated"]
                or len(row["tasks"]) != metrics["generated"]):
            raise ValueError("event telemetry source or episode accounting differs")
        if any(row.get(field) != expected[field] for field in
               ("action_trace_sha256", "external_trace_sha256", "hidden_trace_sha256")):
            raise ValueError("event telemetry action/external/hidden trace identity differs")
        task_keys = {(task["source_uav"], task["task_id"]) for task in row["tasks"]}
        if len(task_keys) != len(row["tasks"]):
            raise ValueError("event telemetry duplicate task identity")
        decision_keys = set()
        for decision in row["route_decisions"]:
            key = decision["slot"], decision["source_uav"]
            if (key in decision_keys or type(decision["slot"]) is not int
                    or not 0 <= decision["slot"] < row["slots"]
                    or (decision["source_uav"], decision["task_id"]) not in task_keys
                    or any(decision[field] != row[field] for field in
                           ("evaluation_run_id", "evaluation_seed", "method_id"))):
                raise ValueError("event telemetry Route/task/source identity differs")
            decision_keys.add(key)
            scores, legal, chosen = decision["route_q"], decision["legal_mask"], decision["chosen_index"]
            if (type(chosen) is not int or len(scores) != len(legal) or not 0 <= chosen < len(scores)
                    or not legal[chosen] or decision["score_semantics"] != "raw_Q_not_probability"
                    or any(score is None or not math.isfinite(score)
                           for score, allowed in zip(scores, legal) if allowed)
                    or scores[chosen] != decision["chosen_q"]):
                raise ValueError("event telemetry chosen Route Q/legal mask differs")
            alternatives = [score for index, (score, allowed) in enumerate(zip(scores, legal))
                            if allowed and index != chosen]
            margin = None if not alternatives else scores[chosen] - max(alternatives)
            if decision["chosen_minus_best_alternative_q"] != margin:
                raise ValueError("event telemetry Route Q margin differs")
        for outcome, field in (("DONE", "completed"), ("EXPIRED", "expired"), ("TRUNCATED", "truncated")):
            if row["outcomes"][outcome] != metrics[field] or sum(
                    task["final_status"] == outcome for task in row["tasks"]) != metrics[field]:
                raise ValueError("event telemetry task outcome differs")
        if any(not math.isclose(row[field], metrics[field], abs_tol=1e-9)
               for field in ("cpu_energy_j", "tx_energy_j")):
            raise ValueError("event telemetry energy differs from episode metrics")
        if (row["route_active_decisions"] != len(row["route_decisions"])
                or row["route_active_decisions"] != row["local_bindings"] + row["defer_decisions"] + row["remote_bindings"]):
            raise ValueError("event telemetry Route decision accounting differs")
        if row["unique_route_tasks"] != len({(item["source_uav"], item["task_id"])
                                             for item in row["route_decisions"]}):
            raise ValueError("event telemetry unique Route task count differs")
        tasks += row["generated"]
        decisions += row["route_active_decisions"]
    return {"status": "PASS", "episodes": len(telemetry_records), "tasks": tasks,
            "route_decisions": decisions, "network_updates": 0,
            "source_task_outcome_and_energy_match": True}
