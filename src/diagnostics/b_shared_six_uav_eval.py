"""Paired frozen CPU scheduling comparison on a six-UAV D-Shared checkpoint."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
import runpy
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import b_cpu_queue_rules as broad
import cpu_edf_factorial as factorial


ORIGINAL, DIRECT, MARGIN = ARMS = ("original", "direct_edf", "margin_only")
SCREEN_PATH = Path(__file__).resolve().parents[1] / "evaluation/cfc_qmix_complexity.py"
BACKGROUND_FIELDS = factorial.frozen.TASK_FIELDS
METRICS = ("generated", "completed", "expired", "truncated", "completed_task_e2e_delay_s",
           "tx_energy_j", "cpu_energy_j", "total_energy_j", "energy_per_completed_task_j")


def select(arm, proposal, mask, scores, support, delta_t, heads):
    if arm == DIRECT:
        return broad.choose_queue("edf", proposal, mask, scores, support, delta_t, heads)
    if arm == MARGIN:
        return factorial.choose_queue(proposal, mask, scores, support, delta_t, heads, None,
                                      local_only=False, margin_only=True)
    if arm == ORIGINAL:
        return proposal, None
    raise ValueError(f"Unknown CPU selection policy: {arm}")


def evaluation_runner(base, checkpoint, seeds):
    from src.evaluation import qmix_runner

    screen = runpy.run_path(str(SCREEN_PATH))
    config = screen["evaluation_config"](base, seeds)
    config.validate()
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu",
                                              expected_training_steps=base.training.qmix.max_training_environment_steps)
    contract = screen["identity"](screen["environment_contract"](config))
    return screen, runner, contract


def run_group(screen, runner, contract, scene, warmup):
    from src.evaluation import qmix_runner
    from src.models.qmix_trainer import QMIXTrainer
    import torch

    observed, times, changes = [], [], Counter()
    native_actions = runner.agent.actions
    native_encode = runner.adapter.encode_step
    period = runner.config.environment.slot_duration_s
    arm = ORIGINAL
    started = 0

    class RecordedEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, config):
            super().__init__(config)
            observed.append(self)

    def encode(*args, **kwargs):
        nonlocal started
        started = perf_counter_ns()
        return native_encode(*args, **kwargs)

    def actions(batch, hidden, contracts):
        result = native_actions(batch, hidden, contracts)
        if arm != ORIGINAL:
            env, = observed
            scores = result.credit_values["cpu_atom_scores"][0, 0].tolist()
            support = result.credit_values["cpu_support"][0, 0].tolist()
            proposals = []
            for proposal, mask, q, allowed in zip(result.proposals[0][0], contracts[0][0], scores, support, strict=True):
                heads = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
                chosen, event = select(arm, proposal, mask, q, allowed, period, heads)
                if isinstance(event, dict):
                    original = "local" if proposal.cpu_queue == mask.uav_id else "remote"
                    target = "local" if chosen.cpu_queue == mask.uav_id else "remote"
                    changes[f"{original}_to_{target}"] += 1
                proposals.append(chosen)
            result = replace(result, proposals=((tuple(proposals),),))
        times.append(perf_counter_ns() - started)
        return result

    outcomes = {}
    with (patch.object(qmix_runner, "U2UMECEnvironment", RecordedEnvironment),
          patch.object(runner.adapter, "encode_step", new=encode),
          patch.object(runner.agent, "actions", new=actions),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        for arm in ARMS:
            observed.clear()
            times.clear()
            changes.clear()
            episode = runner.episode(runner.config.method_id, scene)
            row = episode.artifact_record(f"{runner.run_id}__six_uav_b__{arm}")
            env, = observed
            row.update(arm=arm, environment_contract_sha256=contract,
                       arrival_trace_sha256=screen["identity"]([slot["arrival"] for slot in episode.external_trace]),
                       tasks=[task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())],
                       queue_changes=dict(changes), decision_times_ns=times[warmup:])
            if len(times) != runner.config.environment.episode_horizon:
                raise ValueError("The complete decision path must run once per slot")
            outcomes[arm] = row
    verify_group(screen, outcomes, scene, runner.config.environment.episode_horizon, contract, warmup)
    return outcomes


def verify_group(screen, outcomes, scene, horizon, contract, warmup):
    if tuple(outcomes) != ARMS:
        raise ValueError("A six-UAV scene must contain exactly the three approved policies")
    original = outcomes[ORIGINAL]
    for arm, row in outcomes.items():
        if (row["arm"], row["evaluation_seed"], row["episode_horizon"], row["environment_contract_sha256"]) != (
                arm, scene, horizon, contract):
            raise ValueError("A frozen row has a different scene or environment contract")
        for key in ("external_trace_sha256", "arrival_trace_sha256"):
            if row[key] != original[key]:
                raise ValueError(f"Paired policies have different {key}")
        metrics = screen["record_metrics"](row)
        if len(row["tasks"]) != metrics["generated"] or len(row["decision_times_ns"]) != horizon - warmup:
            raise ValueError("Tasks or decision timings do not cover the registered evaluation")
        outcomes_count = Counter(task["outcome"] for task in row["tasks"])
        if any(outcomes_count[tag] != metrics[key] for tag, key in (
                ("done", "completed"), ("expired", "expired"), ("truncated", "truncated"))):
            raise ValueError("Task outcomes do not reconcile with episode metrics")
        for first, second in zip(original["tasks"], row["tasks"], strict=True):
            if any(first[key] != second[key] for key in BACKGROUND_FIELDS):
                raise ValueError("Task identity or exogenous attributes changed")
        if (row["action_trace_sha256"] != original["action_trace_sha256"]) != bool(row["queue_changes"]):
            raise ValueError("Traced actions do not reconcile with CPU overrides")


def publish(screen, records, plan, base, identity, output):
    from src.artifacts import atomic_write_text_group

    subjects = {arm: [group[arm] for group in records.values()] for arm in ARMS}
    counts = np.array([entry["metrics"]["generated"] for entry in subjects[ORIGINAL]])
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(len(counts),
                                                                 size=(plan["bootstrap_draws"], len(counts)))
    paired = ((DIRECT, ORIGINAL), (MARGIN, ORIGINAL), (MARGIN, DIRECT))
    period_ms = base.environment.slot_duration_s * 1000
    rows = []
    for scene, group in records.items():
        row = {"evaluation_seed": scene, "external_trace_sha256": group[ORIGINAL]["external_trace_sha256"]}
        for arm, episode in group.items():
            row.update({f"{arm}_{key}": episode["metrics"][key] for key in METRICS})
            row[f"{arm}_queue_changes"] = sum(episode["queue_changes"].values())
        for after, before in paired:
            label = f"{after}_minus_{before}"
            delays = [period_ms * (a["completion_slot"] - b["completion_slot"])
                      for a, b in zip(group[after]["tasks"], group[before]["tasks"], strict=True)
                      if a["outcome"] == b["outcome"] == "done"]
            row[f"{label}_common_n"] = len(delays)
            row[f"{label}_common_ms_sum"] = sum(delays)
        rows.append(row)

    def vector(key):
        return np.array([row[key] for row in rows])

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    contrasts = {}
    for after, before in paired:
        label = f"{after}_minus_{before}"
        delta = vector(f"{after}_completed") - vector(f"{before}_completed")
        n = vector(f"{label}_common_n")
        delay = vector(f"{label}_common_ms_sum")
        sampled_n = n[draws].sum(axis=1)
        valid = sampled_n > 0
        contrasts[label] = {
            "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / counts.sum()),
            "paired_scene_interval_95_pp": interval(100 * delta[draws].sum(axis=1) / counts[draws].sum(axis=1)),
            "paired_scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "common_completed": int(n.sum()),
            "common_delay_delta_ms": float(delay.sum() / n.sum()) if n.sum() else None,
            "common_delay_interval_95_ms": interval(delay[draws].sum(axis=1)[valid] / sampled_n[valid]) if valid.any() else None,
        }

    pooled = {}
    for arm, episodes in subjects.items():
        times = np.array([value for row in episodes for value in row["decision_times_ns"]]) / 1e6
        pooled[arm] = {**screen["summarize"](episodes),
                       "tx_energy_j": math.fsum(row["metrics"]["tx_energy_j"] for row in episodes),
                       "cpu_energy_j": math.fsum(row["metrics"]["cpu_energy_j"] for row in episodes),
                       "decision_time_p50_ms": float(np.quantile(times, 0.5)),
                       "decision_time_p95_ms": float(np.quantile(times, 0.95)), "timed_decisions": int(times.size)}
    csv_text = broad.matched.PAIRED.csv_text(rows)
    report = {**identity, "status": "PASS", "training_seed": base.seed, "training_updates": 0, "exploration": False,
              "evaluated_episodes": len(records) * len(ARMS), "pooled": pooled, "contrasts": contrasts,
              "by_scene_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest()}
    atomic_write_text_group(((output("evaluation_by_scene.csv"), csv_text),
                             (output("evaluation_summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name="six-UAV B CPU scheduling frozen evaluation")
    print(f"Six-UAV B: {report['evaluated_episodes']} frozen episodes verified", flush=True)


def evaluate(plan, base, checkpoint, identity, output):
    from src.models.qmix_continuation import state_digest
    import torch

    torch.set_num_threads(1)
    seeds = tuple(plan["evaluation_seeds"])
    warmup = plan["timing_warmup_slots_per_episode"]
    horizon = base.environment.episode_horizon
    screen, runner, contract = evaluation_runner(base, checkpoint, seeds)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != base.seed or runner.source_config_hash != base.config_hash
            or runner.checkpoint_hash != identity["checkpoint_sha256"] or runner.agent.training
            or any(param.requires_grad for param in runner.agent.parameters())):
        raise ValueError("The frozen six-UAV checkpoint does not match the registered training")
    columns = {**identity, "actor_sha256": actor, "environment_contract_sha256": contract}
    index_path = output("evaluation_summary.json")
    if index_path.exists():
        raise FileExistsError("The paired frozen summary has already been saved")
    parts = sorted(index_path.parent.glob(output("evaluation_part_*.jsonl").name))
    records = {}
    for part in parts:
        with part.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                scene = row["scene"]
                if scene in records or row["identity"] != columns:
                    raise ValueError("An existing frozen part has a repeated scene or a different identity")
                verify_group(screen, row["arms"], scene, horizon, contract, warmup)
                records[scene] = row["arms"]
    if tuple(records) != seeds[:len(records)]:
        raise ValueError("Saved scenes must be a prefix of the registered list")
    if len(records) < len(seeds):
        part = output(f"evaluation_part_{len(parts)+1:02d}.jsonl")
        with part.open("x", encoding="utf-8", newline="\n") as stream:
            for scene in seeds[len(records):]:
                group = run_group(screen, runner, contract, scene, warmup)
                stream.write(json.dumps({"scene": scene, "identity": columns, "arms": group}, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                records[scene] = group
                print(f"Six-UAV B paired scene {len(records)}/{len(seeds)} verified", flush=True)
        parts.append(part)
    if state_digest(runner.agent.state_dict()) != actor:
        raise ValueError("The frozen actor changed during evaluation")
    digests = {part.name: factorial.digest(part) for part in parts}
    publish(screen, records, plan, base, {**columns, "parts_sha256": digests}, output)
