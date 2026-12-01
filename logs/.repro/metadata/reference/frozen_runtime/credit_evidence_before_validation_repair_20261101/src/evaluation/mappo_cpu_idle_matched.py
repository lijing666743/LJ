"""Bounded 15-episode C counterpart to the existing D Idle intervention."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from ..artifacts import _filesystem_path
from ..config import load_run_config
from ..env.environment import U2UMECEnvironment
from ..models.qmix_continuation import state_digest
from .actor_loader import checkpoint_sha256
from .mappo_cpu_idle_intervention import (
    CPUJointLogitCapture, DIAGNOSTIC_METHOD_ID, INTERVENTION_RULE, STRUCTURAL_RULE,
    cpu_joint_score_tables, intervene_mappo_cpu_idle, native_cpu_pair,
)
from .metrics import build_episode_metrics
from .qmix_cpu_deadline_diagnostic import CPUDeadlineProbe
from .runner import FormalEvaluationRunner, _canonical_sha256, _proposal_record, _tensor_sha256
from .service_telemetry import EvaluationServiceTelemetryCollector, snapshot_tasks


AUDIT = Path("metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k")
OUTPUT = Path("logs/strong_baselines/diagnostics/ca_gat_mappo/cpu_idle_matched_40k_20261021")
SOURCES = {
    42: ("metadata/audits/c40k_progress/20261014_32k40k/C_40k_evaluation_config.json",
         "logs/C/seed42/checkpoint_progress/20261014_32k40k/40k"),
    43: ("metadata/audits/c_seed43_progress/20261015_seed43_4k40k/C43_40k_evaluation_config.json",
         "logs/C/seed43/checkpoint_progress/20261015_seed43_4k40k/40k"),
    44: ("metadata/audits/c_seed44_progress/20261015_seed44_4k40k/C44_40k_evaluation_config.json",
         "logs/C/seed44/checkpoint_progress/20261015_seed44_4k40k/40k"),
}


def read_json(path):
    return json.loads(_filesystem_path(Path(path)).read_text(encoding="utf-8"))


def sha(path):
    return checkpoint_sha256(_filesystem_path(Path(path)))


def write_new(path, value):
    target = _filesystem_path(Path(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def source_records(seed):
    config_path, root = SOURCES[seed]
    manifests = list(Path(root).rglob("evaluation_manifest.json"))
    if len(manifests) != 1:
        raise ValueError("ambiguous original C evaluation")
    manifest_path = manifests[0]
    manifest = read_json(manifest_path)
    records_path = manifest_path.with_name("episode_metrics.jsonl")
    rows = [json.loads(line) for line in _filesystem_path(records_path).read_text().splitlines()]
    controls = {r["evaluation_seed"]: r for r in rows if r["method_id"] == "ca_gat_mappo"}
    assert len(rows) == 20 and set(controls) == set(range(1042, 1047))
    assert sum(r["metrics"]["generated"] for r in controls.values()) == 605
    assert sum(r["metrics"]["completed"] for r in controls.values()) == {42: 412, 43: 391, 44: 370}[seed]
    return config_path, manifest_path, records_path, manifest, controls


def frozen_episode(runner, seed, control):
    config = replace(runner.config, seed=seed, launch_profile=None)
    env = U2UMECEnvironment(config)
    observations = env.reset().observations
    external = [runner._external_trace_record(env, phase="reset", arrival=None)]
    actor = runner.loaded_actor.actor
    hidden = actor.initial_hidden(1, device="cpu", dtype=torch.float32)
    hidden_hashes = [_tensor_sha256(hidden)]
    assert hidden_hashes[0] == control["hidden_trace_sha256"][0]
    probe = CPUDeadlineProbe(config.environment.uav_count, config.environment.slot_duration_s)
    collector = EvaluationServiceTelemetryCollector(evaluation_run_id=runner.evaluation_run_id,
        method_id=DIAGNOSTIC_METHOD_ID, evaluation_seed=seed, episode_id=seed-1041)
    actions, infos, events = [], [], []
    counts = Counter()
    first_override = None
    with CPUJointLogitCapture(actor.cpu_joint_scheduler) as capture:
        for slot in range(config.environment.episode_horizon):
            proposals, hidden, output = runner._actor_actions(observations, hidden)
            scores = capture.take()
            hidden_hashes.append(_tensor_sha256(hidden))
            if first_override is None:
                assert hidden_hashes[-1] == control["hidden_trace_sha256"][slot+1]
            actual, current = [], []
            for i, (obs, proposal) in enumerate(zip(observations, proposals)):
                mask = obs.action_masks
                pair = native_cpu_pair(scores[i], mask,
                    anti_starvation_mode=actor.cpu_joint_scheduler.anti_starvation_mode,
                    delta_t=config.environment.slot_duration_s)
                assert pair == (int(output.action_indices["cpu_queue"][0, 0, i]),
                                int(output.action_indices["cpu_frequency"][0, 0, i]))
                queues, frequencies = cpu_joint_score_tables(scores[i], mask)
                changed, event = intervene_mappo_cpu_idle(proposal, mask, scores[i],
                                                         config.environment.slot_duration_s)
                assert replace(changed, cpu_queue=proposal.cpu_queue,
                               cpu_frequency=proposal.cpu_frequency) == proposal
                assert mask.is_legal(changed)
                probe.decision(obs, changed, queues, frequencies)
                counts["native_cpu_decisions_checked"] += 1
                counts["backlogged_decisions"] += int(mask.cpu_queue_branch_active)
                counts["original_idle_backlogged"] += int(mask.cpu_queue_branch_active and pair[0] == 0)
                actual.append(changed)
                if event is not None:
                    if first_override is None:
                        first_override = slot
                    event.update(slot=slot, joint_policy_logits=scores[i],
                        original_proposal=_proposal_record(proposal), actual_proposal=_proposal_record(changed),
                        queue_domain=list(mask.cpu_queue_domain), frequency_domain=list(mask.cpu_frequency_domain),
                        queue_mask=mask.cpu_queue_mask.tolist(),
                        frequency_energy_mask=mask.cpu_frequency_energy_mask.tolist(),
                        deadline_context=[list(row) for row in mask.cpu_deadline_context])
                    current.append(event)
                    counts["overrides"] += 1
            before = snapshot_tasks(env.lifecycle.tasks.values())
            step = env.step(tuple(actual))
            collector.observe_step(before=before, after=snapshot_tasks(env.lifecycle.tasks.values()),
                                   step_info=step.info)
            probe.settlement(step.info)
            for event in current:
                service = next(row for row in step.info["service"]["cpu"]
                               if row["executor_uav"] == event["uav_id"])
                event["actual_cpu_service"] = dict(service)
                counts["positive_service_overrides"] += int(service["service_cycles"] > 0)
                assert service["service_cycles"] > 0
                events.append(event)
            infos.append(step.info)
            actions.append(tuple(_proposal_record(p) for p in actual))
            external.append(runner._external_trace_record(env,
                phase=f"slot_{int(step.info['slot'])}_complete", arrival=step.info["arrival"]))
            if step.terminated or step.truncated:
                assert slot == config.environment.episode_horizon - 1
                break
            observations = step.observations
    assert not actor.cpu_joint_scheduler._forward_hooks
    env.assert_invariants()
    result = build_episode_metrics(method_id=DIAGNOSTIC_METHOD_ID, evaluation_seed=seed,
        environment=env, slot_infos=infos, action_trace=tuple(actions),
        action_trace_sha256=_canonical_sha256(tuple(actions)), external_trace=tuple(external),
        external_trace_sha256=_canonical_sha256(tuple(external)), hidden_trace_sha256=tuple(hidden_hashes))
    assert result.external_trace_sha256 == control["external_trace_sha256"]
    assert result.metrics["generated"] == control["metrics"]["generated"]
    probe_result = probe.finish(env, result.metrics)
    probe_result["policy_logit_margins"] = probe_result.pop("q_margins")
    return {"schema": "c_cpu_idle_matched_scene.v1", "rule": INTERVENTION_RULE,
        "structural_rule": STRUCTURAL_RULE, "network_updates": 0, "shadow_steps": 0,
        "control": control, "intervention": result.artifact_record(runner.evaluation_run_id),
        "counts": dict(counts), "first_override_slot": first_override,
        "unchanged_hidden_prefix_verified": True, "shared_external_trace_verified": True,
        "cpu_probe": probe_result, "events": events,
        "task_outcomes": list(collector.task_records())}


def run():
    torch.set_num_threads(1)
    protected = {}
    for root in (Path("src"), Path("experiments")):
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".json"}:
                protected[str(path)] = sha(path)
    sources = {}
    for seed in SOURCES:
        cp, mp, rp, manifest, controls = source_records(seed)
        for path in (cp, mp, rp, manifest["source_checkpoint_path"]):
            protected[str(path)] = sha(path)
        assert protected[manifest["source_checkpoint_path"]] == manifest["source_checkpoint_sha256"]
        sources[seed] = (cp, manifest, controls)
        for scene in controls:
            if _filesystem_path(OUTPUT / f"seed{seed}/step_040000_scene_{scene}.json").exists():
                raise FileExistsError("diagnostic scene already exists; inspect before reusing")
    write_new(AUDIT / "01_preflight.json", {"schema": "c_cpu_idle_preflight.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "rule": INTERVENTION_RULE,
        "structural_rule": STRUCTURAL_RULE, "new_episodes": 15, "new_environment_steps": 7500,
        "network_updates": 0, "shadow_steps": 0, "protected": protected,
        "adapter_tests": {"passed": 12, "sha256": sha(AUDIT / "adapter_tests.xml")},
        "boundary": "Frozen inference variant; no learned score replacement; Route/TX follow normal feedback."})
    runs = []
    with ExitStack() as stack:
        for name in ("Adam", "AdamW", "SGD", "RMSprop"):
            stack.enter_context(patch.object(torch.optim, name,
                side_effect=AssertionError("optimizer construction forbidden")))
        for seed, (config_path, manifest, controls) in sources.items():
            print(json.dumps({"training_seed": seed, "status": "loading_original_C_actor"}), flush=True)
            config = load_run_config(config_path)
            runner = FormalEvaluationRunner(config, manifest["source_checkpoint_path"],
                evaluation_device="cpu", collect_route_telemetry=False,
                collect_service_telemetry=True, development_checkpoint=True)
            assert runner.evaluation_run_id == manifest["evaluation_run_id"]
            assert runner.evaluation_config_sha256 == manifest["evaluation_config_sha256"]
            actor = runner.loaded_actor.actor
            assert not actor.training and all(not p.requires_grad for p in actor.parameters())
            before = state_digest(dict(actor.state_dict()))
            files = []
            totals = Counter()
            for scene, control in sorted(controls.items()):
                record = frozen_episode(runner, scene, control)
                record.update(training_seed=seed, training_steps=40000,
                              source_checkpoint_sha256=runner.loaded_actor.source_checkpoint_sha256)
                target = OUTPUT / f"seed{seed}/step_040000_scene_{scene}.json"
                write_new(target, record)
                files.append({"path": str(target), "sha256": sha(target)})
                totals.update({key: record["intervention"]["metrics"][key]
                               for key in ("generated", "completed", "total_energy_j")})
                print(json.dumps({"training_seed": seed, "scene": scene,
                    "status": "scene_completed", "completed": record["intervention"]["metrics"]["completed"],
                    "original_completed": control["metrics"]["completed"],
                    "overrides": record["counts"].get("overrides", 0)}), flush=True)
            assert state_digest(dict(actor.state_dict())) == before
            assert sha(manifest["source_checkpoint_path"]) == manifest["source_checkpoint_sha256"]
            runs.append({"seed": seed, "actor_and_checkpoint_unchanged": True, "scenes": files})
            print(json.dumps({"training_seed": seed, "status": "seed_completed", **dict(totals)}), flush=True)
            del runner, actor
    assert all(sha(path) == digest for path, digest in protected.items())
    write_new(AUDIT / "02_execution_check.json", {"schema": "c_cpu_idle_execution.v1",
        "status": "PASS", "runs": runs, "new_episodes": 15, "new_environment_steps": 7500,
        "network_updates": 0, "shadow_steps": 0, "protected_inputs_unchanged": True,
        "checked_at_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    run()
