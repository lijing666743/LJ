"""Add one frozen LLF episode per scene to the accepted six-UAV B comparison."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import b_shared_six_uav_eval as batch


ROOT = Path(__file__).resolve().parents[2]
PREFIX = "b_shared_six_uav_b_seed42_40k_20261130_llf"
LLF = "llf"


def output(suffix):
    return ROOT / "logs" / f"{PREFIX}_{suffix}"


def read_reference(screen, contract, warmup, horizon, scenes, previous, training):
    records = {}
    for name, expected in previous["parts_sha256"].items():
        path = training.LOGS / name
        if training.digest(path) != expected:
            raise ValueError(f"Reference evaluation part changed: {name}")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                scene = row["scene"]
                if scene in records or any(previous[key] != value for key, value in row["identity"].items()):
                    raise ValueError(f"Reference scene or actor identity changed: {scene}")
                batch.verify_group(screen, row["arms"], scene, horizon, contract, warmup)
                records[scene] = row["arms"]
    if tuple(records) != scenes:
        raise ValueError("Reference records must match all registered scenes")
    return records


def verify_llf(screen, runner, contract, scene, warmup, reference, row):
    paired = {batch.ORIGINAL: reference, LLF: row}
    with patch.object(batch, "ARMS", tuple(paired)):
        batch.verify_group(screen, paired, scene, runner.config.environment.episode_horizon, contract, warmup)


def run_llf(screen, runner, contract, scene, warmup, reference):
    verify_group = batch.verify_group

    def select(arm, proposal, mask, scores, support, delta_t, heads):
        if arm != LLF:
            raise ValueError("Only LLF should run in this addendum")
        return batch.broad.choose_queue(LLF, proposal, mask, scores, support, delta_t, heads)

    def verify(screen, outcomes, scene, horizon, contract, warmup):
        paired = {batch.ORIGINAL: reference, LLF: outcomes[LLF]}
        with patch.object(batch, "ARMS", tuple(paired)):
            verify_group(screen, paired, scene, horizon, contract, warmup)

    # Keep the original runner and its timing hooks, and pair against the saved
    # model-only row in the validator so the three accepted arms are never run again.
    with (patch.object(batch, "ARMS", (LLF,)),
          patch.object(batch, "select", new=select),
          patch.object(batch, "verify_group", new=verify)):
        return batch.run_group(screen, runner, contract, scene, warmup)[LLF]


def summarize(screen, plan, previous, references, addition, period_ms):
    rows = []
    for scene, baseline in references.items():
        arm = addition[scene]
        row = {"evaluation_seed": scene, "external_trace_sha256": arm["external_trace_sha256"]}
        for name, episode in {**baseline, LLF: arm}.items():
            row.update({f"{name}_{key}": episode["metrics"][key] for key in batch.METRICS})
            row[f"{name}_queue_changes"] = sum(episode["queue_changes"].values())
        for name, episode in baseline.items():
            delays = [period_ms * (latest["completion_slot"] - saved["completion_slot"])
                      for latest, saved in zip(arm["tasks"], episode["tasks"], strict=True)
                      if latest["outcome"] == saved["outcome"] == "done"]
            row[f"llf_minus_{name}_common_n"] = len(delays)
            row[f"llf_minus_{name}_common_ms_sum"] = sum(delays)
        rows.append(row)

    def vector(key):
        return np.array([row[key] for row in rows])

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(
        len(rows), size=(plan["bootstrap_draws"], len(rows)))
    generated = vector("llf_generated")
    contrasts = {}
    for name in batch.ARMS:
        key = f"llf_minus_{name}"
        delta = vector("llf_completed") - vector(f"{name}_completed")
        n = vector(f"{key}_common_n")
        delay = vector(f"{key}_common_ms_sum")
        sampled_n = n[draws].sum(axis=1)
        valid = sampled_n > 0
        contrasts[key] = {
            "completed_delta": int(delta.sum()),
            "delta_pp": float(100 * delta.sum() / generated.sum()),
            "paired_scene_interval_95_pp": interval(100 * delta[draws].sum(axis=1) / generated[draws].sum(axis=1)),
            "paired_scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "common_completed": int(n.sum()),
            "common_delay_delta_ms": float(delay.sum() / n.sum()) if n.sum() else None,
            "common_delay_interval_95_ms": interval(delay[draws].sum(axis=1)[valid] / sampled_n[valid]) if valid.any() else None,
        }
    times = np.array([value for row in addition.values() for value in row["decision_times_ns"]]) / 1e6
    pooled = {**screen["summarize"](addition.values()),
              "tx_energy_j": math.fsum(row["metrics"]["tx_energy_j"] for row in addition.values()),
              "cpu_energy_j": math.fsum(row["metrics"]["cpu_energy_j"] for row in addition.values()),
              "decision_time_p50_ms": float(np.quantile(times, 0.5)),
              "decision_time_p95_ms": float(np.quantile(times, 0.95)),
              "timed_decisions": int(times.size)}
    return rows, {**previous["pooled"], LLF: pooled}, contrasts


def main():
    if Path.cwd().resolve() != ROOT:
        raise SystemExit(f"Run from {ROOT}")
    sys.path.insert(0, str(ROOT / "src/training"))
    import b_shared_six_uav as training

    training.archived.activate_runtime()
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.models.qmix_continuation import state_digest

    summary, csv_path = output("summary.json"), output("by_scene.csv")
    require_artifact_targets_absent((summary, csv_path), group_name=PREFIX)
    torch.set_num_threads(1)
    base, plan = training.inputs()
    scenes = tuple(plan["evaluation_seeds"])
    warmup = plan["timing_warmup_slots_per_episode"]
    checkpoint = training.output("final.pt")
    accepted = training.read(training.output("completed.json"))
    reference_path = training.output("evaluation_summary.json")
    previous = training.read(reference_path)
    identity = {**training.identity(base), "checkpoint_sha256": training.digest(checkpoint)}
    if ((accepted["status"], accepted["training_steps"], accepted["episodes"]) != ("PASS", 40_000, 80)
            or (previous["status"], previous["training_seed"], previous["training_updates"],
                previous["exploration"], previous["evaluated_episodes"]) != ("PASS", base.seed, 0, False, 90)
            or any(accepted[key] != value or previous[key] != value for key, value in identity.items())
            or training.digest(training.output("evaluation_by_scene.csv")) != previous["by_scene_csv_sha256"]):
        raise ValueError("Training or original evaluation identity differs from the accepted batch")
    screen, runner, contract = batch.evaluation_runner(base, checkpoint, scenes)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != base.seed or runner.source_config_hash != base.config_hash
            or runner.checkpoint_hash != identity["checkpoint_sha256"] or runner.agent.training
            or any(param.requires_grad for param in runner.agent.parameters())
            or actor != previous["actor_sha256"] or contract != previous["environment_contract_sha256"]):
        raise ValueError("LLF must use the same frozen actor and environment as the original comparison")
    references = read_reference(screen, contract, warmup, base.environment.episode_horizon, scenes, previous, training)

    protocol = {**identity, "actor_sha256": actor, "environment_contract_sha256": contract,
                "reference_summary_sha256": training.digest(reference_path),
                "source_sha256": training.digest(Path(__file__)),
                "new_arm": LLF, "reused_arms": list(batch.ARMS), "evaluation_seeds": list(scenes),
                "training_seed": base.seed, "training_steps": 40_000, "new_evaluated_episodes": len(scenes),
                "reused_evaluated_episodes": previous["evaluated_episodes"], "training_updates": 0,
                "exploration": False, "timing_warmup_slots_per_episode": warmup,
                "bootstrap_seed": plan["bootstrap_seed"], "bootstrap_draws": plan["bootstrap_draws"],
                "rule": "Rank all legal CPU queue heads by slack at the actor-selected legal frequency, then deadline, task ID and source. Preserve idle."}
    protocol_path = output("protocol.json")
    if protocol_path.exists():
        if training.read(protocol_path) != protocol:
            raise ValueError("The LLF addendum protocol changed")
    else:
        training.write_once(protocol_path, protocol)
    llf_identity = {"llf_protocol_sha256": training.digest(protocol_path), **identity}
    parts = sorted(summary.parent.glob(output("part_*.jsonl").name))
    addition = {}
    for part in parts:
        with part.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                record = json.loads(line)
                scene = record["scene"]
                if scene in addition or record["identity"] != llf_identity:
                    raise ValueError(f"Invalid saved LLF scene: {scene}")
                row = record["arm"]
                verify_llf(screen, runner, contract, scene, warmup, references[scene][batch.ORIGINAL], row)
                addition[scene] = row
    if tuple(addition) != scenes[:len(addition)]:
        raise ValueError("Saved LLF scenes must form a prefix of the registered list")
    print(f"Accepted the seed42 final checkpoint and {len(scenes) * len(batch.ARMS)} saved reference episodes", flush=True)
    if len(addition) < len(scenes):
        part = output(f"part_{len(parts) + 1:02d}.jsonl")
        with part.open("x", encoding="utf-8", newline="\n") as stream:
            for scene in scenes[len(addition):]:
                row = run_llf(screen, runner, contract, scene, warmup, references[scene][batch.ORIGINAL])
                record = {"scene": scene, "identity": llf_identity, "arm": row}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                addition[scene] = row
                print(f"Six-UAV B LLF paired scene {len(addition)}/{len(scenes)} verified", flush=True)
        parts.append(part)
    if state_digest(runner.agent.state_dict()) != actor or training.digest(checkpoint) != identity["checkpoint_sha256"]:
        raise ValueError("The actor or checkpoint changed during LLF evaluation")
    rows, pooled, contrasts = summarize(screen, plan, previous, references, addition,
                                       base.environment.slot_duration_s * 1000)
    csv_text = batch.broad.matched.PAIRED.csv_text(rows)
    report = {**protocol, "status": "PASS", "llf_protocol_sha256": llf_identity["llf_protocol_sha256"],
              "llf_parts_sha256": {part.name: training.digest(part) for part in parts},
              "reused_parts_sha256": previous["parts_sha256"], "pooled": pooled, "contrasts": contrasts,
              "by_scene_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest()}
    atomic_write_text_group(((csv_path, csv_text), (summary, json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name=PREFIX)
    print(f"Verified {len(addition)} new frozen LLF episodes; reused the three accepted controls", flush=True)


if __name__ == "__main__":
    main()
