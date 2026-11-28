"""Add ten scenes to the completed LW seed42 evaluation without repeating its first ten."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import time

from . import cfc_qmix_complexity as screen
from .cfc_qmix_lw_report import frozen_rows
from ..env.randomness import derive_training_episode_seed
from ..training.cfc_qmix_lw_campaign import load_protocol, output_root, training_inputs
from ..training.d_lr_campaign import CampaignState, digest, publish, read_json, utc_now


EXTRA_SCENES = tuple(range(2026112010, 2026112020))


def expanded_protocol(protocol):
    first = tuple(protocol["evaluation_seeds"])
    training_scenes = {derive_training_episode_seed(seed, idx) for seed in (42, 43, 44) for idx in range(80)}
    reserved = set(range(2026103100, 2026103120)) | set(range(2026112100, 2026112130))
    if first != screen.SCREEN_SEEDS or len(set(first) | set(EXTRA_SCENES)) != 20:
        raise ValueError("The two ten-scene blocks must be the registered disjoint blocks")
    if set(EXTRA_SCENES) & (training_scenes | reserved):
        raise ValueError("Additional scenarios overlap training, archived, or reserved seeds")
    return {**protocol, "evaluation_seeds": EXTRA_SCENES}


def accepted_rows(directory, protocol, finals):
    output = directory / "evaluation"
    rows = []
    actor_hashes = {}
    for model in protocol["models"]:
        label, key = model["label"], model["key"]
        receipt = read_json(output / f"{key}_validation.json")
        raw = output / f"{key}.jsonl"
        final = finals[label]
        expected = ("PASS", label, 30, final["config_hash"], final["checkpoint_sha256"], 0, 0, False)
        keys = ("status", "model", "episodes", "source_config_hash", "checkpoint_sha256",
                "training_steps", "network_updates", "exploration")
        if tuple(receipt[name] for name in keys) != expected or digest(raw) != receipt["episodes_sha256"]:
            raise ValueError(f"Evaluation receipt differs from accepted 40k model: {label}")
        with raw.open(encoding="utf-8") as stream:
            model_rows = [json.loads(line) for line in stream]
        if len(model_rows) != 30 or any(row["model"] != label for row in model_rows):
            raise ValueError(f"Wrong episode provenance: {label}")
        rows.extend(model_rows)
        actor_hashes[label] = receipt["actor_sha256"]
    screen.validate_pairing(rows, protocol["evaluation_conditions"], protocol["evaluation_seeds"])
    return rows, actor_hashes


def wait_for_first_evaluation(batch):
    while True:
        upstream = read_json(batch / "run_state.json")
        status = upstream["status"]
        if status == "completed":
            return
        if status not in {"scheduled", "running"}:
            raise RuntimeError(f"Primary experiment ended in {status}; see its run_state.json")
        heartbeat = datetime.fromisoformat(upstream["last_observed_at_utc"])
        if datetime.now(timezone.utc) - heartbeat > timedelta(minutes=10):
            raise RuntimeError("Primary experiment supervisor heartbeat is stale")
        time.sleep(60)


def summarize_twenty(rows, protocol, seeds):
    conditions = protocol["evaluation_conditions"]
    by_key, pairs = screen.validate_pairing(rows, conditions, seeds)
    summaries = []
    for condition in conditions:
        expected = {row["environment_contract_sha256"] for row in pairs if row["condition"] == condition}
        if len(expected) != 1:
            raise ValueError(f"Evaluation contract changed between seed blocks: {condition}")
        for label in screen.MODEL_MODES:
            records = [by_key[condition, label, seed] for seed in seeds]
            summaries.append({"condition": condition, "model": label, "scenes": len(seeds),
                              **screen.summarize(records)})
    return summaries, pairs


def run(batch_id, protocol, extra):
    batch = output_root(batch_id)
    output = batch / "evaluation20"
    dashboard = output_root(batch_id, "dashboard_logs") / "evaluation20"
    if dashboard.exists():
        raise FileExistsError(dashboard)
    output.mkdir(exist_ok=False)
    state_path = output / "run_state.json"
    preflight = read_json(batch / "preflight.json")
    primary_seeds = tuple(protocol["evaluation_seeds"])
    seeds = primary_seeds + EXTRA_SCENES
    publish(state_path, {
        "status": "queued", "phase": "waiting_for_primary_evaluation", "pid": os.getpid(),
        "primary_seeds": primary_seeds, "additional_seeds": EXTRA_SCENES, "scenes_per_condition": len(seeds),
        "conditions": protocol["evaluation_conditions"], "planned_total_episodes": 180,
        "new_episodes_completed": 0, "evaluation_episodes": 0, "scheduled_at_utc": utc_now(),
    })
    state = CampaignState(state_path)
    state.start()
    try:
        wait_for_first_evaluation(batch)
        if preflight["source_sha256"] != training_inputs(protocol):
            raise ValueError("The pinned training and evaluation sources have changed")
        comparison_path = batch / "comparison.json"
        comparison = read_json(comparison_path)
        if (comparison["status"], comparison["factual_training_steps"], comparison["evaluation_episodes"],
                comparison["evaluation_updates"], tuple(comparison["evaluation_seeds"]),
                comparison["evaluation_conditions"]) != (
                    "PASS", 120000, 90, 0, primary_seeds, protocol["evaluation_conditions"],
                ):
            raise ValueError("The original 90-episode assessment was not accepted")
        finals = read_json(batch / "final_checkpoints.json")
        original, actors = accepted_rows(batch, protocol, finals)
        state.update(status="running", phase="evaluating_additional_scenes")
        frozen_rows(output, extra, finals, state)
        added, added_actors = accepted_rows(output, extra, finals)
        if actors != added_actors:
            raise ValueError("Frozen actor identity changed between seed blocks")
        summaries, pairs = summarize_twenty(original + added, protocol, seeds)
        dashboard.mkdir(parents=True, exist_ok=False)
        summary = dashboard / "model_summary.csv"
        pairs_csv = dashboard / "paired_scenarios.csv"
        screen.write_csv(summary, summaries)
        screen.write_csv(pairs_csv, pairs)
        publish(output / "comparison.json", {
            "status": "PASS", "conditions": protocol["evaluation_conditions"], "scenes": seeds,
            "training_seed": 42, "factual_training_steps": 120000, "additional_training_steps": 0,
            "evaluation_updates": 0, "episodes_reused": len(original), "episodes_added": len(added),
            "episodes_total": len(original) + len(added), "paired_scene_conditions": len(pairs),
            "model_summary": summaries, "primary_comparison_sha256": digest(comparison_path),
            "output_sha256": {str(path): digest(path) for path in (summary, pairs_csv)},
        })
        state.update(status="completed", phase="completed", new_episodes_completed=len(added))
    except Exception as exc:
        state.update(status="failed", phase="failed", error=str(exc))
        raise
    finally:
        state.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, choices=("lw-seed42-v1",))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol()
    extra = expanded_protocol(protocol)
    if args.check_only:
        preflight = read_json(output_root(args.batch_id) / "preflight.json")
        if preflight["source_sha256"] != training_inputs(protocol):
            raise ValueError("The primary experiment sources differ from its preflight")
        print(json.dumps({"status": "PASS", "retained": protocol["evaluation_seeds"],
                          "added": extra["evaluation_seeds"], "episodes_total": 180}), flush=True)
    else:
        run(args.batch_id, protocol, extra)


if __name__ == "__main__":
    main()
