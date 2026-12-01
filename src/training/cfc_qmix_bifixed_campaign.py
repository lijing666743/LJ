"""Run only the approved D-BiFixed seed42 stages and paired development evaluation."""

from __future__ import annotations

import argparse
import os
import shutil

from .cfc_qmix_bifixed import (
    BASE_PROFILE, EXPERIMENT, historical_fingerprints, output_stem, runtime_manifest, verify_runtime,
)
from .cfc_qmix_lw_campaign import gpu_idle, guard_sleep, hourly_records, release_sleep_guard
from .d_lr_campaign import ROOT, STAGES, CampaignState, digest, publish, read_json, run_logged, utc_now
from ..evaluation.cfc_qmix_bifixed_eval import archived_references


CAMPAIGN = ROOT / EXPERIMENT / "campaign"
ENTRY = "src.training.cfc_qmix_bifixed"


def preflight():
    manifest = verify_runtime()
    historical_fingerprints()
    references = archived_references(ROOT)
    if shutil.disk_usage(ROOT).free < 10 * 2**30:
        raise RuntimeError("Insufficient space for the five BiFixed checkpoint stages")
    for target in STAGES:
        for folder in ("logs", "plots", "dashboard_logs"):
            if (ROOT / folder / output_stem(target)).exists():
                raise FileExistsError(f"Existing BiFixed output for {target}")
    if (ROOT / EXPERIMENT / "development20").exists():
        raise FileExistsError("Existing BiFixed evaluation")
    gpu_idle()
    return {
        "manifest_sha256": digest(runtime_manifest()), "seed": manifest["training_seed"],
        "new_models": 1, "stages": list(STAGES), "evaluation_scenes": manifest["evaluation_scenes"],
        "baseline_episodes": {label: len(records) for label, records in references.items()},
    }


def run():
    from ..config import load_run_config

    proof = preflight()
    config = load_run_config(ROOT / BASE_PROFILE)
    CAMPAIGN.mkdir(parents=True, exist_ok=False)
    publish(CAMPAIGN / "preflight.json", proof)
    state_path = CAMPAIGN / "run_state.json"
    sleep_guard = guard_sleep()
    publish(state_path, {
        "status": "running", "phase": "preflight", "model": "D-BiFixed", "seed": 42,
        "supervisor_pid": os.getpid(), "active_child_pid": None, "launched_at_utc": utc_now(),
        "sleep_guard_active": sleep_guard, "known_completed_steps": 0, "accepted_total_steps": 0,
        "stage_start_steps": 0, "target_steps": 8000, "completed_stages": [],
    })
    state = CampaignState(state_path)
    state.start()
    hourly = hourly_records(state, CAMPAIGN / "hourly_progress.jsonl")
    accepted = []
    try:
        previous = 0
        for step in STAGES:
            if digest(runtime_manifest()) != proof["manifest_sha256"]:
                raise ValueError("Isolated runtime manifest changed")
            gpu_idle()
            state.update(phase="training", target_steps=step, stage_start_steps=previous,
                         known_completed_steps=previous, last_episode_reward=None, last_loss=None,
                         last_episode_completed=None, last_episode_generated=None)
            result = run_logged(["-m", ENTRY, "--stage", str(step)],
                                CAMPAIGN / f"{step // 1000}k/train.log", state, config=config)
            receipt_path = ROOT / "logs" / output_stem(step) / "validation.json"
            receipt = read_json(receipt_path)
            if (receipt["status"], receipt["seed"], receipt["factual_steps"]) != ("PASS", 42, step):
                raise ValueError(f"Unexpected checkpoint validation for {step}")
            if f"D-BiFixed {step}: PASS" not in result:
                raise ValueError(f"Missing stage completion marker for {step}")
            accepted.append(str(receipt_path))
            state.update(phase="stage_accepted", known_completed_steps=step, accepted_total_steps=step,
                         completed_stages=accepted, checkpoint_path=receipt["checkpoint_path"])
            previous = step
        state.update(phase="frozen_evaluation")
        run_logged(["-m", ENTRY, "--evaluate"], CAMPAIGN / "development20.log", state)
        comparison_path = ROOT / EXPERIMENT / "development20" / "comparison.json"
        comparison = read_json(comparison_path)
        if (comparison["status"], comparison["new_evaluation_episodes"],
                comparison["reused_evaluation_episodes"], comparison["evaluation_updates"]) != (
                    "PASS", 20, 60, 0,
                ):
            raise ValueError("The paired 20-scene comparison was not accepted")
        state.update(status="completed", phase="completed", comparison_path=str(comparison_path))
    except BaseException as exc:
        state.update(status="failed", phase="failed", error=str(exc))
        raise
    finally:
        state.close()
        hourly.join(timeout=2)
        if sleep_guard:
            release_sleep_guard()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        print(preflight(), flush=True)
    else:
        run()


if __name__ == "__main__":
    main()
