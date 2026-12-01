"""Exactly one from-zero OFF43 training call, final freeze and six-model table."""
from __future__ import annotations

import os
from pathlib import Path

from .credit_evidence_off43 import AUDIT, PROFILE, ROOT, SNAPSHOT, SCENES, check_preflight, read_old_groups, write_final_comparison
from .credit_evidence_protocol import make_job
from .credit_evidence_campaign import run_job
from .credit_evidence_validation import validate_training
from .d_lr_campaign import CampaignState, read_json, publish, utc_now
from .shared_uniform_credit_campaign import run_logged


def run_campaign(audit=AUDIT):
    from ..config import load_run_config
    check_preflight()
    audit = Path(audit)
    initial = read_json(audit / "run_state.json")
    if initial.get("status") != "ready" or initial.get("development_training_started") or initial.get("campaign_started"):
        raise ValueError("OFF43 already started or not ready; no retry")
    config = load_run_config(PROFILE)
    if any(Path(path).exists() for path in config.artifact_paths().values()):
        raise FileExistsError("OFF43 production artifacts already exist")
    lock = audit / "campaign.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state = CampaignState(audit / "run_state.json")
    console = ROOT / "logs/credit_evidence/20261031_off43/console"
    try:
        state.update(status="running", phase="CUDA_training", campaign_started=True,
            development_training_started=True, campaign_pid=os.getpid(), started_at_utc=utc_now(),
            known_completed_steps=0, known_completed_epochs=0, optimizer_updates=0,
            current_training_seed=43, current_variant="off", current_stage_target=40000,
            total_authorized_real_steps=40000, combined_seed43_plan=120000,
            predecessor_completed_real_steps=80000, initialization="from_zero",
            current_config_hash=config.config_hash, active_child_pid=None)
        state.start()
        output = run_logged(["main.py", "--config", str(PROFILE)], console / "training-off-seed43.log", state,
                            config=config, progress_source="actual_off43_training_console")
        if "status=completed" not in output or "status=failed" in output:
            raise ValueError("OFF43 actual training completion missing")
        state.update(phase="training_validation", progress_source="actual_off43_training_console")
        training = validate_training(config, 40000)
        stage = audit / "off/stage_040000"
        publish(stage / "02_training_validation.json", training)
        state.update(phase="CPU_final_frozen_evaluation", known_completed_steps=40000,
                     known_completed_epochs=80, optimizer_updates=1249)
        groups = read_old_groups()
        job_path = audit / "jobs/off43.json"
        job = make_job("off43", training["source_checkpoint"], training["source_checkpoint_sha256"],
                       SNAPSHOT, SCENES, ROOT / "logs/credit_evidence/20261031_off43/final_validation/off43")
        job["job_path"] = str(job_path)
        publish(job_path, job)
        groups["off43"], receipt = run_job(job_path, state, console / "final-off-seed43.log")
        publish(stage / "03_evaluation_validation.json", receipt)
        state.update(phase="six_model_comparison")
        comparison = write_final_comparison(groups)
        check_preflight()
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(),
            factual_steps_total=40000, combined_seed43_completed_real_steps=120000,
            active_child_pid=None, comparison_csv=comparison["csv"], no_more_training_this_wave=True)
        print("OFF43 complete:40000 steps/80 episodes/1249 updates;20 frozen episodes;six-model comparison PASS", flush=True)
    except BaseException as exc:
        state.update(status="failed", failed_phase=read_json(state.path).get("phase"), phase="failed",
                     error=str(exc), ended_at_utc=utc_now(), recovery="Preserve; no automatic restart or process action")
        raise
    finally:
        state.close()
        if read_json(state.path).get("active_child_pid") is None:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    run_campaign()
