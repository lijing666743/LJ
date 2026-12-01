"""Complete the interrupted80k audit/evaluation; never invoke production training."""
from __future__ import annotations

import os
from pathlib import Path

from .credit_evidence_protocol import AUDIT, PROFILES, ROOT, SCENES, SNAPSHOT, make_job, read_verified_result
from .credit_evidence_campaign import run_job, write_comparison
from .d_lr_campaign import (CampaignState, read_json, publish, digest, source_fingerprints, utc_now)

RECOVERY = AUDIT / "recovery_20261101"


def validate_failure_context(state, *, lock_exists):
    if (state.get("status") != "failed" or state.get("failed_phase") != "training_validation"
            or state.get("current_variant") != "uniform" or state.get("known_completed_steps") != 40000
            or state.get("known_completed_epochs") != 80 or state.get("active_child_pid") is not None
            or lock_exists or state.get("error") != "Uniform targets/optimization were not actually applied"):
        raise ValueError("Only the preserved completed-training numerical-validation failure may be recovered")


def check_preflight():
    from ..models.qmix_trainer import implementation_fingerprints
    proof = read_json(RECOVERY / "01_preflight.json")
    authorization = read_json(RECOVERY / "authorization.json")
    if (proof.get("status") != "PASS" or proof.get("source_sha256") != source_fingerprints()
            or proof.get("authorization_sha256") != digest(RECOVERY / "authorization.json")
            or authorization.get("new_production_training_steps") != 0
            or not authorization.get("no_retraining_or_training_restart")):
        raise ValueError("Recovery source/tests/zero-training authorization differs")
    if proof["learning_source_sha256"] != implementation_fingerprints():
        raise ValueError("Learning implementation changed")
    for path, expected in proof["evidence_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Recovery evidence changed: " + path)
    inputs = read_json(RECOVERY / "immutable_inputs.json")
    for path, identity in {**inputs["configs"], **inputs["checkpoints"]}.items():
        if digest(path) != identity["sha256"]:
            raise ValueError("Original training input/checkpoint changed")
    for file, key in (("authorization.json", "old_authorization_sha256"), ("protocol.json", "old_protocol_sha256"), ("01_preflight.json", "old_preflight_sha256")):
        if digest(AUDIT / file) != inputs[key]:
            raise ValueError("Old contract changed during repair")
    old_exit = read_json(RECOVERY / "old_native_exit.json")
    if old_exit.get("exit_code") != 1 or not old_exit.get("actual_tool_completion_observed"):
        raise ValueError("Original native supervisor exit unverified")
    for arm in ("responsibility", "uniform"):
        training = read_json(AUDIT / arm / "stage_040000/02_training_validation.json")
        if (training.get("status") != "PASS" or training.get("factual_steps") != 40000
                or training.get("episodes") != 80 or training.get("optimizer_updates") != 1249):
            raise ValueError("Actual original training state not validated")
    return proof


def run_recovery():
    check_preflight()
    validate_failure_context(read_json(AUDIT / "run_state.json"), lock_exists=(AUDIT / "campaign.lock").exists())
    claim = RECOVERY / "started.claim"
    descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    descriptor = os.open(AUDIT / "campaign.lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state = CampaignState(AUDIT / "run_state.json")
    console = ROOT / "logs/credit_evidence/20261031/recovery_20261101"
    try:
        state.update(status="running", phase="CPU_final_frozen_evaluation", current_variant="uniform",
            campaign_pid=os.getpid(), active_child_pid=None, error=None, failed_phase=None,
            previous_native_exec_session_id=90388, recovery_audit=str(RECOVERY),
            recovery_started_at_utc=utc_now(), recovery_new_training_steps=0, recovery_new_optimizer_updates=0,
            supervisor_console=str(console / "supervisor_native_session.log"),
            previous_failure_state=str(RECOVERY / "failed_run_state.json"))
        state.start()
        groups = {}
        job_paths = [*read_json(AUDIT / "protocol.json")["validation_jobs"], str(AUDIT / "jobs/responsibility43.json")]
        for path in job_paths:
            job = read_json(path)
            groups[job["label"]], _ = read_verified_result(job)
        proof = read_json(AUDIT / "uniform/stage_040000/02_training_validation.json")
        checkpoint = Path(proof["source_checkpoint"])
        output = ROOT / "logs/credit_evidence/20261031/final_validation/uniform43"
        job_path = AUDIT / "jobs/uniform43.json"
        job = make_job("uniform43", checkpoint, proof["source_checkpoint_sha256"], SNAPSHOT, SCENES, output)
        job["job_path"] = str(job_path)
        publish(job_path, job)
        groups["uniform43"], receipt = run_job(job_path, state, console / "uniform43_final_evaluation.log")
        publish(AUDIT / "uniform/stage_040000/03_evaluation_validation.json", receipt)
        state.update(phase="comparison", active_child_pid=None, completed_arms=["responsibility", "uniform"], completed_production_steps=80000)
        path = write_comparison(groups, SCENES, AUDIT / "matched_pair", "matched_pair_all_models")
        # Recheck the immutable training bytes after the missing evaluation.
        check_preflight()
        publish(RECOVERY / "completion.json", {"status": "PASS", "new_training_steps": 0,
            "new_optimizer_updates": 0, "new_frozen_episodes": 20, "old_four_models_reused_without_simulation": True,
            "comparison_csv": str(path), "training_checkpoint_bytes_unchanged": True})
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps_total=80000,
            active_child_pid=None, completed_production_steps=80000, comparison_csv=str(path),
            no_more_training_this_wave=True, recovery_status="PASS")
        print("Recovered audit/evaluation complete;80000 original training steps;0 new training steps", flush=True)
    except BaseException as exc:
        state.update(status="failed", failed_phase=read_json(state.path).get("phase"), phase="failed",
                     error=str(exc), ended_at_utc=utc_now(), recovery="Preserved; no automatic retry")
        raise
    finally:
        state.close()
        if read_json(state.path).get("active_child_pid") is None:
            (AUDIT / "campaign.lock").unlink(missing_ok=True)


if __name__ == "__main__":
    run_recovery()
