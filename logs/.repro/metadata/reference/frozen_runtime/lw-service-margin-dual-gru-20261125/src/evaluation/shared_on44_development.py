"""One authorized 20-scene frozen evaluation of the accepted Shared ON44 final."""
from __future__ import annotations

import os
from pathlib import Path

from src.evaluation import development_bridge as bridge
from src.training.credit_evidence_protocol import SCENES, SNAPSHOT, make_job, read_verified_result, verify_snapshot
from src.training.d_lr_campaign import CampaignState, digest, publish, read_json, utc_now
from src.training.shared_on44_run import AUDIT, CONFIG, NAME, ROOT, SOURCE_MANIFEST_SHA
from src.training.shared_uniform_credit_campaign import run_logged

AUTHORIZATION = AUDIT / "evaluation_authorization.json"
STATE = AUDIT / "evaluation_state.json"
JOB = AUDIT / "shared44_evaluation_job.json"
OUTPUT = ROOT / "logs" / NAME / "development/Shared44"
CONSOLE = ROOT / "logs" / NAME / "console/evaluation.log"
METHOD = "c_feature_credit_qmix"
EXPECTED = (40000, 80, 1249)


def accepted_training():
    state = read_json(AUDIT / "run_state.json")
    if state["status"] != "completed" or state["active_child_pid"] is not None:
        raise RuntimeError("Seed44 training and its final acceptance must be complete")
    training = read_json(AUDIT / "02_training_validation.json")
    preflight = read_json(AUDIT / "01_preflight.json")
    authorization = read_json(AUTHORIZATION)
    expected_path = (ROOT / preflight["artifacts"]["final_checkpoint"]).resolve()
    if (training["status"] != "PASS" or training["seed"] != 44 or training["initialization"] != "from_zero"
            or (training["factual_steps"], training["episodes"], training["optimizer_updates"]) != EXPECTED
            or (state["factual_steps_total"], state["known_completed_epochs"], state["optimizer_updates"]) != EXPECTED
            or preflight["status"] != "PASS" or state["run_id"] != preflight["run_id"]
            or state["config_hash"] != training["config_hash"] or state["config_hash"] != preflight["config_hash"]
            or Path(training["source_checkpoint"]).resolve() != expected_path
            or Path(state["final_checkpoint"]).resolve() != expected_path or not expected_path.is_file()
            or not expected_path.is_relative_to(ROOT / "logs" / NAME)
            or authorization["final_model_steps"] != 40000 or authorization["new_frozen_episodes"] != 20
            or authorization["training_seed"] != 44 or authorization["evaluation_device"] != "cpu"
            or authorization["scenario_seeds"] != list(SCENES) or authorization["horizon"] != 500
            or authorization["additional_training_steps"] != 0
            or authorization["config_hash"] != state["config_hash"]
            or preflight["config_file_sha256"] != digest(CONFIG)
            or authorization["worker_sha256"] != digest(bridge.WORKER)
            or authorization["runtime_manifest_sha256"] != SOURCE_MANIFEST_SHA):
        raise ValueError("Training acceptance or authorized evaluation identity differs")
    return state, training, expected_path


def historical_records():
    crosscheck = read_json(bridge.AUDIT / "evaluation_crosscheck.json")
    if crosscheck["status"] != "PASS" or crosscheck["shared_scenes_verified"] != len(SCENES):
        raise ValueError("Expected accepted common-scenario records")
    shared, origins = bridge.shared_reference(bridge.sources())
    groups = {**shared}
    for seed in (42, 43, 44):
        label = f"D{seed}"
        groups[label] = bridge.read_rows(bridge.LOGS / "development" / label / "episodes.jsonl")
    for label, rows in groups.items():
        path = (ROOT / origins[label]["records_path"] if label in shared
                else bridge.LOGS / "development" / label / "episodes.jsonl")
        proof = crosscheck["receipt_hashes"][label]
        if (digest(path) != proof["record_sha256"]
                or digest(path.with_name("validation.json")) != proof["receipt_sha256"]):
            raise ValueError(f"Historical raw records or receipt changed: {label}")
        bridge.validate_rows(rows, SCENES, METHOD)
        bridge.validate_pair(rows, shared["Shared42"])
    return groups


def read_new_result(job, training, reference):
    records, receipt = read_verified_result(job)
    manifest = read_json(OUTPUT / "manifest.json")
    if (manifest["training_seed"] != 44 or manifest["source_training_config_hash"] != training["config_hash"]
            or receipt["checkpoint_sha256"] != training["source_checkpoint_sha256"]
            or manifest["actual_executed_episodes"] != 20 or receipt["actual_executed_episodes"] != 20
            or manifest["network_updates"] != 0 or manifest["training_calls"] != 0
            or manifest["exploration"] is not False):
        raise ValueError("New frozen evaluation does not match the accepted Shared44 model")
    bridge.validate_rows(records, SCENES, METHOD)
    bridge.validate_pair(records, reference)
    return records, receipt


def run():
    training_state, training, checkpoint = accepted_training()
    references = historical_records()
    verify_snapshot(SNAPSHOT, SOURCE_MANIFEST_SHA)
    if STATE.exists() or JOB.exists() or OUTPUT.exists() or CONSOLE.exists():
        raise FileExistsError("Evaluation already attempted. Preserve the existing run.")
    lock = AUDIT / "evaluation.lock"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    state = CampaignState(STATE)
    try:
        publish(STATE, {"status": "running", "phase": "CPU_frozen_evaluation",
                       "supervisor_pid": os.getpid(), "active_child_pid": None,
                       "started_at_utc": utc_now(), "last_observed_at_utc": utc_now(),
                       "source_run_id": training_state["run_id"], "authorized_episodes": 20,
                       "active_console": str(CONSOLE)})
        state.start()
        job = make_job("Shared44", checkpoint, training["source_checkpoint_sha256"], SNAPSHOT, SCENES, OUTPUT)
        job.update(job_path=str(JOB), purpose="shared_on44_fixed_40k_common_development_comparison",
                   authorization_sha256=digest(AUTHORIZATION), training_run_id=training_state["run_id"])
        publish(JOB, job)
        run_logged([str(bridge.WORKER), "--job", str(JOB)], CONSOLE, state)
        state.update(phase="pairing_validation")
        records, receipt = read_new_result(job, training, references["D44"])
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(),
                     new_frozen_episodes=len(records), network_updates=0, training_calls=0,
                     receipt_sha256=digest(OUTPUT / "validation.json"), summary=receipt["summary"])
        print("Shared ON44: 20 new frozen episodes, scene pairing PASS", flush=True)
    except BaseException as exc:
        if STATE.exists():
            state.update(status="failed", error=str(exc), ended_at_utc=utc_now())
        raise
    finally:
        state.close()
        if not STATE.exists() or read_json(STATE)["active_child_pid"] is None:
            lock.unlink()


if __name__ == "__main__":
    run()
