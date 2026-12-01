"""One durable supervisor for independent validation and the first matched pair."""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path

from .credit_evidence_protocol import (AUDIT, PROFILES, SNAPSHOT, SCENES, MODES, ROOT, WORKER,
    validate_config, validate_pair_records, read_verified_result, make_job, verify_snapshot)
from .credit_evidence_validation import validate_training
from .d_lr_campaign import CampaignState, read_json, publish, digest, source_fingerprints, utc_now
from .shared_uniform_credit_campaign import run_logged


def check_preflight(audit=AUDIT):
    from ..config import load_run_config
    proof = read_json(audit / "01_preflight.json")
    authorization = read_json(audit / "authorization.json")
    if (proof.get("status") != "PASS" or proof.get("source_sha256") != source_fingerprints()
            or proof.get("authorization_sha256") != digest(audit / "authorization.json")
            or authorization.get("new_production_training_steps_this_wave") != 80000
            or authorization.get("training_arms") != list(MODES) or authorization.get("training_seeds") != [43]
            or authorization.get("intermediate_frozen_evaluation") is not False):
        raise ValueError("Campaign source/authorization/preflight identity differs")
    if proof.get("protocol_sha256") != digest(audit / "protocol.json"):
        raise ValueError("Pre-registered protocol changed")
    for path, expected in proof["evidence_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Engineering evidence changed")
    verify_snapshot(SNAPSHOT, proof["snapshot_manifest_sha256"])
    for arm in MODES:
        path = PROFILES / f"{arm}-seed43-40k.json"
        config = load_run_config(path)
        validate_config(config, arm)
        if proof["configs"][arm] != {"config_hash": config.config_hash, "file_sha256": digest(path)}:
            raise ValueError("Production config differs from tested identity")
    return proof


def run_job(path, state, console):
    job = read_json(path)
    if (Path(job["output"]) / "validation.json").exists():
        return read_verified_result(job)
    run_logged([str(WORKER), "--job", str(path)], console, state)
    return read_verified_result(job)


def write_comparison(groups, scenes, directory, name):
    validate_pair_records(groups, scenes, 500)
    from .credit_evidence_protocol import summarize
    rows = [{"variant": label, "evaluation_scenes": len(scenes), **summarize(records)} for label, records in groups.items()]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = ROOT / f"dashboard_logs/credit_evidence/20261031/{name}.csv"
    if path.exists():
        raise FileExistsError("Comparison already exists; preserve")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(out.getvalue())
    publish(directory / "comparison.json", {"status": "PASS", "rows": rows, "csv": str(path),
        "csv_sha256": digest(path), "scenes": list(scenes), "external_traces_paired": True,
        "claim_boundary": "Descriptive paired validation; training and scene seed replication are distinct; not untouched final test"})
    return path


def run_campaign(audit=AUDIT):
    audit = Path(audit)
    check_preflight(audit)
    initial = read_json(audit / "run_state.json")
    if initial.get("status") != "ready" or initial.get("campaign_started") or initial.get("development_training_started"):
        raise ValueError("Campaign already started or not ready; no automatic retry")
    lock = audit / "campaign.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state = CampaignState(audit / "run_state.json")
    console = ROOT / "logs/credit_evidence/20261031/console"
    try:
        from ..config import load_run_config
        for arm in MODES:
            config = load_run_config(PROFILES / f"{arm}-seed43-40k.json")
            if any(Path(p).exists() for p in config.artifact_paths().values()):
                raise FileExistsError("Production artifacts exist before initial launch")
        state.update(status="running", phase="CPU_independent_validation", campaign_started=True,
                     campaign_pid=os.getpid(), started_at_utc=utc_now(), validation_completed_models=[])
        state.start()
        groups = {}
        for job_path in read_json(audit / "protocol.json")["validation_jobs"]:
            job = read_json(job_path)
            state.update(current_variant=job["label"], current_training_seed=42, evaluation_scene_count=20)
            groups[job["label"]], _ = run_job(Path(job_path), state, console / f"validation-{job['label']}.log")
            state.update(validation_completed_models=list(groups))
        csv_path = write_comparison(groups, SCENES, audit / "independent_validation", "independent_validation")
        publish(audit / "independent_validation/validation.json", {"status": "PASS", "actual_executed_episodes": 60,
            "network_updates": 0, "training_calls": 0, "comparison_csv": str(csv_path),
            "decision": "Proceed with preregistered seed43 replication regardless of performance direction"})
        state.update(independent_validation="PASS", independent_validation_csv=str(csv_path))
        completed = []
        for arm in MODES:
            check_preflight(audit)  # refuse changed code/config between arms
            path = PROFILES / f"{arm}-seed43-40k.json"
            config = load_run_config(path)
            state.update(phase="CUDA_training", current_variant=arm, current_training_seed=43,
                current_stage_target=40000, known_completed_steps=0, known_completed_epochs=0,
                optimizer_updates=0, development_training_started=True, completed_arms=completed,
                completed_production_steps=len(completed) * 40000, current_config_hash=config.config_hash,
                started_training_at_utc=utc_now(), training_initialization="from_zero")
            output = run_logged(["main.py", "--config", str(path)], console / f"training-{arm}-seed43.log", state, config=config)
            if "status=completed" not in output or "status=failed" in output:
                raise ValueError("Production training did not complete")
            state.update(phase="training_validation")
            proof = validate_training(config, 40000)
            stage = audit / arm / "stage_040000"
            publish(stage / "02_training_validation.json", proof)
            state.update(phase="CPU_final_frozen_evaluation", known_completed_steps=40000,
                         known_completed_epochs=80, optimizer_updates=1249)
            checkpoint = Path(proof["source_checkpoint"])
            job = make_job(arm + "43", checkpoint, proof["source_checkpoint_sha256"], SNAPSHOT, SCENES,
                           ROOT / f"logs/credit_evidence/20261031/final_validation/{arm}43")
            job_path = audit / "jobs" / f"{arm}43.json"
            job["job_path"] = str(job_path)
            publish(job_path, job)
            groups[arm + "43"], receipt = run_job(job_path, state, console / f"final-{arm}-seed43.log")
            publish(stage / "03_evaluation_validation.json", receipt)
            completed.append(arm)
            state.update(completed_arms=completed, completed_production_steps=len(completed) * 40000)
        state.update(phase="comparison")
        final_csv = write_comparison(groups, SCENES, audit / "matched_pair", "matched_pair_all_models")
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps_total=80000,
            active_child_pid=None, comparison_csv=str(final_csv), no_more_training_this_wave=True,
            completed_production_steps=80000)
        print("Independent validation and matched seed43 pair completed; no further experiment auto-start", flush=True)
    except BaseException as exc:
        state.update(status="failed", failed_phase=read_json(state.path).get("phase"), phase="failed", error=str(exc),
                     ended_at_utc=utc_now(), recovery="Preserved; no automatic restart or process action")
        raise
    finally:
        state.close()
        if read_json(state.path).get("active_child_pid") is None:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-directory", default=str(AUDIT))
    run_campaign(Path(parser.parse_args().audit_directory))
