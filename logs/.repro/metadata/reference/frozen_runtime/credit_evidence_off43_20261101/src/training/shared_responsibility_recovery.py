"""One human-authorized exact recovery after the 2026-10-29 Windows restart.

The learning code and configuration are immutable. This wrapper owns only the
incident evidence, one explicit periodic resume, and the existing final checks.
It never retries a child or starts another experimental arm.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .d_lr_campaign import (CampaignState, PROGRESS, digest, expected_updates,
    parse_resume_check, publish, read_json, source_fingerprints, utc_now)
from .shared_responsibility_campaign import (ARM, AUDIT, PROFILE, ROOT,
    record_completed_docs, validate_config, validate_training_stage)

RECOVERY = AUDIT / "recovery_20261029"
SELF = "src/training/shared_responsibility_recovery.py"


def validate_original_sources(expected, current, allowed_new):
    if any(current.get(name) != value for name, value in expected.items()):
        raise ValueError("An original accepted source changed; recovery rejected")
    if set(current) - set(expected) != set(allowed_new):
        raise ValueError("Unexpected added source; recovery rejected")


def claim_once(path, payload):
    """An exclusive durable claim, never a retry or replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def environment():
    return {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}


def verify_no_other_owner():
    """Require an actual OS inventory, rather than guessing from stale PIDs."""
    if os.name != "nt":
        raise ValueError("This explicit incident recovery requires Windows OS evidence")
    script = ("$ErrorActionPreference='Stop'; $p=@(Get-CimInstance Win32_Process "
        "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Where-Object {"
        f"$_.ProcessId -ne {os.getpid()} -and "
        "($_.CommandLine -match 'shared_responsibility_recovery|shared_responsibility_campaign|shared-responsibility-off-seed42-40k')}); "
        "@{checked_at_utc=[datetime]::UtcNow.ToString('o');other_campaign_process_count=$p.Count;"
        "last_boot_utc=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToUniversalTime().ToString('o')} | ConvertTo-Json -Compress")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    proof = json.loads(result.stdout)
    if proof["other_campaign_process_count"] != 0:
        raise ValueError("Another campaign process exists; duplicate recovery rejected")
    return proof


def run_file_logged(arguments, path, state, *, config=None):
    """Give the child a real file, avoiding a live chat/pipe dependency."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        child = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", *arguments],
            cwd=ROOT, env=environment(), stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        state.update(active_child_pid=child.pid, active_console=str(path))
        with path.open(encoding="utf-8", errors="replace") as reader:
            while True:
                line = reader.readline()
                if line:
                    match = PROGRESS.search(line) if config is not None else None
                    if match:
                        epoch, _, step, rate, epsilon, loss, reward, done, generated = match.groups()
                        state.update(known_completed_epochs=int(epoch), known_completed_steps=int(step),
                            optimizer_updates=expected_updates(config, int(step)),
                            known_recomputed_steps=min(2000, max(0, int(step) - 4000)),
                            last_learning_rate=float(rate), last_epsilon=float(epsilon),
                            last_loss=None if loss == "None" else float(loss),
                            last_episode_reward=float(reward), last_episode_completed=int(done),
                            last_episode_generated=int(generated), progress_source="actual_recovery_training_console")
                elif child.poll() is not None:
                    break
                else:
                    time.sleep(0.5)
        code = child.wait()
        state.update(active_child_pid=None)
    if code:
        raise RuntimeError(f"Recovery child exited {code}: {path}")
    return path.read_text(encoding="utf-8")


def validate_recovery_source(config, data, checkpoint):
    from ..models.qmix_trainer import CHECKPOINT_SCHEMA, implementation_fingerprints, validate_checkpoint_contract
    from .d_responsibility_campaign import validate_credit, validate_history, validate_optimizer
    from .d_lr_campaign import finite_tensors
    validate_config(config)
    expected = Path(config.artifact_paths()["checkpoint_directory"]).resolve() / "step_004000.pt"
    if (Path(checkpoint).resolve() != expected or data.get("schema") != CHECKPOINT_SCHEMA
            or data.get("kind") != "periodic" or data.get("config_hash") != config.config_hash
            or data.get("steps") != 4000 or data.get("next_episode") != 8
            or data.get("update_count") != expected_updates(config, 4000)
            or data.get("implementation_source_sha256") != implementation_fingerprints()
            or data.get("budget_extension") is not None):
        raise ValueError("Recovery requires the original identical-config 4k periodic state")
    validate_checkpoint_contract(data)
    history = validate_history(data, config, 4000, None)
    optimizer = validate_optimizer(data, config)
    credit = validate_credit(data, config, 4000)
    finite = finite_tensors({key: data[key] for key in ("online", "target", "optimizer")})
    return {"status": "PASS", "checkpoint": str(expected), "checkpoint_sha256": digest(checkpoint),
        "source_steps": 4000, "source_episodes": 8, "source_optimizer_updates": data["update_count"],
        "finite_tensor_count": finite, "optimizer_parameter_groups": optimizer, **history, **credit}


def check_sources_and_evidence(config, recovery):
    preflight = read_json(AUDIT / "01_preflight.json")
    if preflight["status"] != "PASS" or preflight["config_hash"] != config.config_hash:
        raise ValueError("Original preflight is not accepted")
    validate_original_sources(preflight["implementation_source_sha256"], source_fingerprints(), {SELF})
    if digest(PROFILE) != preflight["config_file_sha256"] or digest(AUDIT / "authorization.json") != preflight["authorization_sha256"]:
        raise ValueError("Original configuration/authorization changed")
    for relative, expected in preflight["evidence_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Original engineering evidence changed: " + relative)
    proof = read_json(recovery / "recovery_test_validation.json")
    if proof["status"] != "PASS" or proof["recovery_source_sha256"] != digest(Path(__file__)):
        raise ValueError("Actual recovery tests are not PASS for this wrapper")
    if digest(ROOT / proof["junit_path"]) != proof["junit_sha256"]:
        raise ValueError("Recovery test evidence changed")
    from ..frozen_pre_shared_responsibility_runtime import verify_frozen_runtime
    from ..evaluation.shared_responsibility_final import load_reference
    verify_frozen_runtime(ROOT)
    load_reference(AUDIT / "original_four_cell_reference.json")


def prepare_recovery(recovery):
    """Preserve the incident and exercise actual CUDA restoration, with zero steps."""
    from ..config import load_run_config
    from ..models.qmix_continuation import load_continuation_checkpoint
    config = load_run_config(PROFILE)
    validate_config(config)
    check_sources_and_evidence(config, recovery)
    absence = verify_no_other_owner()
    saved = read_json(AUDIT / "run_state.json")
    if (saved["known_completed_steps"] != 6000 or saved["known_completed_epochs"] != 12
            or saved.get("recovery_id") is not None):
        raise ValueError("Unexpected incident state; do not reset an existing recovery")
    if datetime.fromisoformat(saved["last_observed_at_utc"]) >= datetime.fromisoformat(absence["last_boot_utc"]):
        raise ValueError("No intervening OS reboot; recovery safety evidence differs")
    snapshot = recovery / "original_scene"
    snapshot.mkdir(exist_ok=False)
    files = [*AUDIT.glob("*.json"), AUDIT / "campaign.lock", Path(saved["active_console"]),
        ROOT / "logs/ablations/shared_responsibility/seed42/campaign_console/supervisor_native_session.log"]
    hashes = {}
    for index, path in enumerate(files):
        destination = snapshot / f"{index:02d}_{path.name}"
        shutil.copy2(path, destination)
        hashes[str(path)] = {"sha256": digest(path), "backup": str(destination)}
    checkpoint = Path(config.artifact_paths()["checkpoint_directory"]) / "step_004000.pt"
    source = validate_recovery_source(config, load_continuation_checkpoint(checkpoint), checkpoint)
    claim_once(recovery / "authorization.json", {"schema": "shared_responsibility_explicit_recovery.v1",
        "created_at_utc": utc_now(), "human_request": "现在去检查一下为啥故障问题，然后排除故障，继续实验",
        "target_logical_steps": 40000, "seed": 42, "same_configuration": True,
        "resume_checkpoint_steps": 4000, "last_console_steps": 6000,
        "known_recomputed_real_steps": 2000, "additional_inflight_steps_unknown": True,
        "one_explicit_recovery_training_invocation": True, "automatic_retry": False,
        "intermediate_frozen_evaluation": False, "final_frozen_records": 20,
        "no_additional_seeds_or_experiments": True})
    publish(recovery / "incident_validation.json", {"status": "PASS",
        "cause": "Windows planned servicing/update restarts interrupted the host and all original processes",
        "system_events_sha256": digest(recovery / "system_events.json"), "process_absence": absence,
        "source_validation": source, "preserved_original_files": hashes,
        "original_source_sha256": read_json(AUDIT / "01_preflight.json")["implementation_source_sha256"],
        "recovery_source_sha256": digest(Path(__file__)), "no_learning_code_or_config_changes": True})
    console = recovery / "restore_check_console.log"
    with console.open("x", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, "-u", "-B", "-X", "utf8", "main.py", "--config", str(PROFILE),
            "--resume-from", str(checkpoint), "--check-resume"], cwd=ROOT, env=environment(),
            stdout=output, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("Actual CUDA recovery verification failed; preserved console")
    restored = parse_resume_check(console.read_text(encoding="utf-8"), source_steps=4000,
        source_updates=97, target_steps=40000)
    publish(recovery / "restore_validation.json", {**restored, "checkpoint_sha256": digest(checkpoint),
        "verification_executed_steps": 0, "verification_optimizer_updates": 0,
        "known_future_recomputation_due_to_unpersisted_progress": 2000})
    publish(recovery / "ready.json", {"status": "PASS", "config_hash": config.config_hash,
        "recovery_source_sha256": digest(Path(__file__)), "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint), "authorization_sha256": digest(recovery / "authorization.json"),
        "restore_validation_sha256": digest(recovery / "restore_validation.json"),
        "incident_validation_sha256": digest(recovery / "incident_validation.json")})
    print("Explicit same-config CUDA recovery is ready; no training steps executed", flush=True)


def validate_final_prefix(config, checkpoint, expected_hash):
    from ..models.qmix_continuation import load_continuation_checkpoint, state_digest
    if digest(checkpoint) != expected_hash:
        raise ValueError("Original 4k checkpoint changed")
    source = load_continuation_checkpoint(checkpoint)
    final = load_continuation_checkpoint(config.artifact_paths()["final_checkpoint"])
    if (state_digest(source["episodes"]) != state_digest(final["episodes"][:8])
            or state_digest(source["updates"]) != state_digest(final["updates"][:97])):
        raise ValueError("Recovered final history prefix differs from original 4k state")
    return {"status": "PASS", "unchanged_original_checkpoint_sha256": expected_hash,
        "original_episode_prefix": 8, "original_update_prefix": 97, "prefix_exact": True,
        "factual_logical_steps": 40000, "known_discarded_recomputed_steps": 2000,
        "total_executed_real_steps_at_least": 42000, "additional_inflight_steps_unknown": True}


def run_recovery(recovery):
    from ..config import load_run_config
    config = load_run_config(PROFILE)
    validate_config(config)
    check_sources_and_evidence(config, recovery)
    ready = read_json(recovery / "ready.json")
    for field, path in (("authorization_sha256", recovery / "authorization.json"),
                        ("restore_validation_sha256", recovery / "restore_validation.json"),
                        ("incident_validation_sha256", recovery / "incident_validation.json"),
                        ("recovery_source_sha256", Path(__file__)), ("checkpoint_sha256", Path(ready["checkpoint"]))):
        if digest(path) != ready[field]:
            raise ValueError("Explicit recovery evidence identity changed: " + field)
    if ready["status"] != "PASS" or ready["config_hash"] != config.config_hash:
        raise ValueError("Recovery has no matching ready gate")
    absence = verify_no_other_owner()
    claim_once(recovery / "recovery_started.json", {"pid": os.getpid(), "started_at_utc": utc_now(),
        "ready_sha256": digest(recovery / "ready.json"), "os_inventory": absence})
    # Archive the old lock only after a real OS reboot and zero other owners.
    lock = AUDIT / "campaign.lock"
    incident = read_json(recovery / "incident_validation.json")
    if digest(lock) != incident["preserved_original_files"][str(lock)]["sha256"]:
        raise ValueError("Old campaign lock changed; preserve and refuse takeover")
    lock.rename(recovery / "original_campaign.lock")
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    state = CampaignState(AUDIT / "run_state.json")
    try:
        state.update(status="running", phase="CUDA_training_recovered", active_child_pid=None,
            campaign_pid=os.getpid(), recovery_id=recovery.name, recovery_started_at_utc=utc_now(),
            recovery_source_checkpoint=ready["checkpoint"], recovery_restore_validation=str(recovery / "restore_validation.json"),
            original_last_console_steps=6000, known_recomputed_steps=0, recomputation_required_steps=2000,
            known_completed_steps=4000, known_completed_epochs=8, optimizer_updates=97,
            training_invocations=2, exact_periodic_resume=True, current_stage_target=40000,
            native_exec_session_id=None, supervision="independent_hidden_process_with_direct_file_child_console")
        state.start()
        output = run_file_logged(["main.py", "--config", str(PROFILE), "--resume-from", ready["checkpoint"]],
            recovery / "training_console.log", state, config=config)
        if "status=completed" not in output or "status=failed" in output:
            raise ValueError("Recovered training did not report successful completion")
        state.update(phase="training_validation")
        prefix = validate_final_prefix(config, ready["checkpoint"], ready["checkpoint_sha256"])
        publish(recovery / "final_recovery_history_validation.json", prefix)
        proof = validate_training_stage(config, 40000)
        proof.update(schema="shared_responsibility_training.v1", initialization="from_zero_original_Shared",
            intermediate_frozen_evaluation=False, explicit_recovery_history=prefix)
        stage = AUDIT / ARM / "stage_040000"
        publish(stage / "02_training_validation.json", proof)
        state.update(phase="CPU_final_frozen_evaluation", known_completed_steps=40000,
            known_completed_epochs=80, optimizer_updates=1249, training_validation="PASS")
        run_file_logged(["-m", "src.evaluation.shared_responsibility_final", "--config", str(PROFILE),
            "--audit-directory", str(AUDIT)], recovery / "final_evaluation_console.log", state)
        evaluation, comparison = read_json(stage / "03_evaluation_validation.json"), read_json(stage / "04_comparison.json")
        if (evaluation.get("status") != "PASS" or evaluation.get("network_updates") != 0
                or evaluation.get("training_calls") != 0 or evaluation.get("total_records") != 20
                or evaluation.get("new_checkpoint_steps") != [40000] or comparison.get("status") != "PASS"):
            raise ValueError("Recovered final evaluation/comparison not accepted")
        record_completed_docs(config, AUDIT)
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps_total=40000,
            final_training_validation="PASS", final_evaluation_validation="PASS", comparison_path=str(stage / "04_comparison.json"),
            comparison_csv=comparison["comparison_csv"], no_more_training_authorized=True)
    except BaseException as exc:
        state.update(status="failed", phase="failed", error=str(exc), ended_at_utc=utc_now(),
            recovery="Explicit recovery failed; preserve all artifacts; no automatic retry")
        raise
    finally:
        state.close()
        if read_json(state.path).get("active_child_pid") is None and lock.read_text() == str(os.getpid()):
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--recovery-directory", type=Path, default=RECOVERY)
    args = parser.parse_args()
    if args.recovery_directory.resolve() != RECOVERY.resolve():
        raise ValueError("Only this fixed human-authorized incident may be recovered")
    (prepare_recovery if args.action == "prepare" else run_recovery)(args.recovery_directory)


if __name__ == "__main__":
    main()
