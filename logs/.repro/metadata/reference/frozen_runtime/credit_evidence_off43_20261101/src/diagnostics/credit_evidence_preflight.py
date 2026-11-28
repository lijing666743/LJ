"""Real seed43 CPU/CUDA restore, old-model source and selective-eval gates."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from ..training.credit_evidence_protocol import (ROOT, AUDIT, PROFILES, SNAPSHOT, MODES, WORKER,
    make_job, read_verified_result, validate_config, verify_snapshot)
from ..training.credit_evidence_validation import validate_training
from ..training.d_lr_campaign import read_json, publish, digest, source_fingerprints, parse_resume_check

BASE_OUT = ROOT / "logs/engineering/credit_evidence_20261031"
OUT = BASE_OUT


def logged(args, path, *, expected_success=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-u", "-B", "-X", "utf8", *map(str, args)], cwd=ROOT,
                                 stdout=stream, stderr=subprocess.STDOUT, check=False)
    text = path.read_text(encoding="utf-8")
    if (process.returncode == 0) != expected_success:
        raise RuntimeError(f"Engineering command unexpected exit {process.returncode}: {path}")
    return text


def main():
    global OUT
    from ..config import load_run_config
    import torch
    torch.set_num_threads(1)
    if read_json(AUDIT / "run_state.json").get("campaign_started"):
        raise ValueError("Production already started")
    if OUT.exists():
        attempt = 2
        while (BASE_OUT / f"attempt_{attempt:02d}").exists():
            attempt += 1
        OUT = BASE_OUT / f"attempt_{attempt:02d}"
    evidence = []
    names = ("test_credit_evidence", "test_environment_gate0", "test_shared_uniform_credit", "test_shared_uniform_credit_campaign",
             "test_shared_responsibility", "test_c_feature_shared_backbone", "test_d_lr_optimizer", "test_d_event_credit")
    logged(["-m", "pytest", *[f"tests/{name}.py" for name in names], "-q", "--basetemp", str(OUT / "tmp"),
            "--junitxml", str(OUT / "tests.xml")], OUT / "regression.log")
    cases = list(ET.parse(OUT / "tests.xml").getroot().iter("testcase"))
    if not cases or any(c.find(t) is not None for c in cases for t in ("failure", "error", "skipped")):
        raise ValueError("Regression suite not all PASS")
    evidence.append(OUT / "tests.xml")
    print(f"Regression PASS: {len(cases)} cases; directory={OUT}", flush=True)
    # Model identity and selected-suite behavior exercised on known scenes only.
    # New independent validation scenes remain untouched until production launch.
    reference = read_json(ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit/original_shared_credit_reference.json")
    for label in ("responsibility42", "off42", "uniform42"):
        old_job = read_json(AUDIT / "jobs" / f"{label}.json")
        verify_snapshot(old_job["runtime"], old_job["runtime_manifest_sha256"])
        candidates = [BASE_OUT / "jobs" / f"{label}.json", *sorted(BASE_OUT.glob(f"attempt_*/jobs/{label}.json"))]
        reusable = [p for p in candidates if p.exists() and (Path(read_json(p)["output"]) / "validation.json").exists()]
        if reusable:
            job_path = reusable[0]
            job = read_json(job_path)
            if any(job[key] != old_job[key] for key in ("checkpoint", "checkpoint_sha256", "runtime", "runtime_manifest_sha256", "worker_sha256")) or job["scenes"] != [1042]:
                raise ValueError("Known-scene cache source differs")
        else:
            job = make_job(label, old_job["checkpoint"], old_job["checkpoint_sha256"], old_job["runtime"], [1042], OUT / "known_scene" / label)
            job_path = OUT / "jobs" / f"{label}.json"
            job["job_path"] = str(job_path)
            publish(job_path, job)
            logged([WORKER, "--job", job_path], OUT / f"known-scene-{label}.log")
        records, receipt = read_verified_result(job)
        if label in ("responsibility42", "off42"):
            name = "D-Shared" if label == "responsibility42" else "Shared−Responsibility"
            original_path = ROOT / reference["cells"][name]["records_path"]
        else:
            point = read_json(ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit/shared-uniform-credit/points/step_040000.json")
            original_path = ROOT / point["records_path"]
        original = next(json.loads(line) for line in original_path.read_text(encoding="utf-8").splitlines()
                        if json.loads(line)["method_id"] == "c_feature_credit_qmix" and json.loads(line)["evaluation_seed"] == 1042)
        for key in ("metrics", "external_trace_sha256", "action_trace_sha256", "hidden_trace_sha256"):
            if records[0][key] != original[key]:
                raise ValueError("Selective worker differs from original evaluator: " + label + ":" + key)
        evidence.append(Path(job["output"]) / "validation.json")
        print(f"Known-scene exact reproduction PASS: {label}; cached={bool(reusable)}", flush=True)
    for arm in MODES:
        validate_config(load_run_config(PROFILES / f"{arm}-seed43-40k.json"), arm)
        for device in ("cpu", "cuda"):
            path64, path128 = (PROFILES / f"engineering-{arm}-{device}-{n}.json" for n in (64, 128))
            first_config, second_config = load_run_config(path64), load_run_config(path128)
            first_checkpoint = Path(first_config.artifact_paths()["checkpoint_directory"]) / "final.pt"
            if not first_checkpoint.exists():
                output = logged(["main.py", "--config", path64], OUT / f"{arm}-{device}-64.log")
                if "status=completed" not in output:
                    raise ValueError("Actual engineering training completion missing")
            first = validate_training(first_config, 64)
            directory = OUT / arm / device
            publish(directory / "01_actual64.json", first)
            args = ["main.py", "--config", path128, "--resume-from", first["source_checkpoint"], "--extend-training-budget"]
            second_exists = (Path(second_config.artifact_paths()["checkpoint_directory"]) / "final.pt").exists()
            if second_exists:
                cached = sorted(BASE_OUT.glob(f"**/{arm}/{device}/02_restore.json"))
                if not cached:
                    raise ValueError("Completed engineering extension has no actual zero-step restore receipt")
                restore = read_json(cached[0])
                if (restore.get("status") != "PASS" or restore.get("source_steps") != 64
                        or restore.get("source_optimizer_updates") != first["optimizer_updates"]
                        or restore.get("target_steps") != 128 or restore.get("environment_steps_executed") != 0
                        or restore.get("optimizer_updates_executed") != 0 or restore.get("replayed_environment_steps") != 0):
                    raise ValueError("Cached actual restore receipt differs")
            else:
                output = logged([*args, "--check-resume"], OUT / f"{arm}-{device}-resume-check.log")
                restore = parse_resume_check(output, source_steps=64, source_updates=first["optimizer_updates"], target_steps=128)
            publish(directory / "02_restore.json", restore)
            if not second_exists:
                logged(args, OUT / f"{arm}-{device}-128.log")
            second = validate_training(second_config, 128, previous=first, restore_verification=restore)
            publish(directory / "03_actual128.json", second)
            other = "uniform" if arm == "responsibility" else "responsibility"
            wrong = PROFILES / f"negative-restore-{arm}-{device}-128.json"
            wrong_data = read_json(PROFILES / f"engineering-{other}-{device}-128.json")
            for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
                wrong_data["output"][key] = f"{prefix}/engineering/credit_evidence_20261031/negative_restore/{arm}/{device}"
            publish(wrong, wrong_data)
            rejected = logged(["main.py", "--config", wrong, "--resume-from", first["source_checkpoint"],
                               "--extend-training-budget", "--check-resume"], OUT / f"{arm}-{device}-wrong-mode.log", expected_success=False)
            if "cannot change scientific settings" not in rejected.lower():
                raise ValueError("Cross-mode rejection lacks identity reason")
            publish(directory / "04_cross_mode_rejected.json", {"status": "PASS", "log": str(OUT / f"{arm}-{device}-wrong-mode.log")})
            evidence.extend(directory / name for name in ("01_actual64.json", "02_restore.json", "03_actual128.json", "04_cross_mode_rejected.json"))
            print(f"Actual complete restore and wrong-mode rejection PASS: {arm}/{device}", flush=True)
    from ..models.qmix_trainer import implementation_fingerprints
    old = read_json(ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit/shared-uniform-credit/stage_040000/02_training_validation.json")
    # Existing implementation files are byte-pinned in the snapshot; no scientific code edits.
    frozen = read_json(SNAPSHOT / "manifest.json")
    if any(frozen["files"].get(path) != value for path, value in implementation_fingerprints().items()):
        raise ValueError("Learning implementation changed during preparation")
    proof = {"schema": "credit_evidence_preflight.v1", "status": "PASS", "distinct_tests": len(cases),
        "source_sha256": source_fingerprints(), "authorization_sha256": digest(AUDIT / "authorization.json"),
        "protocol_sha256": digest(AUDIT / "protocol.json"), "snapshot_manifest_sha256": digest(SNAPSHOT / "manifest.json"),
        "configs": {arm: {"config_hash": load_run_config(PROFILES / f"{arm}-seed43-40k.json").config_hash,
                           "file_sha256": digest(PROFILES / f"{arm}-seed43-40k.json")} for arm in MODES},
        "evidence_sha256": {str(path): digest(path) for path in evidence},
        "gates": ["Gate0", "known_scene_exact_selective_evaluation", "strict_actual_frozen_imports", "CPU_CUDA_nonempty_complete_restore", "cross_mode_rejected", "independent_scene_disjointness", "no_retry_tests"],
        "engineering_steps": "4 pairs of64->128; 512 newly executed steps, separate from80000 production",
        "boundary": "Known-scene reproduction and horizon16 engineering are not new production results"}
    publish(AUDIT / "01_preflight.json", proof)
    from ..training.credit_evidence_campaign import check_preflight
    check_preflight()
    from ..training.d_lr_campaign import CampaignState
    CampaignState(AUDIT / "run_state.json").update(status="ready", phase="all_engineering_passed_not_started", engineering="PASS")
    print(json.dumps({"status": "PASS", "tests": len(cases), "production_started": False}), flush=True)


if __name__ == "__main__":
    main()
