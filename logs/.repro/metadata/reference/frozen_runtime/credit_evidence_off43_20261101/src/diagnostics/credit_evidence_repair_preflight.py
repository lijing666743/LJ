"""Verify the numerical audit fix against saved production state, with zero training."""
from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ..config import load_run_config
from ..training.credit_evidence_protocol import ROOT, AUDIT, PROFILES
from ..training.credit_evidence_validation import validate_training, UNIFORM_FLAG_ABS_TOLERANCE
from ..training.credit_evidence_completion_recovery import RECOVERY, validate_failure_context
from ..training.d_lr_campaign import publish, read_json, digest, source_fingerprints
from .shared_uniform_credit_engineering import logged

BASE_OUT = ROOT / "logs/engineering/credit_evidence_validation_repair_20261101"
OUT = BASE_OUT


def main():
    global OUT
    import torch
    from ..models.qmix_trainer import implementation_fingerprints
    torch.set_num_threads(1)
    validate_failure_context(read_json(AUDIT / "run_state.json"), lock_exists=(AUDIT / "campaign.lock").exists())
    original = read_json(AUDIT / "01_preflight.json")["source_sha256"]
    current = source_fingerprints()
    changed = {p for p, h in original.items() if current.get(p) != h}
    added = set(current) - set(original)
    if changed != {"src/training/credit_evidence_validation.py"} or added != {
            "src/training/credit_evidence_completion_recovery.py", "src/diagnostics/credit_evidence_repair_preflight.py"}:
        raise ValueError("Source changes extend beyond the declared audit-only repair")
    frozen = read_json(Path(read_json(RECOVERY / "00_source_freeze.json")["snapshot"]) / "manifest.json")
    core = implementation_fingerprints()
    if any(frozen["files"].get(p) != h for p, h in core.items()):
        raise ValueError("Learning source differs from preserved pre-repair runtime")
    if OUT.exists():
        attempt = 2
        while (BASE_OUT / f"attempt_{attempt:02d}").exists():
            attempt += 1
        OUT = BASE_OUT / f"attempt_{attempt:02d}"
    names = ("test_credit_evidence_validation_roundoff", "test_credit_evidence_completion_recovery",
             "test_credit_evidence", "test_credit_evidence_off43_registration")
    logged(["-m", "pytest", *[f"tests/{n}.py" for n in names], "-q", "--basetemp", str(OUT / "tmp"),
            "--junitxml", str(OUT / "tests.xml")], OUT / "console.log")
    cases = list(ET.parse(OUT / "tests.xml").getroot().iter("testcase"))
    if not cases or any(c.find(t) is not None for c in cases for t in ("failure", "error", "skipped")):
        raise ValueError("Numerical repair regression not all PASS")
    config = load_run_config(PROFILES / "uniform-seed43-40k.json")
    aggregate_path = Path(config.artifact_paths()["aggregate_metrics"])
    aggregate = read_json(aggregate_path)
    rows = aggregate["updates"]
    if aggregate["environment_steps"] != 40000 or len(aggregate["episodes"]) != 80 or len(rows) != 1249:
        raise ValueError("Saved actual production counters differ")
    errors = {key: max(abs(row[key]-1.) for row in rows) for key in
              ("uniform_auxiliary_label_indicator", "responsibility_supervision_coefficient")}
    if any(v > UNIFORM_FLAG_ABS_TOLERANCE for v in errors.values()):
        raise ValueError("Deviation exceeds rounding tolerance")
    if any(row["responsibility_applied_samples"] <= 0 or row["responsibility_applied_samples"] != row["responsibility_label_samples"]
           or not math.isclose(row["responsibility_loss"], row["responsibility_optimized_loss"], abs_tol=1e-8) for row in rows):
        raise ValueError("Actual auxiliary targets/loss were not applied")
    publish(RECOVERY / "roundoff_diagnosis.json", {"status": "PASS", "actual_updates_checked": len(rows),
        "old_exact_unit_check_failures": sum(any(row[key] != 1. for key in errors) for row in rows),
        "max_unit_flag_error": errors, "unit_flag_abs_tolerance": UNIFORM_FLAG_ABS_TOLERANCE,
        "all_applied_samples_positive_and_equal_labels": True, "optimized_loss_matches_raw": True,
        "cause": "Sequential real-transition weighted unit flags differ from1 by a few ULPs; strict equality was an audit bug",
        "learning_source_sha256": core, "aggregate_sha256": digest(aggregate_path)})
    print("Numerical regression PASS; validating original36k and40k complete state without training", flush=True)
    actual = validate_training(config, 40000)
    publish(AUDIT / "uniform/stage_040000/02_training_validation.json", actual)
    evidence = [OUT / "tests.xml", OUT / "console.log", RECOVERY / "roundoff_diagnosis.json",
                RECOVERY / "immutable_inputs.json", RECOVERY / "old_native_exit.json",
                AUDIT / "uniform/stage_040000/02_training_validation.json",
                AUDIT / "responsibility/stage_040000/02_training_validation.json",
                AUDIT / "responsibility/stage_040000/03_evaluation_validation.json"]
    proof = {"status": "PASS", "tests_passed": len(cases), "new_training_steps": 0, "new_optimizer_updates": 0,
        "source_sha256": source_fingerprints(), "learning_source_sha256": core,
        "authorization_sha256": digest(RECOVERY / "authorization.json"),
        "evidence_sha256": {str(path): digest(path) for path in evidence},
        "repair_boundary": "Only validator unit-flag comparison changed; checkpoints/configs/learning implementation untouched",
        "actual_complete_state_training_validation": "PASS", "actual_steps": 40000,
        "actual_episodes": 80, "actual_optimizer_updates": 1249}
    publish(RECOVERY / "01_preflight.json", proof)
    from ..training.credit_evidence_completion_recovery import check_preflight
    check_preflight()
    print(json.dumps({"status": "PASS", "tests": len(cases), "retraining_steps": 0,
                      "next_phase": "only_missing_uniform43_frozen_evaluation_and_comparison"}), flush=True)


if __name__ == "__main__":
    main()
