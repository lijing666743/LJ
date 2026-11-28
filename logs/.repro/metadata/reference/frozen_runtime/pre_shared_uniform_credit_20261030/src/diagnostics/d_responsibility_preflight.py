"""Execute bounded engineering gates; never launch development training."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from .d_responsibility_engineering import logged
from ..training.d_lr_campaign import digest, publish, source_fingerprints, utc_now

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/engineering/d_responsibility_20261028"
AUDIT = ROOT / "metadata/audits/ablations/20261027_d_responsibility"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tests = ["test_d_event_credit", "test_d_lr_optimizer", "test_d_route_event_campaign",
             "test_d_route_event_progress", "test_d_tx_pair_campaign", "test_d_tx_pair_credit",
             "test_d_tx_pair_progress", "test_qmix_event_telemetry", "test_environment_gate0",
             "test_d_responsibility_credit", "test_d_responsibility_campaign", "test_d_responsibility_progress"]
    command = ["-m", "pytest", *[f"tests/{name}.py" for name in tests], "-q",
               "--basetemp", str(OUT / "regression_tmp"), "--junitxml", str(OUT / "regression.xml")]
    logged(command, OUT / "regression_console.log")
    cases = list(ET.parse(OUT / "regression.xml").getroot().iter("testcase"))
    if not cases or any(case.find(tag) is not None for case in cases for tag in ("failure", "error", "skipped")):
        raise ValueError("required regression tests did not all pass")
    for runtime in ("frozen", "current", "validate"):
        logged(["-m", "src.diagnostics.d_responsibility_config_parity", runtime],
               OUT / f"config-parity-{runtime}.log")
    for variant in ("dual", "shared", "lr", "event-dual", "event-shared", "tx-off"):
        for runtime in ("frozen", "current", "validate"):
            logged(["-m", "src.diagnostics.d_responsibility_default_parity", runtime, variant],
                   OUT / f"parity-{variant}-{runtime}.log")
    for device in ("cpu", "cuda"):
        logged(["-m", "src.diagnostics.d_responsibility_engineering", "--device", device],
               OUT / f"engineering-{device}.log")
    logged(["-m", "src.diagnostics.d_responsibility_pipeline"], OUT / "pipeline.log")
    from ..training.d_responsibility_campaign import load_campaign_configs, PROFILE_DIRECTORY, check_preflight
    from ..evaluation.d_responsibility_progress import prepare_reference, REFERENCE_NAME
    from ..frozen_pre_d_responsibility_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    configurations = load_campaign_configs(PROFILE_DIRECTORY)
    prepare_reference(AUDIT / REFERENCE_NAME)
    evidence = [OUT / "regression.xml", OUT / "config_parity/validation.json", OUT / "progress_integration/validation.json"]
    evidence += [OUT / f"default_parity/{variant}/validation.json"
                 for variant in ("dual", "shared", "lr", "event-dual", "event-shared", "tx-off")]
    evidence += [AUDIT / f"engineering/d-responsibility-off/{device}/{name}.json"
                 for device in ("cpu", "cuda")
                 for name in ("01_actual256", "02_resume", "03_actual512", "04_frozen")]
    for path in evidence[1:]:
        if json.loads(path.read_text(encoding="utf-8")).get("status") != "PASS":
            raise ValueError("engineering evidence is not PASS: " + str(path))
    profiles = {variant: {str(step): {"path": path.relative_to(ROOT).as_posix(),
                  "config_hash": config.config_hash, "file_sha256": digest(path)}
                  for step, (path, config) in stages.items()} for variant, stages in configurations.items()}
    proof = {"schema": "d_responsibility_campaign_preflight.v1", "status": "PASS", "created_at_utc": utc_now(),
             "engineering_validation": "PASS", "cuda_validation": "PASS", "default_regression": "PASS",
             "telemetry_neutrality": "PASS", "pipeline_validation": "PASS", "distinct_tests_passed": len(cases),
             "initial_test_setup_issue": "Initial new-test invocation lacked parent temp directory; preserved tests_first.xml. All required tests executed successfully after directory creation.",
             "configurations": profiles, "implementation_source_sha256": source_fingerprints(),
             "evidence_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in evidence},
             "authorization_sha256": digest(AUDIT / "authorization.json"),
             "reference_sha256": digest(AUDIT / REFERENCE_NAME),
             "predecessor_completion_evidence_sha256": digest(AUDIT / "predecessor_completion_evidence.json"),
             "boundary": "Engineering horizons32/4 are not development605 scores; development training has not started"}
    publish(AUDIT / "01_preflight.json", proof)
    check_preflight(configurations, AUDIT)
    publish(AUDIT / "run_state.json", {"schema": "d_responsibility_campaign_state.v1", "status": "ready",
        "phase": "engineering_passed_not_started", "development_training_started": False, "seed": 42,
        "ordered_variants": ["d-responsibility-off"], "target_steps_per_variant": 40000,
        "total_authorized_real_steps": 40000, "active_child_pid": None,
        "extra_seed_authorized": False, "extra_budget_authorized": False, "all_engineering_gates": "PASS",
        "created_at_utc": utc_now(), "source_python_files": len(proof["implementation_source_sha256"])})
    print(json.dumps({"status": "PASS", "gate": "all_engineering", "tests": len(cases),
                      "development_training_started": False}), flush=True)


if __name__ == "__main__":
    main()
