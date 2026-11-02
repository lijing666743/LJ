"""Run actual shared-arm gates and mark ready only after every receipt passes."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from .d_responsibility_engineering import logged
from ..training.d_lr_campaign import digest, publish, source_fingerprints, utc_now

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"logs/engineering/shared_responsibility_20261029"
AUDIT=ROOT/"metadata/audits/ablations/20261029_shared_responsibility"


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    attempt=1
    while (OUT/f"regression_attempt_{attempt:02d}").exists():
        attempt+=1
    regression=OUT/f"regression_attempt_{attempt:02d}"
    regression.mkdir()
    def phase(name):
        state=json.loads((AUDIT/"run_state.json").read_text(encoding="utf-8"))
        if state.get("development_training_started"):
            raise ValueError("Do not run engineering over an active production campaign")
        state.update(phase=name,last_observed_at_utc=utc_now())
        (AUDIT/"run_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    phase("engineering_regression")
    tests=["test_d_event_credit","test_d_lr_optimizer","test_d_route_event_campaign","test_d_route_event_progress",
           "test_d_tx_pair_campaign","test_d_tx_pair_credit","test_d_tx_pair_progress","test_qmix_event_telemetry",
           "test_environment_gate0","test_d_responsibility_credit","test_d_responsibility_campaign",
           "test_d_responsibility_progress","test_c_feature_shared_backbone","test_shared_responsibility"]
    logged(["-m","pytest",*[f"tests/{name}.py" for name in tests],"-q","--basetemp",str(regression/"tmp"),
            "--junitxml",str(regression/"tests.xml")],regression/"console.log")
    cases=list(ET.parse(regression/"tests.xml").getroot().iter("testcase"))
    if not cases or any(case.find(tag) is not None for case in cases for tag in ("failure","error","skipped")):
        raise ValueError("Shared required tests did not all pass")
    for runtime in ("frozen","current","validate"):
        phase("engineering_config_parity_"+runtime)
        logged(["-m","src.diagnostics.shared_responsibility_config_parity",runtime],OUT/f"config-{runtime}.log")
    variants=("dual","shared","lr","event-dual","event-shared","tx-off","responsibility-dual")
    for variant in variants:
        for runtime in ("frozen","current","validate"):
            phase("engineering_default_parity_"+variant+"_"+runtime)
            logged(["-m","src.diagnostics.shared_responsibility_default_parity",runtime,variant],OUT/f"parity-{variant}-{runtime}.log")
    for device in ("cpu","cuda"):
        phase("engineering_full_restore_"+device)
        logged(["-m","src.diagnostics.shared_responsibility_engineering","--device",device],OUT/f"engineering-{device}.log")
    phase("engineering_final_only_pipeline")
    logged(["-m","src.diagnostics.shared_responsibility_pipeline"],OUT/"final-pipeline.log")
    from ..training.shared_responsibility_campaign import PROFILE,check_preflight
    from ..config import load_run_config
    from ..evaluation.shared_responsibility_final import prepare_reference,REFERENCE_NAME
    from ..frozen_pre_shared_responsibility_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    prepare_reference(AUDIT/REFERENCE_NAME)
    evidence=[regression/"tests.xml",OUT/"config_parity/validation.json",OUT/"final_pipeline/validation.json"]
    evidence += [OUT/f"default_parity/{variant}/validation.json" for variant in variants]
    evidence += [AUDIT/f"engineering/shared-responsibility-off/{device}/{name}.json"
                 for device in ("cpu","cuda") for name in ("01_actual256","02_resume","03_actual512","04_frozen")]
    for path in evidence[1:]:
        if json.loads(path.read_text(encoding="utf-8")).get("status")!="PASS":
            raise ValueError("Shared engineering evidence not PASS: "+str(path))
    config=load_run_config(PROFILE)
    proof={"schema":"shared_responsibility_preflight.v1","status":"PASS","created_at_utc":utc_now(),
           **{key:"PASS" for key in ("regression","config_parity","default_parity","cpu_restore","cuda_restore","final_only_pipeline")},
           "distinct_tests_passed":len(cases),"implementation_source_sha256":source_fingerprints(),
           "initial_test_setup_issue":"first_tests.xml retained: missing basetemp parent caused setup errors; required regression is executed separately with its parent created",
           "config_hash":config.config_hash,"config_file_sha256":digest(PROFILE),
           "authorization_sha256":digest(AUDIT/"authorization.json"),
           "evidence_sha256":{path.relative_to(ROOT).as_posix():digest(path) for path in evidence},
           "boundary":"Actual engineering only; production has not started; no intermediate production evaluations"}
    publish(AUDIT/"01_preflight.json",proof)
    check_preflight(config,AUDIT)
    state=json.loads((AUDIT/"run_state.json").read_text(encoding="utf-8"))
    if state.get("development_training_started"):
        raise ValueError("Production already started; never reset its state")
    state.update(status="ready",phase="all_engineering_passed_not_started",all_engineering_gates="PASS",
                 config_hash=config.config_hash,distinct_tests_passed=len(cases))
    (AUDIT/"run_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS","tests":len(cases),"production_started":False}),flush=True)


if __name__=="__main__":
    main()
