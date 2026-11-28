"""Execute actual gates before allowing one uniform-TD production arm."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from ..training.d_lr_campaign import ROOT,publish,read_json,digest,source_fingerprints,utc_now
from .shared_uniform_credit_engineering import logged

OUT=ROOT/"logs/engineering/shared_uniform_credit_20261030"
AUDIT=ROOT/"metadata/audits/ablations/20261030_shared_uniform_credit"
VARIANTS=("dual","shared","lr","event-dual","event-shared","tx-off","responsibility-dual","responsibility-shared")

def phase(value):
    state=read_json(AUDIT/"run_state.json")
    if state.get("development_training_started"):raise ValueError("Production already started; engineering refused")
    state.update(phase=value,last_observed_at_utc=utc_now())
    (AUDIT/"run_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def main():
    phase("engineering_regression")
    attempt=1
    while (OUT/f"regression_{attempt:02d}").exists():attempt+=1
    regression=OUT/f"regression_{attempt:02d}"
    regression.mkdir(parents=True)
    names=("test_d_event_credit","test_d_lr_optimizer","test_d_route_event_campaign","test_d_route_event_progress",
        "test_d_tx_pair_campaign","test_d_tx_pair_credit","test_d_tx_pair_progress","test_qmix_event_telemetry",
        "test_environment_gate0","test_d_responsibility_credit","test_d_responsibility_campaign","test_d_responsibility_progress",
        "test_c_feature_shared_backbone","test_shared_responsibility","test_shared_uniform_credit","test_shared_uniform_credit_campaign")
    logged(["-m","pytest",*[f"tests/{n}.py" for n in names],"-q","--basetemp",str(regression/"tmp"),"--junitxml",str(regression/"tests.xml")],regression/"console.log")
    cases=list(ET.parse(regression/"tests.xml").getroot().iter("testcase"))
    if not cases or any(c.find(t) is not None for c in cases for t in ("failure","error","skipped")):raise ValueError("Required tests not all PASS")
    # File workers avoid pre-importing the root src package and assert __file__.
    for runtime in ("frozen","current","validate"):
        phase("engineering_actual_config_parity_"+runtime)
        logged([str(ROOT/"src/diagnostics/shared_uniform_credit_config_parity.py"),runtime],OUT/f"config-{runtime}.log")
    for variant in VARIANTS:
        for runtime in ("frozen","current","validate"):
            phase("engineering_actual_default_parity_"+variant+"_"+runtime)
            logged([str(ROOT/"src/diagnostics/shared_uniform_credit_default_parity.py"),runtime,variant],OUT/f"parity-{variant}-{runtime}.log")
    evidence=[OUT/"config_parity/validation.json"]
    evidence += [OUT/f"config_parity/{r}_import_identity.json" for r in ("frozen","current")]
    evidence += [OUT/f"default_parity/{v}/{name}.json" for v in VARIANTS for name in ("validation","frozen_import_identity","current_import_identity")]
    for p in evidence:
        if read_json(p)["status"]!="PASS":raise ValueError("Actual source evidence not PASS")
    publish(AUDIT/"source_import_validation.json",{"status":"PASS","actual_imports_asserted":True,"default_variants":list(VARIANTS),
        "implementation_source_sha256":source_fingerprints(),"evidence_sha256":{str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in evidence}})
    for device in ("cpu","cuda"):
        phase("engineering_full_restore_"+device)
        logged(["-m","src.diagnostics.shared_uniform_credit_engineering","--device",device],OUT/f"engineering-{device}.log")
    phase("engineering_final_only_pipeline")
    logged(["-m","src.diagnostics.shared_uniform_credit_pipeline"],OUT/"final-pipeline.log")
    from ..evaluation.shared_uniform_credit_final import prepare_reference,REFERENCE_NAME
    from ..training.shared_uniform_credit_campaign import PROFILE,check_preflight
    from ..config import load_run_config
    from ..frozen_pre_shared_uniform_credit_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    prepare_reference(AUDIT/REFERENCE_NAME)
    evidence += [regression/"tests.xml",OUT/"final_pipeline/validation.json",AUDIT/"source_import_validation.json"]
    evidence += [AUDIT/f"engineering/shared-uniform-credit/{device}/{name}.json" for device in ("cpu","cuda") for name in ("01_actual256","02_resume","03_actual512","04_frozen")]
    for p in evidence:
        if p.suffix==".json" and read_json(p)["status"]!="PASS":raise ValueError("Actual gate not PASS: "+str(p))
    c=load_run_config(PROFILE)
    proof={"schema":"shared_uniform_credit_preflight.v1","status":"PASS","created_at_utc":utc_now(),
        **{k:"PASS" for k in ("regression","config_parity","default_parity","cpu_restore","cuda_restore","final_only_pipeline")},
        "distinct_tests_passed":len(cases),"implementation_source_sha256":source_fingerprints(),"config_hash":c.config_hash,
        "config_file_sha256":digest(PROFILE),"authorization_sha256":digest(AUDIT/"authorization.json"),
        "evidence_sha256":{str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in evidence},
        "initial_test_setup_issue":"First direct test command lacked basetemp parent; first full regression had243 passing tests and one stale old campaign test fixture pointing at completed production outputs. The fixture now uses isolated tmp outputs; all initial receipts retained; required full suite rerun.",
        "boundary":"Actual bounded engineering; no production performance yet"}
    publish(AUDIT/"01_preflight.json",proof)
    check_preflight(c,AUDIT)
    state=read_json(AUDIT/"run_state.json")
    state.update(status="ready",phase="all_engineering_passed_not_started",all_engineering_gates="PASS",config_hash=c.config_hash)
    (AUDIT/"run_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS","tests":len(cases),"production_started":False}),flush=True)

if __name__=="__main__":main()
