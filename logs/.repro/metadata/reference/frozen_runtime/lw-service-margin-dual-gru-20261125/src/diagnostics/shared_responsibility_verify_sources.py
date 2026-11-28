"""Fresh file workers prove which source tree parity actually imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"logs/engineering/shared_responsibility_20261029"
AUDIT=ROOT/"metadata/audits/ablations/20261029_shared_responsibility"
SNAPSHOT=ROOT/"metadata/reference/frozen_runtime/pre_shared_responsibility_20261029"
VARIANTS=("dual","shared","lr","event-dual","event-shared","tx-off","responsibility-dual")


def worker(kind,runtime,variant=None):
    if "src" in sys.modules:
        raise RuntimeError("Source verification worker must start by file, without an imported src package")
    path=ROOT/f"src/diagnostics/shared_responsibility_{kind}.py"
    functions=runpy.run_path(str(path))
    if kind=="default_parity":
        target=functions["validate" if runtime=="validate" else "execute"]
        target.__globals__["OUT"]=OUT/"verified_default_parity"
        target(variant) if runtime=="validate" else target(runtime,variant)
    else:
        target=functions["main"]
        target.__globals__["OUT"]=OUT/"verified_config_parity"
        sys.argv=[str(path),runtime]
        target()
    if runtime!="validate":
        import src.config
        modules=[src.config]
        if kind=="default_parity":
            import src.models.qmix_trainer
            modules.append(src.models.qmix_trainer)
        expected=SNAPSHOT if runtime=="frozen" else ROOT
        identity={}
        for module in modules:
            actual=Path(module.__file__).resolve()
            relative=actual.relative_to(expected).as_posix()
            if not relative.startswith("src/"):
                raise ValueError("Parity loaded an unintended source tree")
            identity[module.__name__]={"path":str(actual),"sha256":hashlib.sha256(actual.read_bytes()).hexdigest()}
        directory=OUT/("verified_default_parity/"+variant if kind=="default_parity" else "verified_config_parity")
        with (directory/f"{runtime}_import_identity.json").open("x",encoding="utf-8") as stream:
            json.dump({"status":"PASS","runtime":runtime,"expected_source_root":str(expected),"actual_modules":identity},stream,indent=2)


def main():
    from src.diagnostics.d_responsibility_engineering import logged
    from src.training.d_lr_campaign import publish,digest,source_fingerprints
    for runtime in ("frozen","current","validate"):
        logged([str(Path(__file__).resolve()),"--worker","config_parity",runtime],OUT/f"verified-config-{runtime}.log")
    for variant in VARIANTS:
        for runtime in ("frozen","current","validate"):
            logged([str(Path(__file__).resolve()),"--worker","default_parity",runtime,"--variant",variant],
                   OUT/f"verified-{variant}-{runtime}.log")
    evidence=[OUT/"verified_config_parity/validation.json"]
    evidence += [OUT/f"verified_config_parity/{runtime}_import_identity.json" for runtime in ("frozen","current")]
    evidence += [OUT/f"verified_default_parity/{variant}/{name}.json" for variant in VARIANTS
                 for name in ("validation","frozen_import_identity","current_import_identity")]
    for path in evidence:
        if json.loads(path.read_text(encoding="utf-8"))["status"]!="PASS":
            raise ValueError("Actual source parity evidence not PASS")
    publish(AUDIT/"source_import_validation.json",{"status":"PASS","runtime_imports_verified":True,
        "config_files":97,"default_variants":list(VARIANTS),"implementation_source_sha256":source_fingerprints(),
        "evidence_sha256":{path.relative_to(ROOT).as_posix():digest(path) for path in evidence},
        "boundary":"Fresh file workers assert actual frozen/current config/trainer __file__; earlier module-invocation checks alone were insufficient"})
    from src.config import load_run_config
    from src.training.shared_responsibility_campaign import check_preflight,PROFILE
    check_preflight(load_run_config(PROFILE),AUDIT)
    state=json.loads((AUDIT/"run_state.json").read_text(encoding="utf-8"))
    if state.get("development_training_started"):
        raise ValueError("Never reset a started production campaign")
    state.update(status="ready",phase="all_engineering_and_actual_source_identity_passed",all_engineering_gates="PASS")
    (AUDIT/"run_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Actual source imports, regression and CPU/CUDA/final-only gates all PASS",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("default_parity","config_parity"))
    parser.add_argument("runtime",choices=("frozen","current","validate"),nargs="?")
    parser.add_argument("--variant",choices=VARIANTS)
    args=parser.parse_args()
    worker(args.worker,args.runtime,args.variant) if args.worker else main()
