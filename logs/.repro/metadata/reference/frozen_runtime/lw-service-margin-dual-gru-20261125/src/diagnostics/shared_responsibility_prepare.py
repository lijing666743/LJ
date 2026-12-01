"""Freeze the existing runtime and prepare the authorized shared responsibility arm."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "metadata/audits/ablations/20261029_shared_responsibility"
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/pre_shared_responsibility_20261029"
PROFILES = ROOT / "experiments/ablations/shared-responsibility/configs"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    if AUDIT.exists() or SNAPSHOT.exists() or PROFILES.exists():
        raise FileExistsError("Preparation already exists; inspect instead of overwriting")
    old_audit = ROOT / "metadata/audits/ablations/20261027_d_responsibility"
    old = json.loads((old_audit / "run_state.json").read_text(encoding="utf-8"))
    if old["status"] != "completed" or old["factual_steps_total"] != 40000 or (old_audit / "campaign.lock").exists():
        raise ValueError("Predecessor is not completed and unlocked")
    files = sorted(set([ROOT / "main.py", ROOT / "requirements.txt", *ROOT.glob("src/**/*.py"),
                        *ROOT.glob("experiments/**/configs/*.json")]))
    manifest = {"schema": "frozen_pre_shared_responsibility_runtime.v1", "files": {}}
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        target = SNAPSHOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError("source freeze differs: " + relative)
        manifest["files"][relative] = digest
    save(SNAPSHOT / "manifest.json", manifest)
    manifest_hash = hashlib.sha256((SNAPSHOT / "manifest.json").read_bytes()).hexdigest()
    helper = (ROOT / "src/frozen_pre_d_responsibility_runtime.py").read_text(encoding="utf-8")
    helper = helper.replace("pre_d_responsibility_20261028", SNAPSHOT.name)
    helper = helper.replace("02d067da42d60f9b5faee80e10df90bf5b1b4b82a6c570d8009dc9806ed39a12", manifest_hash)
    helper = helper.replace("frozen_pre_d_responsibility_runtime.v1", manifest["schema"])
    helper = helper.replace("pre-responsibility-TD", "pre-shared-responsibility")
    helper = helper.replace("preceding the responsibility TDed supervision-only ablation", "preceding shared responsibility supervision ablation")
    (ROOT / "src/frozen_pre_shared_responsibility_runtime.py").write_text(helper, encoding="utf-8")
    source = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-40k.json"
    profile = json.loads(source.read_text(encoding="utf-8"))
    profile["training"]["qmix"]["responsibility_td_supervision_mode"] = "responsibility_td_off_v1"
    for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
        profile["output"][key] = f"{prefix}/ablations/shared_responsibility/seed42/shared-responsibility-off/40k"
    save(PROFILES / "shared-responsibility-off-seed42-40k.json", profile)
    for device, stem in (("cpu", "engineering"), ("cuda", "cuda-smoke")):
        for step in (256, 512):
            config = json.loads((ROOT / f"experiments/ablations/d-responsibility/configs/{stem}-{step}.json").read_text(encoding="utf-8"))
            config["training"]["qmix"]["c_feature_backbone_mode"] = "shared_single_v1"
            for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
                config["output"][key] = f"{prefix}/engineering/shared_responsibility_20261029/{stem}-{step}"
            save(PROFILES / f"{stem}-{step}.json", config)
    for variant in ("dual", "shared", "lr", "event-dual", "event-shared", "tx-off", "responsibility-dual"):
        if variant == "responsibility-dual":
            config = json.loads((ROOT / "experiments/ablations/d-responsibility/configs/parity-dual.json").read_text(encoding="utf-8"))
            config["training"]["qmix"]["responsibility_td_supervision_mode"] = "responsibility_td_off_v1"
        else:
            config = json.loads((ROOT / f"experiments/ablations/d-responsibility/configs/parity-{variant}.json").read_text(encoding="utf-8"))
        for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
            config["output"][key] = f"{prefix}/engineering/shared_responsibility_20261029/parity/{variant}"
        save(PROFILES / f"parity-{variant}.json", config)
    now = datetime.now(timezone.utc).isoformat()
    save(AUDIT / "authorization.json", {"schema": "shared_responsibility_authorization.v1", "created_at_utc": now,
         "human_request": "可以，开始第一个消融吧，还像之前一样，没一个小时汇报进展，掉阶段性的评估，直接去训练，行不",
         "variant": "shared-responsibility-off", "seed": 42, "new_development_real_steps_authorized": 40000,
         "initialization": "from_zero_original_Shared_only_responsibility_TD_coefficient_1_to_0",
         "intermediate_frozen_evaluation": False, "final_frozen_evaluation": True,
         "final_frozen_checkpoint_steps": [40000], "periodic_checkpoint_retained": True,
         "production_training_invocations": 1, "hourly_status_report": True,
         "additional_seeds_authorized": False, "additional_experiments_authorized": False,
         "engineering_tests_authorized": "Necessary bounded CPU/CUDA validation before production; recorded separately",
         "failure_policy": "preserve artifacts; no automatic production restart"})
    save(AUDIT / "00_source_freeze.json", {"status": "PASS", "created_at_utc": now,
         "snapshot": SNAPSHOT.relative_to(ROOT).as_posix(), "manifest_sha256": manifest_hash,
         "files": len(files), "all_original_bytes_preserved": True})
    save(AUDIT / "run_state.json", {"schema": "shared_responsibility_campaign_state.v1", "status": "implementing",
         "phase": "source_frozen_engineering_preparation", "created_at_utc": now,
         "seed": 42, "development_training_started": False, "target_steps_per_variant": 40000,
         "current_variant": "shared-responsibility-off", "current_stage_target": 40000,
         "total_authorized_real_steps": 40000, "active_child_pid": None,
         "intermediate_frozen_evaluation": False, "final_frozen_checkpoint_steps": [40000]})
    print(json.dumps({"status": "prepared_not_training", "frozen_files": len(files), "manifest_sha256": manifest_hash}), flush=True)


if __name__ == "__main__":
    main()
