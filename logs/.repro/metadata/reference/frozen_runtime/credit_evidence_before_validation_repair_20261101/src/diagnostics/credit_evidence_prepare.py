"""Preserve old bytes and register the human-authorized first evidence wave."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil

from ..training.credit_evidence_protocol import (AUDIT, PROFILES, SNAPSHOT, SCENES, BASE, MODES,
    ROOT, WORKER, validate_scenes, make_job)
from ..training.d_lr_campaign import digest, publish, read_json, utc_now


def main():
    if AUDIT.exists() or SNAPSHOT.exists() or PROFILES.exists():
        raise FileExistsError("Evidence preparation already exists; inspect instead of replacing")
    previous = ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit"
    state = read_json(previous / "run_state.json")
    if state["status"] != "completed" or state["factual_steps_total"] != 40000 or state.get("active_child_pid") or (previous / "campaign.lock").exists():
        raise ValueError("Previous production has not completed")
    for path in (ROOT / "metadata/audits/ablations").glob("*/run_state.json"):
        old = read_json(path)
        if old.get("status") in {"running", "ready", "implementing"} or old.get("active_child_pid"):
            raise ValueError("Another active campaign exists: " + str(path))
    from ..env.randomness import derive_training_episode_seed
    forbidden = {1042, 1043, 1044, 1045, 1046}
    forbidden.update(derive_training_episode_seed(seed, i) for seed in (42, 43, 44) for i in range(80))
    validate_scenes(SCENES, forbidden)
    sources = sorted(set([ROOT / "main.py", ROOT / "requirements.txt", *ROOT.glob("src/**/*.py"), *ROOT.glob("experiments/**/configs/*.json")]))
    manifest = {"schema": "credit_evidence_frozen_runtime.v1", "files": {}}
    for path in sources:
        relative = path.relative_to(ROOT).as_posix()
        target = SNAPSHOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if digest(target) != digest(path):
            raise ValueError("Snapshot copy differs")
        manifest["files"][relative] = digest(path)
    publish(SNAPSHOT / "manifest.json", manifest)
    publish(AUDIT / "00_source_freeze.json", {"status": "PASS", "files": len(sources), "snapshot": str(SNAPSHOT), "manifest_sha256": digest(SNAPSHOT / "manifest.json")})
    publish(AUDIT / "authorization.json", {"schema": "credit_evidence_authorization.v1", "created_at_utc": utc_now(),
        "human_request": "按照上边的建议来吧", "accepted_plan": "sections/planning/20261031_RESPONSIBILITY_EVIDENCE_NEXT_STEPS.md",
        "current_execution_wave": "Twenty independent validation scenes, then first matched seed43 pair",
        "new_production_training_steps_this_wave": 80000, "training_arms": list(MODES), "training_seeds": [43],
        "steps_per_arm": 40000, "initialization": "from_zero", "intermediate_frozen_evaluation": False,
        "periodic_checkpoint_steps": 4000, "hourly_status_report": True, "evaluation_scenes": list(SCENES),
        "later_repetition_and_robustness": "Plan accepted; staged decision after this wave, no unconditional extra launches",
        "failure_policy": "Preserve all artifacts; no automatic production repair/restart; no tuning to outcomes",
        "excluded": ["Physical", "Route-package", "additional_TX", "N6_N8", "old_seed42_retraining"]})
    from ..config import load_run_config
    for arm, mode in MODES.items():
        data = copy.deepcopy(read_json(BASE))
        data["seed"] = 43
        data["training"]["qmix"]["responsibility_td_supervision_mode"] = mode
        for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
            data["output"][key] = f"{prefix}/credit_evidence/20261031/{arm}/seed43/40k"
        publish(PROFILES / f"{arm}-seed43-40k.json", data)
        for device in ("cpu", "cuda"):
            for steps in (64, 128):
                small = read_json(ROOT / "experiments/ablations/shared-uniform-credit/configs/engineering-256.json")
                small["seed"] = 43
                small["environment"]["episode_horizon"] = 16
                small["training"]["qmix"].update(max_training_environment_steps=steps, max_training_episodes=steps // 16,
                    checkpoint_interval_steps=32, responsibility_td_supervision_mode=mode)
                small["training"]["mappo"]["training_device"] = device
                for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
                    small["output"][key] = f"{prefix}/engineering/credit_evidence_20261031/{arm}/{device}/{steps}"
                publish(PROFILES / f"engineering-{arm}-{device}-{steps}.json", small)
    old_reference = read_json(previous / "original_shared_credit_reference.json")
    on_manifest = ROOT / old_reference["cells"]["D-Shared"]["manifest_path"]
    on_checkpoint = on_manifest.parents[3] / "checkpoints/final.pt"
    off = read_json(ROOT / "metadata/audits/ablations/20261029_shared_responsibility/shared-responsibility-off/points/step_040000.json")
    uniform = read_json(previous / "shared-uniform-credit/points/step_040000.json")
    specs = {
        "responsibility42": (on_checkpoint, read_json(on_manifest)["checkpoint_sha256"], ROOT / "metadata/reference/frozen_runtime/d_shared40k_20261024"),
        "off42": (ROOT / off["checkpoint_path"], off["checkpoint_sha256"], ROOT / "metadata/reference/frozen_runtime/pre_shared_uniform_credit_20261030"),
        "uniform42": (ROOT / uniform["checkpoint_path"], uniform["checkpoint_sha256"], SNAPSHOT)}
    jobs = []
    for label, (checkpoint, expected, runtime) in specs.items():
        if digest(checkpoint) != expected:
            raise ValueError("Original checkpoint differs: " + label)
        output = ROOT / f"logs/credit_evidence/20261031/independent_validation/{label}"
        job = make_job(label, checkpoint, expected, runtime, SCENES, output)
        path = AUDIT / "jobs" / f"{label}.json"
        job["job_path"] = str(path)
        publish(path, job)
        jobs.append(str(path))
    publish(AUDIT / "protocol.json", {"status": "LOCKED_BEFORE_NEW_RESULTS", "scenes": list(SCENES), "validation_jobs": jobs,
        "primary_metric": "completion_ratio", "secondary": ["total_energy_j", "energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s"],
        "actual_validation_episodes": 60, "learned_policies": 3, "fixed_baseline_episodes": 0,
        "validation_not_untouched_final_test": True, "production_order": list(MODES),
        "training_pair_final_evaluation_scenes": list(SCENES), "production_final_episodes_per_arm": 20,
        "no_performance_based_early_stopping": True, "training_steps_per_arm": 40000,
        "comparison_boundary": "Same-scene paired descriptions; all seeds shown; no significance or equivalence claim from two training seeds",
        "old_source_and_results_retained": True, "worker_sha256": digest(WORKER)})
    publish(AUDIT / "run_state.json", {"schema": "credit_evidence_campaign_state.v1", "status": "implementing",
        "phase": "engineering", "created_at_utc": utc_now(), "development_training_started": False,
        "total_authorized_real_steps": 80000, "current_variant": None, "current_training_seed": None,
        "known_completed_steps": 0, "known_completed_epochs": 0, "completed_arms": [], "active_child_pid": None})
    print("Prepared immutable evidence wave; no new production execution", flush=True)


if __name__ == "__main__":
    main()
