"""Actual bounded staged TX evaluation/cache integration; never605 results."""
from pathlib import Path
from unittest.mock import patch
import json
import torch

from ..config import load_run_config
from ..training.d_lr_campaign import publish, digest, parse_resume_check
from ..training.d_responsibility_campaign import validate_training_stage
from ..evaluation import d_responsibility_progress as progress
from ..evaluation.d_lr_progress import load_reference as load_prior
from .d_responsibility_engineering import logged

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/engineering/d_responsibility_20261028/progress_integration"


def main():
    torch.set_num_threads(1)
    prior_path = ROOT / "logs/engineering/d_lr_progress_tests_20261024_final/actual_d_lr_progress0/audit/original_D_DShared_reference.json"
    prior = load_prior(prior_path)
    points = {int(step): {"episode_metrics": ROOT / item["D"]["records_path"],
        "manifest": ROOT / item["D"]["manifest_path"]} for step, item in prior["points"].items()}
    reference = progress.build_reference(points, seeds=prior["evaluation_seeds"],
        horizon=4, production=False, extra_sources=(prior_path,))
    audit = OUT / "audit"
    publish(audit / progress.REFERENCE_NAME, reference)
    previous, stages = None, []
    for step in (8, 16):
        path = ROOT / f"experiments/ablations/d-responsibility/configs/pipeline-{step}.json"
        config = load_run_config(path)
        # Compare the factual environment contract with genuine prior on records.
        command = ["main.py", "--config", str(path)]
        restored = None
        if previous is not None:
            command += ["--resume-from", previous["source_checkpoint"], "--extend-training-budget"]
            output = logged([*command, "--check-resume"], OUT / "resume-check.log")
            restored = parse_resume_check(output, source_steps=8, source_updates=3, target_steps=16)
        logged(command, OUT / f"train-{step}.log")
        proof = validate_training_stage(config, step, previous=previous, restore_verification=restored)
        publish(audit / f"training-{step}.json", proof)
        actual = progress.DResponsibilityProgressRunner(config, audit, production=False).run_stage(step)
        if actual["validation"]["total_records"] != step // 4 * 20:
            raise ValueError("pipeline actual frozen record coverage differs")
        stages.append({"steps": step, "new_checkpoints": actual["new_checkpoints"],
                       "total_records": actual["validation"]["total_records"]})
        previous = proof
    with patch("torch.load", side_effect=AssertionError("cache must not load models")), \
         patch.object(progress, "QMIXEvaluationRunner", side_effect=AssertionError("cache must not run environments")):
        cached = progress.DResponsibilityProgressRunner(config, audit, production=False).run_stage(16)
    if cached["reused_checkpoints"] != 4 or cached["new_checkpoints"] != 0:
        raise ValueError("pipeline did not reuse all saved points")
    publish(OUT / "validation.json", {"schema": "d_responsibility_progress_actual_integration.v1",
        "status": "PASS", "scope": "horizon4 CPU engineering, never605 development scores",
        "real_training_steps": 16, "optimizer_updates": 7, "frozen_records": 80,
        "reference_sha256": digest(audit / progress.REFERENCE_NAME), "stages": stages,
        "cache_without_model_or_environment": "PASS", "restore_verification": restored})
    print("TX actual stage pipeline PASS:80 engineering frozen records", flush=True)


if __name__ == "__main__":
    main()
