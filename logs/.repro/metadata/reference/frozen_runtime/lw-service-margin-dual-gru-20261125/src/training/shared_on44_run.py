"""Single fresh Shared responsibility-ON seed44 training and final validation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

from ..config import load_run_config
from .credit_evidence_protocol import SNAPSHOT, verify_snapshot
from .credit_evidence_validation import validate_training
from .d_lr_campaign import (
    ROOT, CampaignState, digest, expected_updates, publish, read_json, source_fingerprints, utc_now,
)
from .shared_uniform_credit_campaign import run_logged

NAME = "credit_evidence/20261104_shared_on44"
AUDIT = ROOT / "metadata/audits" / NAME
CONFIG = ROOT / "experiments" / NAME / "shared-on-seed44-40k.json"
BASE = ROOT / "experiments/credit_evidence/20261031/responsibility-seed43-40k.json"
CONSOLE = ROOT / "logs" / NAME / "console/training.log"
SOURCE_MANIFEST_SHA = "8ac157bea13ea4b2afe9e6124ed39385afd4f2c46b85925fb8b88003f5729b37"


def verified_config():
    config, baseline = load_run_config(CONFIG), load_run_config(BASE)
    current, prior = config.resolved_dict(), baseline.resolved_dict()
    for item in (current, prior):
        item.pop("seed")
        item.pop("output")
    if config.seed != 44 or baseline.seed != 43 or current != prior:
        raise ValueError("Expected the Shared ON43 science with training seed44 only")
    q = config.training.qmix
    if (config.mode, config.method_id, config.environment.uav_count, config.environment.episode_horizon,
            config.training.formal_rl_enabled, config.training.mappo.training_device, q.c_feature_backbone_mode,
            q.responsibility_td_supervision_mode, q.c_feature_optimizer_mode, q.route_event_supervision_mode,
            q.tx_pair_supervision_mode, q.max_training_environment_steps, q.max_training_episodes,
            q.checkpoint_interval_steps, expected_updates(config, 40000)) != (
            "rl", "c_feature_credit_qmix", 4, 500, True, "cuda", "shared_single_v1",
            "responsibility_td_on_v1", "legacy_route_scaled_v1", "event_q_on_v1", "paired_q_on_v1",
            40000, 80, 4000, 1249):
        raise ValueError("Unexpected training profile identity")
    for prefix, field in (("logs", "logs_dir"), ("plots", "plots_dir"), ("dashboard_logs", "dashboard_logs_dir")):
        if (ROOT / getattr(config.output, field)).resolve() != ROOT / prefix / NAME / "40k":
            raise ValueError("Expected isolated seed44 output")
    return config


def require_fresh_outputs(config):
    if any(Path(path).exists() for path in config.artifact_paths().values()) or CONSOLE.exists():
        raise FileExistsError("Existing seed44 outputs must be preserved")


def prepare():
    import numpy as np
    import platform
    import torch
    from ..env.randomness import derive_training_episode_seed
    from ..models.qmix_trainer import QMIXTrainer, implementation_fingerprints

    config = verified_config()
    require_fresh_outputs(config)
    if (AUDIT / "run_state.json").exists() or (AUDIT / "campaign.lock").exists():
        raise FileExistsError("Seed44 run already registered or locked")
    tests = AUDIT / "regression.xml"
    from xml.etree import ElementTree
    cases = list(ElementTree.parse(tests).getroot().iter("testcase"))
    if not cases or any(case.find(tag) is not None for case in cases for tag in ("failure", "error", "skipped")):
        raise ValueError("Seed44 requires passed regression evidence")
    frozen = verify_snapshot(SNAPSHOT, SOURCE_MANIFEST_SHA)
    scientific_sources = implementation_fingerprints()
    if any(frozen["files"].get(path) != sha for path, sha in scientific_sources.items()):
        raise ValueError("Scientific source differs from Shared ON43 frozen source")
    free = shutil.disk_usage(ROOT).free
    if free < 16 * 1024 ** 3 or not torch.cuda.is_available():
        raise RuntimeError("Fresh CUDA training requires CUDA and at least 16 GiB free")
    versions = (platform.python_version(), np.__version__, str(torch.__version__), torch.version.cuda)
    expected_versions = tuple(getattr(config.reproducibility, field) for field in
                              ("python_version", "numpy_version", "torch_version", "cuda_version"))
    if versions != expected_versions:
        raise RuntimeError(f"Runtime dependency identity differs: {versions}")
    old_seeds = {derive_training_episode_seed(seed, i) for seed in (42, 43) for i in range(80)}
    episode_seeds = [derive_training_episode_seed(44, i) for i in range(80)]
    if len(set(episode_seeds)) != 80 or set(episode_seeds) & (
            old_seeds | set(range(1042, 1047)) | set(range(2026103100, 2026103120))):
        raise ValueError("Training episode seeds collide with existing training or development scenes")
    trainer = QMIXTrainer(config)
    if (trainer.steps, trainer.next_episode, trainer.learner.updates, len(trainer.replay.sequences),
            len(trainer.learner.optimizer.state)) != (0, 0, 0, 0, 0):
        raise ValueError("Fresh CUDA initialization was not empty")
    torch.cuda.synchronize()
    publish(AUDIT / "01_preflight.json", {
        "status": "PASS", "seed": 44, "config_hash": config.config_hash, "run_id": config.run_id,
        "config_file_sha256": digest(CONFIG), "base_file_sha256": digest(BASE),
        "authorization_sha256": digest(AUDIT / "authorization.json"),
        "regression_sha256": digest(tests), "distinct_tests": len(cases),
        "scientific_source_sha256": scientific_sources, "source_sha256": source_fingerprints(),
        "runtime": dict(zip(("python", "numpy", "torch", "cuda"), versions, strict=True)),
        "gpu": torch.cuda.get_device_name(), "free_bytes": free, "fresh_cuda_initialization": True,
        "preflight_environment_steps": 0, "preflight_optimizer_updates": 0, "training_episode_seeds": episode_seeds,
        "artifacts": config.artifact_paths(),
    })
    publish(AUDIT / "run_state.json", {
        "status": "ready", "phase": "preflight_passed", "last_observed_at_utc": utc_now(),
        "seed": 44, "target_steps": 40000, "target_episodes": 80, "target_updates": 1249,
        "known_completed_steps": 0, "known_completed_epochs": 0, "optimizer_updates": 0,
        "config_hash": config.config_hash, "run_id": config.run_id, "active_child_pid": None,
    })


def run():
    config = verified_config()
    proof = read_json(AUDIT / "01_preflight.json")
    if (proof["status"] != "PASS" or proof["config_hash"] != config.config_hash or proof["run_id"] != config.run_id
            or proof["config_file_sha256"] != digest(CONFIG) or proof["base_file_sha256"] != digest(BASE)
            or proof["authorization_sha256"] != digest(AUDIT / "authorization.json")
            or proof["regression_sha256"] != digest(AUDIT / "regression.xml")
            or proof["source_sha256"] != source_fingerprints()):
        raise ValueError("Launch identity differs from passed preflight")
    lock = AUDIT / "campaign.lock"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    state = CampaignState(AUDIT / "run_state.json")
    try:
        if read_json(state.path)["status"] != "ready":
            raise ValueError("Only one fresh invocation is permitted")
        require_fresh_outputs(config)
        state.update(status="running", phase="CUDA_training", supervisor_pid=os.getpid(),
                     started_at_utc=utc_now(), training_initialization="from_zero")
        state.start()
        console = run_logged(["main.py", "--config", str(CONFIG)], CONSOLE, state, config=config,
                             progress_source="actual_shared_on44_training_console")
        if "status=completed" not in console or "status=failed" in console:
            raise RuntimeError("Training completion was not confirmed")
        state.update(phase="training_validation")
        validation = validate_training(config, 40000)
        receipt = AUDIT / "02_training_validation.json"
        publish(receipt, validation)
        state.update(status="completed", phase="completed", factual_steps_total=validation["factual_steps"],
                     known_completed_steps=validation["factual_steps"], known_completed_epochs=validation["episodes"],
                     optimizer_updates=validation["optimizer_updates"], validation_receipt=str(receipt),
                     final_checkpoint=validation["source_checkpoint"], ended_at_utc=utc_now())
        print("Shared ON44 40k training validation PASS", flush=True)
    except BaseException as exc:
        if read_json(state.path)["status"] in {"ready", "running"}:
            state.update(status="failed", failed_phase=read_json(state.path)["phase"],
                         phase="failed", error=str(exc), ended_at_utc=utc_now())
        raise
    finally:
        state.close()
        if read_json(state.path)["active_child_pid"] is None:
            lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    {"prepare": prepare, "run": run}[parser.parse_args().phase]()
