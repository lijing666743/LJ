"""Prepare and run the isolated D-BiFixed seed42 comparison."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

from .d_lr_campaign import ROOT, STAGES, digest, parse_resume_check, publish, read_json, workspace_path
from .d_main_to_route_campaign import CAMPAIGN
from ..models.c_feature_qmix_bidirectional import BIDIRECTIONAL_MODE


EXPERIMENT = Path("logs/ablations/d-bifixed/v1")
RUNTIME = ROOT / EXPERIMENT / "runtime"
BASE_PROFILE = Path("experiments/ablations/d-main-to-route/d-main-to-route-fixed-seed42-40k.json")
NEW_PROFILE = Path("experiments/ablations/d-bifixed/d-bifixed-seed42-40k.json")
TEST_INPUTS = (
    "tests/test_c_feature_qmix.py", "tests/test_d_event_credit.py",
    "tests/test_c_feature_qmix_cross_residual.py", "tests/test_c_feature_qmix_bidirectional.py",
    "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json",
    "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-40k.json",
    str(BASE_PROFILE),
    "experiments/ablations/d-main-to-route/d-main-to-route-gated-seed42-40k.json",
)
CHECKPOINT_SOURCES = (
    CAMPAIGN / "plan.json",
    ROOT / "logs/complexity/cfc-qmix/lw-seed42-v1/preflight.json",
)


def replace_once(source, original, updated):
    if source.count(original) != 1:
        raise ValueError(f"Isolated runtime source does not contain exactly one {original!r}")
    return source.replace(original, updated, 1)


def install_variant(runtime):
    edits = {
        "src/config.py": (
            ('QMIX_CROSS_BACKBONE_MODES = (QMIX_FIXED_CROSS_BACKBONE, QMIX_GATED_CROSS_BACKBONE)',
             f'QMIX_BIDIRECTIONAL_CROSS_BACKBONE = "{BIDIRECTIONAL_MODE}"\n'
             'QMIX_CROSS_BACKBONE_MODES = (\n'
             '    QMIX_FIXED_CROSS_BACKBONE, QMIX_GATED_CROSS_BACKBONE, QMIX_BIDIRECTIONAL_CROSS_BACKBONE,\n)'),
        ),
        "src/models/factorized_gat_qmix.py": (
            ("from ..config import QMIX_CROSS_BACKBONE_MODES, RunConfig",
             "from ..config import QMIX_BIDIRECTIONAL_CROSS_BACKBONE, QMIX_CROSS_BACKBONE_MODES, RunConfig"),
            ('        if mode in QMIX_CROSS_BACKBONE_MODES:',
             '        if mode == QMIX_BIDIRECTIONAL_CROSS_BACKBONE:\n'
             '            from .c_feature_qmix_bidirectional import BidirectionalResidualCFeatureQNetwork\n'
             '            return BidirectionalResidualCFeatureQNetwork(config)\n'
             '        if mode in QMIX_CROSS_BACKBONE_MODES:'),
        ),
        "src/models/qmix_replay.py": (
            ("from ..config import QMIX_CROSS_BACKBONE_MODES, RunConfig",
             "from ..config import QMIX_BIDIRECTIONAL_CROSS_BACKBONE, QMIX_CROSS_BACKBONE_MODES, RunConfig"),
            ('        return {\n            "schema": "d_main_to_route_optimizer.v1",',
             '        bidirectional = qmix.c_feature_backbone_mode == QMIX_BIDIRECTIONAL_CROSS_BACKBONE\n'
             '        reverse = {"main_adapter_prefix": "agent.main_cross_residual."} if bidirectional else {}\n'
             '        return {\n'
             '            "schema": ("d_bidirectional_optimizer.v1" if bidirectional\n'
             '                       else "d_main_to_route_optimizer.v1"),\n'
             '            **reverse,'),
        ),
        "src/models/qmix_trainer.py": (
            ("from ..config import QMIX_CROSS_BACKBONE_MODES, RunConfig, _construct_run_config, require_formal_rl_enabled",
             "from ..config import (\n"
             "    QMIX_BIDIRECTIONAL_CROSS_BACKBONE, QMIX_CROSS_BACKBONE_MODES, RunConfig,\n"
             "    _construct_run_config, require_formal_rl_enabled,\n)\n"),
            ('        "c_feature_qmix_shared.py", "c_feature_qmix_cross_residual.py",',
             '        "c_feature_qmix_shared.py", "c_feature_qmix_cross_residual.py",\n'
             '        "c_feature_qmix_bidirectional.py",'),
            ('    elif backbone_mode in QMIX_CROSS_BACKBONE_MODES:',
             '    elif backbone_mode == QMIX_BIDIRECTIONAL_CROSS_BACKBONE:\n'
             '        from .c_feature_qmix_bidirectional import bidirectional_architecture_contract\n'
             '        architecture = bidirectional_architecture_contract()\n'
             '    elif backbone_mode in QMIX_CROSS_BACKBONE_MODES:'),
            ('                    row["route_adapter_learning_rate"] = groups[1]["lr"]',
             '                    row["route_adapter_learning_rate"] = groups[1]["lr"]\n'
             '                if q.c_feature_backbone_mode == QMIX_BIDIRECTIONAL_CROSS_BACKBONE:\n'
             '                    row["main_adapter_learning_rate"] = groups[0]["lr"]'),
        ),
    }
    for relative, replacements in edits.items():
        path = runtime / relative
        content = path.read_text(encoding="utf-8")
        for original, updated in replacements:
            content = replace_once(content, original, updated)
        path.write_text(content, encoding="utf-8", newline="\n")


def historical_fingerprints():
    baseline = read_json(CHECKPOINT_SOURCES[0])
    lw = read_json(CHECKPOINT_SOURCES[1])
    if digest(ROOT / BASE_PROFILE) != baseline["profile_sha256"]["fixed"]:
        raise ValueError("The historical D-Fixed configuration differs from its recorded source")
    for files in (baseline["scientific_source_sha256"], lw["source_sha256"]):
        for name, expected in files.items():
            if digest(workspace_path(name)) != expected:
                raise ValueError(f"Live source differs from the historical checkpoint provenance: {name}")
    return baseline["scientific_source_sha256"]


def runtime_manifest():
    return RUNTIME / "manifest.json"


def verify_runtime():
    manifest = read_json(runtime_manifest())
    if manifest["schema"] != "cfc_qmix_bifixed_runtime.v1" or manifest["backbone"] != BIDIRECTIONAL_MODE:
        raise ValueError("Unexpected isolated runtime identity")
    for name, expected in manifest["files"].items():
        path = (RUNTIME / name).resolve()
        if not path.is_relative_to(RUNTIME) or digest(path) != expected:
            raise ValueError(f"Isolated runtime source differs: {name}")
    return manifest


def output_stem(step):
    return f"ablations/d-bifixed/v1/seed42/{step // 1000}k"


def native_args(step, profile=None):
    stem = output_stem(step)
    return [
        "--config", str(profile if profile is not None else RUNTIME / NEW_PROFILE), "--seed", "42",
        "--set", f"training.qmix.max_training_episodes={step // 500}",
        "--set", f"training.qmix.max_training_environment_steps={step}",
        "--set", f"output.logs_dir=logs/{stem}",
        "--set", f"output.plots_dir=plots/{stem}",
        "--set", f"output.dashboard_logs_dir=dashboard_logs/{stem}",
    ]


def run_python(*args, cwd=ROOT, capture=False):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", *map(str, args)], cwd=cwd, env=env,
        check=True, text=True, encoding="utf-8", capture_output=capture,
    ).stdout


def prepare():
    if runtime_manifest().exists():
        verify_runtime()
        return
    historical = historical_fingerprints()
    if RUNTIME.exists():
        raise FileExistsError("An incomplete isolated runtime already exists")
    sources = [ROOT / "main.py", *(ROOT / "src").rglob("*.py"), *(ROOT / p for p in TEST_INPUTS)]
    if any(not path.is_file() for path in sources):
        raise FileNotFoundError("A required isolated runtime input is missing")
    RUNTIME.mkdir(parents=True, exist_ok=False)
    for path in sources:
        destination = RUNTIME / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    install_variant(RUNTIME)

    profile = read_json(ROOT / BASE_PROFILE)
    profile["training"]["qmix"]["c_feature_backbone_mode"] = BIDIRECTIONAL_MODE
    for folder in ("logs", "plots", "dashboard_logs"):
        profile["output"][f"{folder}_dir"] = f"{folder}/{output_stem(40000)}"
    publish(RUNTIME / NEW_PROFILE, profile)

    baseline = json.loads(run_python(ROOT / "main.py", *native_args(40000, ROOT / BASE_PROFILE),
                                     "--show-config", capture=True))
    stages = {}
    for step in STAGES:
        args = native_args(step)
        snapshot = json.loads(run_python(RUNTIME / "main.py", *args, "--show-config", capture=True))
        scientific = deepcopy(snapshot)
        metadata = scientific.pop("_metadata")
        reference = deepcopy(baseline)
        reference.pop("_metadata")
        qmix = scientific["training"]["qmix"]
        if qmix.pop("c_feature_backbone_mode") != BIDIRECTIONAL_MODE:
            raise ValueError("Stage did not select the bidirectional backbone")
        reference["training"]["qmix"].pop("c_feature_backbone_mode")
        reference["training"]["qmix"].update(
            max_training_episodes=step // 500, max_training_environment_steps=step,
        )
        reference["output"] = scientific["output"]
        if scientific != reference:
            raise ValueError("BiFixed configuration differs from the matched baseline treatment")
        checkpoint = Path(snapshot["output"]["logs_dir"]) / metadata["run_id"] / "checkpoints/final.pt"
        stages[str(step)] = {
            "arguments": args, "config_hash": metadata["config_hash"], "run_id": metadata["run_id"],
            "checkpoint": str(checkpoint), "target_steps": step,
        }

    files = {path.relative_to(RUNTIME).as_posix(): digest(path) for path in sorted(RUNTIME.rglob("*"))
             if path.is_file()}
    publish(runtime_manifest(), {
        "schema": "cfc_qmix_bifixed_runtime.v1", "backbone": BIDIRECTIONAL_MODE,
        "source_base_sha256": historical, "files": files, "stages": stages,
        "training_seed": 42, "evaluation_scenes": list(range(2026103100, 2026103120)),
    })
    print(f"Prepared isolated D-BiFixed runtime: {runtime_manifest()}", flush=True)


def stage(step):
    manifest = verify_runtime()
    entry = manifest["stages"][str(step)]
    destination = ROOT / "logs" / output_stem(step)
    targets = [ROOT / folder / output_stem(step) for folder in ("logs", "plots", "dashboard_logs")]
    if any(path.exists() for path in targets):
        raise FileExistsError("An output directory for this stage already exists")
    args = entry["arguments"]
    actual = json.loads(run_python(RUNTIME / "main.py", *args, "--show-config", capture=True))["_metadata"]
    if (actual["config_hash"], actual["run_id"]) != (entry["config_hash"], entry["run_id"]):
        raise ValueError("Stage configuration or Git identity differs from preflight")
    destination.mkdir(parents=True, exist_ok=False)
    if step != STAGES[0]:
        prior_step = STAGES[STAGES.index(step) - 1]
        prior = read_json(ROOT / "logs" / output_stem(prior_step) / "validation.json")
        prior_checkpoint = workspace_path(prior["checkpoint_path"])
        registered = workspace_path(manifest["stages"][str(prior_step)]["checkpoint"])
        if (prior["status"] != "PASS" or prior["factual_steps"] != prior_step
                or registered != prior_checkpoint or digest(prior_checkpoint) != prior["checkpoint_sha256"]):
            raise ValueError("The preceding BiFixed stage is not the accepted source")
        args = [*args, "--resume-from", str(prior_checkpoint), "--extend-training-budget"]
        precheck = run_python(RUNTIME / "main.py", *args, "--check-resume", capture=True)
        proof = parse_resume_check(precheck, source_steps=prior_step,
                                   source_updates=prior["optimizer_updates"], target_steps=step)
        publish(destination / "resume_check.json", proof)
    run_python(RUNTIME / "main.py", *args)
    run_python("-m", "src.evaluation.cfc_qmix_bifixed_eval", "--workspace", ROOT,
               "--validate-stage", step, cwd=RUNTIME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--stage", type=int, choices=STAGES)
    modes.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.stage:
        stage(args.stage)
    else:
        verify_runtime()
        run_python("-m", "src.evaluation.cfc_qmix_bifixed_eval", "--workspace", ROOT, cwd=RUNTIME)


if __name__ == "__main__":
    main()
