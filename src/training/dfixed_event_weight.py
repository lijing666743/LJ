"""Prepare and check the isolated D-Fixed Event-Q 0.75 training candidate."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
STEM = Path("ablations/d-fixed-event-weight/v1")
RUNTIME = ROOT / "logs" / STEM / "runtime"
PROFILE = RUNTIME / "candidate.json"
MANIFEST = RUNTIME / "manifest.json"
MODE = "event_q_weight_075_v1"
WEIGHT = 0.75
TESTS = ("test_c_feature_qmix.py", "test_d_event_credit.py", "test_d_fixed_event_weight.py")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def edit_copy(relative, replacements):
    """Apply exact substitutions to a new isolated copy of the historical source."""
    path = RUNTIME / relative
    source = path.read_text(encoding="utf-8")
    for original, replacement in replacements:
        if source.count(original) != 1:
            raise ValueError(f"Expected one exact match for {original!r} in {relative}")
        source = source.replace(original, replacement, 1)
    path.write_text(source, encoding="utf-8", newline="\n")


def install_treatment():
    edit_copy("src/config.py", (
        ('            "event_q_on_v1", "event_q_off_v1"\n',
         f'            "event_q_on_v1", "event_q_off_v1", "{MODE}"\n'),
        ('        tx_pair_mode = self.training.qmix.tx_pair_supervision_mode\n',
         f'        if route_event_mode == "{MODE}" and (\n'
         '                qmix_backbone not in {QMIX_FIXED_CROSS_BACKBONE, "shared_single_v1"}\n'
         '                or self.method_id not in {"c_feature_credit_qmix", "local_only", "random", "heuristic"}):\n'
         '            raise ConfigError("Weighted Route Event-Q requires fixed Main-to-Route or shared C-feature QMIX")\n'
         '        tx_pair_mode = self.training.qmix.tx_pair_supervision_mode\n'),
    ))
    edit_copy("src/models/c_feature_qmix_credit.py", (
        ('ROUTE_EVENT_OFF = "event_q_off_v1"\n',
         f'ROUTE_EVENT_OFF = "event_q_off_v1"\nROUTE_EVENT_WEIGHTED = "{MODE}"\nROUTE_EVENT_WEIGHT = {WEIGHT}\n'),
        ('    if route_event_mode != ROUTE_EVENT_OFF:\n',
         '    if route_event_mode == ROUTE_EVENT_WEIGHTED:\n'
         '        contract.update(route_event_q_coefficient=ROUTE_EVENT_WEIGHT,\n'
         '                        route_event_supervision_mode=ROUTE_EVENT_WEIGHTED)\n'
         '        return contract\n'
         '    if route_event_mode != ROUTE_EVENT_OFF:\n'),
        ('    if route_event_mode not in (ROUTE_EVENT_ON, ROUTE_EVENT_OFF):\n',
         '    if route_event_mode not in (ROUTE_EVENT_ON, ROUTE_EVENT_OFF, ROUTE_EVENT_WEIGHTED):\n'),
        ('    return role+route+.5*value+.5*paired,stats\n',
         '    if route_event_mode == ROUTE_EVENT_WEIGHTED:\n'
         '        weighted_route = ROUTE_EVENT_WEIGHT * route\n'
         '        stats.update(route_event_optimized_loss=float(weighted_route.detach()),\n'
         '                     route_event_supervision_coefficient=ROUTE_EVENT_WEIGHT,\n'
         '                     route_event_applied_samples=len(routes))\n'
         '        return role + weighted_route + .5*value + .5*paired, stats\n'
         '    return role+route+.5*value+.5*paired,stats\n'),
    ))
    edit_copy("src/models/qmix_trainer.py", (
        ('        if self.config.training.qmix.route_event_supervision_mode == "event_q_off_v1":\n'
         '            result["route_event_supervision_mode"] = "event_q_off_v1"',
         '        if self.config.training.qmix.route_event_supervision_mode != "event_q_on_v1":\n'
         '            result["route_event_supervision_mode"] = self.config.training.qmix.route_event_supervision_mode'),
        ('            if q.route_event_supervision_mode == "event_q_off_v1":\n'
         '                row.update(route_event_supervision_mode=q.route_event_supervision_mode,\n'
         '                    route_event_supervision_coefficient=0.,',
         '            if q.route_event_supervision_mode != "event_q_on_v1":\n'
         '                from .c_feature_qmix_credit import credit_contract\n'
         '                coefficient = credit_contract(q.route_event_supervision_mode)["route_event_q_coefficient"]\n'
         '                row.update(route_event_supervision_mode=q.route_event_supervision_mode,\n'
         '                    route_event_supervision_coefficient=coefficient,'),
        ('               if config.training.qmix.route_event_supervision_mode == "event_q_off_v1" else {}),',
         '               if config.training.qmix.route_event_supervision_mode != "event_q_on_v1" else {}),'),
    ))
    edit_copy("src/evaluation/qmix_runner.py", (
        ('        if self.config.training.qmix.route_event_supervision_mode != "event_q_on_v1":\n'
         '            manifest["route_event_supervision_mode"] = self.config.training.qmix.route_event_supervision_mode\n'
         '            telemetry_text',
         '        if self.config.training.qmix.route_event_supervision_mode != "event_q_on_v1":\n'
         '            from ..models.c_feature_qmix_credit import credit_contract\n'
         '            route_mode = self.config.training.qmix.route_event_supervision_mode\n'
         '            manifest["route_event_supervision_mode"] = route_mode\n'
         '            manifest["route_event_q_coefficient"] = credit_contract(route_mode)["route_event_q_coefficient"]\n'
         '        if self.config.training.qmix.route_event_supervision_mode == "event_q_off_v1":\n'
         '            telemetry_text'),
    ))


def native_config(entry, profile):
    process = subprocess.run([sys.executable, "-B", "-X", "utf8", str(entry), "--config", str(profile), "--show-config"],
                             cwd=ROOT, check=True, capture_output=True, encoding="utf-8")
    return json.loads(process.stdout)


def verify():
    record = read_json(MANIFEST)
    if record["route_event_q_coefficient"] != WEIGHT:
        raise ValueError("Unexpected candidate coefficient")
    for name, expected in record["runtime_files_sha256"].items():
        if digest(RUNTIME / name) != expected:
            raise ValueError(f"Isolated runtime changed: {name}")
    metadata = native_config(RUNTIME / "main.py", PROFILE)["_metadata"]
    if (metadata["run_id"], metadata["config_hash"]) != (record["run_id"], record["config_hash"]):
        raise ValueError("Candidate launch identity changed")
    print(f"Prepared and verified {record['run_id']}")
    print(f"Candidate profile: {PROFILE}")
    print(f"Expected checkpoint after manual 40k run: {ROOT / record['final_checkpoint']}")


def prepare():
    if MANIFEST.is_file():
        verify()
        return
    if RUNTIME.exists():
        raise FileExistsError("An incomplete isolated preparation already exists")
    logs = ROOT / "logs"
    inventory = read_json(logs / "experiment_batches.json")["runs"]["d_fixed_seed42"]
    plan = read_json(logs / "cross_residual__d-main-to-route__campaign_20261118__plan.json")
    baseline_profile = ROOT / inventory["launch_profile"]
    if digest(baseline_profile) != plan["profile_sha256"]["fixed"]:
        raise ValueError("D-Fixed's launch profile differs from the historical campaign")
    for relative, expected in plan["scientific_source_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"D-Fixed's historical implementation differs: {relative}")
    baseline = native_config(ROOT / "main.py", baseline_profile)
    baseline_metadata = baseline.pop("_metadata")
    if (baseline_metadata["config_hash"], baseline_metadata["run_id"]) != (inventory["config_hash"], inventory["run_id"]):
        raise ValueError("D-Fixed's launch configuration does not match the accepted 40k run")

    paths = [ROOT / "main.py", *sorted((ROOT / "src").rglob("*.py")), *(ROOT / "tests" / name for name in TESTS)]
    RUNTIME.mkdir(parents=True, exist_ok=False)
    for source in paths:
        destination = RUNTIME / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    (RUNTIME / "tests/__init__.py").touch(exist_ok=False)
    install_treatment()
    candidate_profile = read_json(baseline_profile)
    candidate_profile["training"]["qmix"]["route_event_supervision_mode"] = MODE
    for directory in ("logs", "plots", "dashboard_logs"):
        candidate_profile["output"][f"{directory}_dir"] = (Path(directory) / STEM / "seed42/40k").as_posix()
    write_json(PROFILE, candidate_profile)
    actual = native_config(RUNTIME / "main.py", PROFILE)
    metadata = actual.pop("_metadata")
    expected = deepcopy(baseline)
    expected["output"] = actual["output"]
    expected["training"]["qmix"]["route_event_supervision_mode"] = MODE
    if actual != expected or metadata["config_hash"] == inventory["config_hash"]:
        raise ValueError("Candidate changes scientific settings beyond the Route Event-Q treatment")
    for directory in ("logs", "plots", "dashboard_logs"):
        if (ROOT / candidate_profile["output"][f"{directory}_dir"]).exists():
            raise FileExistsError(f"The candidate training output already exists in {directory}")

    completed = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                "tests/test_d_fixed_event_weight.py"], cwd=RUNTIME, text=True,
                               encoding="utf-8", capture_output=True)
    print(completed.stdout, end="")
    if completed.returncode:
        print(completed.stderr, end="", file=sys.stderr)
        completed.check_returncode()
    final = Path(actual["output"]["logs_dir"]) / metadata["run_id"] / "checkpoints/final.pt"
    files = {p.relative_to(RUNTIME).as_posix(): digest(p) for p in sorted(RUNTIME.rglob("*")) if p.is_file()}
    write_json(MANIFEST, {
        "status": "PREPARED_FOR_MANUAL_TRAINING", "seed": 42, "training_steps": 40000,
        "training_episodes": 80, "expected_optimizer_updates": 1249, "main_to_route": 0.10,
        "route_event_q_coefficient": WEIGHT, "candidate_route_event_mode": MODE,
        "source_baseline_config_hash": inventory["config_hash"], "source_baseline_run_id": inventory["run_id"],
        "source_baseline_checkpoint_sha256": inventory["checkpoint_sha256"],
        "config_hash": metadata["config_hash"], "run_id": metadata["run_id"], "final_checkpoint": final.as_posix(),
        "development_scenes": list(range(2026103100, 2026103120)), "shared_target_completed": 1784,
        "comparison_scope": "D-Fixed 0.75 is a candidate screen; architecture comparison also requires shared 0.75",
        "preparation_optimizer_steps": 0, "formal_training_started": False,
        "preflight_test_output": completed.stdout.strip(), "runtime_files_sha256": files,
    })
    verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        verify()


if __name__ == "__main__":
    main()
