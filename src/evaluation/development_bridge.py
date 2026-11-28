"""Evaluate the authorized 40 + 120 development bridge without training."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from ..training.credit_evidence_protocol import (
    SCENES, WORKER, make_job, summarize, verify_snapshot,
)
from ..training.d_lr_campaign import ROOT, digest, read_json

AUDIT = ROOT / "metadata/audits/development_bridge/20261104"
LOGS = ROOT / "logs/development_bridge/20261104"
CSV = ROOT / "dashboard_logs/development_bridge/20261104"
BACKUP = ROOT / "metadata/audits/model_backup/20261102_MODEL_BACKUP_MANIFEST.json"
RUNTIME = ROOT / "metadata/reference/frozen_runtime/cd40k_20261023"
MAPPO_WORKER = Path(__file__).with_name("development_bridge_mappo.py")
FIRST = ("D42", "D43")
REST = ("D44", "C42", "C43", "C44", "Heuristic", "Local")
RULES = {"Heuristic": "heuristic", "Local": "local_only"}
TRACE_KEYS = ("metrics", "action_trace_sha256", "hidden_trace_sha256", "external_trace_sha256",
              "metric_valid_sample_counts", "invariants")
INVARIANTS = ("generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
              "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sources():
    return {f'{model["variant"]}{model["training_seed"]}': model
            for model in read_json(BACKUP)["models"]}


def archived(model, scenes, method=None):
    method = method or model["method_id"]
    evidence, = (item for item in model["existing_final_evaluation_evidence"]
                 if item["scene_seeds"] == list(scenes))
    path = ROOT / evidence["records_path"]
    for key, file in (("records_sha256", path), ("manifest_sha256", ROOT / evidence["manifest_path"])):
        if digest(file) != evidence[key]:
            raise ValueError(f"Archived evidence changed: {file}")
    records = [row for row in read_rows(path) if row["method_id"] == method]
    return records, evidence


def validate_rows(records, scenes, method):
    if [row["evaluation_seed"] for row in records] != list(scenes):
        raise ValueError("Unexpected scene order or coverage")
    for row in records:
        metrics = row["metrics"]
        counts = [metrics[key] for key in ("generated", "completed", "expired", "truncated")]
        if (row["method_id"] != method or row["episode_horizon"] != 500
                or any(type(n) is not int or n < 0 for n in counts)
                or counts[0] != sum(counts[1:])
                or not math.isclose(metrics["total_energy_j"], metrics["cpu_energy_j"] + metrics["tx_energy_j"],
                                    rel_tol=0, abs_tol=1e-9)
                or any(row["invariants"].get(key) is not True for key in INVARIANTS)
                or any(v is not None and not math.isfinite(float(v)) for v in metrics.values())
                or len(row["hidden_trace_sha256"]) != (0 if method in RULES.values() else 501)):
            raise ValueError(f"Invalid frozen episode: {method} / {row['evaluation_seed']}")


def validate_pair(records, reference):
    for row, expected in zip(records, reference, strict=True):
        if (row["evaluation_seed"], row["external_trace_sha256"], row["metrics"]["generated"]) != (
                expected["evaluation_seed"], expected["external_trace_sha256"], expected["metrics"]["generated"]):
            raise ValueError(f"External trace or generated count differs: {row['evaluation_seed']}")


def execute(label, model, kind, method):
    worker = WORKER if label.startswith("D") else MAPPO_WORKER
    scenes = (1042,) if kind == "known" else SCENES
    checkpoint = ROOT / model["relative_path"]
    output = LOGS / kind / label
    job = make_job(label, checkpoint, model["sha256"], RUNTIME, scenes, output)
    config = ROOT / model["config_snapshot" if worker == MAPPO_WORKER else "source_configuration"]
    job_path = AUDIT / "jobs" / f"{kind}-{label}.json"
    job.update(purpose=f"authorized_development_bridge_{kind}", worker_sha256=digest(worker),
               job_path=str(job_path), method_suite=[method], source_configuration=str(config),
               source_configuration_sha256=digest(config), training_seed=model["training_seed"],
               training_config_hash=model["config_hash"], training_run_id=model["run_id"])
    if label in RULES:
        job.update(checkpoint=None, checkpoint_sha256=None, expected_steps=0, training_seed=None)
    save(job_path, job)
    with (LOGS / f"{kind}-{label}.log").open("x", encoding="utf-8") as console:
        subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", str(worker), "--job", str(job_path)],
                       cwd=ROOT, stdout=console, stderr=subprocess.STDOUT, check=True)
    receipt = read_json(output / "validation.json")
    manifest = read_json(output / "manifest.json")
    if (receipt.get("status"), receipt.get("job_sha256"), receipt.get("network_updates"),
            receipt.get("training_calls"), receipt.get("actual_executed_episodes")) != (
                "PASS", digest(job_path), 0, 0, len(scenes)):
        raise ValueError(f"Worker receipt differs: {label}")
    for name in ("episodes.jsonl", "manifest.json"):
        path = output / name
        if digest(path) != receipt["artifacts_sha256"][str(path)]:
            raise ValueError(f"Worker artifact changed: {path}")
    if label not in RULES and (manifest["training_seed"], manifest["source_training_config_hash"],
                               receipt["checkpoint_sha256"]) != (
            model["training_seed"], model["config_hash"], model["sha256"]):
        raise ValueError(f"Training source differs: {label}")
    records = read_rows(output / "episodes.jsonl")
    validate_rows(records, scenes, method)
    if summarize(records) != receipt["summary"]:
        raise ValueError(f"Worker summary differs: {label}")
    return records


def run_model(label, model, reference):
    method = RULES.get(label, model["method_id"])
    old, proof = archived(model, range(1042, 1047), method)
    validate_rows(old, range(1042, 1047), method)
    known, = execute(label, model, "known", method)
    original = old[0]
    differences = [key for key in TRACE_KEYS if known[key] != original[key]]
    if differences:
        raise ValueError(f"Known-scene reproduction differs for {label}: {differences}")
    save(AUDIT / "known" / f"{label}.json",
         {"status": "PASS", "scene": 1042, "exact_fields": list(TRACE_KEYS),
          "historical_records_sha256": proof["records_sha256"],
          "known_record_sha256": digest(LOGS / "known" / label / "episodes.jsonl")})
    print(f"{label}: known scene exact reproduction PASS", flush=True)
    records = execute(label, model, "development", method)
    validate_pair(records, reference)
    print(f"{label}: {len(records)} frozen development episodes, exogenous pairing PASS", flush=True)
    return records


def write_table(stage, rows):
    target = CSV / f"{stage}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(stage, new, shared):
    groups = {**new, **shared}
    rows = [{"policy": label, "record_origin": "reused" if label in shared else "new",
             "scenes": len(records), **summarize(records)} for label, records in groups.items()]
    write_table(stage, rows)
    paired = []
    for seed in (42, 43):
        for d, s in zip(groups[f"D{seed}"], shared[f"Shared{seed}"], strict=True):
            paired.append({"training_seed": seed, "scene_seed": d["evaluation_seed"],
                           "external_trace_sha256": d["external_trace_sha256"],
                           "generated_each": d["metrics"]["generated"],
                           "dual_completed": d["metrics"]["completed"],
                           "shared_completed": s["metrics"]["completed"],
                           "shared_minus_dual_completed": s["metrics"]["completed"] - d["metrics"]["completed"],
                           "dual_execution_energy_j": d["metrics"]["total_energy_j"],
                           "shared_execution_energy_j": s["metrics"]["total_energy_j"],
                           "dual_completed_delay_s": d["metrics"]["completed_task_e2e_delay_s"],
                           "shared_completed_delay_s": s["metrics"]["completed_task_e2e_delay_s"]})
    write_table(f"{stage}_paired_scenes", paired)
    save(AUDIT / f"{stage}.json", {"status": "PASS", "new_development_episodes": 20 * len(new),
         "known_scene_reproductions_separate": len(new), "reused_development_episodes": 40,
         "training_steps": 0, "network_updates": 0, "training_calls": 0, "scene_seeds": list(SCENES),
         "rows": rows, "csv_sha256": digest(CSV / f"{stage}.csv"),
         "paired_scene_csv_sha256": digest(CSV / f"{stage}_paired_scenes.csv")})


def shared_reference(models):
    groups, proofs = {}, {}
    for seed in (42, 43):
        label = f"Shared{seed}"
        records, evidence = archived(models[f"D-Shared{seed}"], SCENES)
        validate_rows(records, SCENES, "c_feature_credit_qmix")
        if evidence["updates"] != 0 or evidence["training_calls"] != 0:
            raise ValueError(f"Shared reference is not frozen: {label}")
        groups[label], proofs[label] = records, evidence
    validate_pair(groups["Shared43"], groups["Shared42"])
    return groups, proofs


def execute_group(labels, models, reference):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {label: pool.submit(run_model, label, models["C42" if label in RULES else label], reference)
                   for label in labels}
        return {label: future.result() for label, future in futures.items()}


def main():
    if sys.argv[1:] not in (["first"], ["remainder"]):
        raise SystemExit("Use first or remainder")
    stage = sys.argv[1]
    LOGS.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    models = sources()
    shared, proofs = shared_reference(models)
    reference = shared["Shared42"]
    with (AUDIT / f"{stage}_launch.json").open("x", encoding="utf-8") as stream:
        json.dump({"phase": stage, "backup_manifest_sha256": digest(BACKUP),
                   "protocol_sha256": digest(ROOT / "sections/methods/20261104_COMMON_DEVELOPMENT_BRIDGE.md"),
                   "source_sha256": digest(__file__), "runtime_manifest_sha256": digest(RUNTIME / "manifest.json"),
                   "shared_evidence": proofs}, stream, indent=2, allow_nan=False)
    verify_snapshot(RUNTIME, digest(RUNTIME / "manifest.json"))
    if stage == "first":
        report("first40", execute_group(FIRST, models, reference), shared)
    else:
        gate = read_json(AUDIT / "first40.json")
        if gate["status"] != "PASS" or gate["new_development_episodes"] != 40:
            raise ValueError("First 40 did not pass")
        groups = {}
        for label in FIRST:
            path = LOGS / "development" / label / "episodes.jsonl"
            receipt = read_json(path.with_name("validation.json"))
            if digest(path) != receipt["artifacts_sha256"][str(path)]:
                raise ValueError(f"First bridge artifact changed: {label}")
            groups[label] = read_rows(path)
            validate_rows(groups[label], SCENES, "c_feature_credit_qmix")
            validate_pair(groups[label], reference)
        groups.update(execute_group(REST, models, reference))
        report("full160", groups, shared)


if __name__ == "__main__":
    main()
