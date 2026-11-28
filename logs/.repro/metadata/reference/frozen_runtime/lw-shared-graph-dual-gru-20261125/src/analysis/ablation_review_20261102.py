"""Reconcile saved ablations and two-seed credit evidence, without executing models."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from .ablation_summary_20261029 import ROOT, METHOD, filesystem_path, pooled_metrics, close
from .ablation_review_20261030_data import validate_frozen_records, check_values

OLD = ROOT / "dashboard_logs/ablations/review_20261030"
TABLES = ROOT / "dashboard_logs/ablations/review_20261102"
AUDIT = ROOT / "logs/analysis/ablation_review_20261102"
CREDIT = ROOT / "metadata/audits/credit_evidence/20261031"
OFF = ROOT / "metadata/audits/credit_evidence/20261031_off43"
UNIFORM = ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit/shared-uniform-credit"
SCENES = tuple(range(2026103100, 2026103120))
METRICS = ("generated", "completed", "completion_ratio", "total_energy_j",
           "energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s")
REFERENCES = {"D": "", "D-Shared": "D", "D-LR": "D", "D−Event": "D", "Shared−Event": "D-Shared",
    "D−TX-Pair": "D", "D−Responsibility": "D", "Shared−Responsibility": "D-Shared", "Shared+Uniform-TD": "D-Shared"}


def sha(path):
    with filesystem_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Inputs:
    def __init__(self):
        self.hashes = {}
        self.historical_code_bindings = []

    def text(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Analysis input escapes workspace")
        raw = filesystem_path(path).read_bytes()
        self.hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def json(self, path):
        return json.loads(self.text(path))

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.text(path))))


def reconcile_historical_inputs(inputs, expected):
    """Data stay byte-exact; old mutable code is traced to its frozen runtime.

    No archived code is executed. A changed record/config/receipt always fails.
    Current code is separately pinned as observed, never called an old version.
    """
    manifests = sorted((ROOT / "metadata/reference/frozen_runtime").glob("*/manifest.json"))
    for relative, wanted in expected.items():
        path = ROOT / relative
        current = sha(path)
        inputs.text(path)
        if current == wanted:
            continue
        if not (relative.startswith("src/") and relative.endswith(".py")):
            raise ValueError("Historical scientific data/config/receipt changed: " + relative)
        archive = None
        for manifest_path in manifests:
            manifest = json.loads(filesystem_path(manifest_path).read_text(encoding="utf-8"))
            if manifest.get("files", {}).get(relative) == wanted:
                candidate = manifest_path.parent / relative
                if sha(candidate) == wanted:
                    archive = candidate
                    inputs.text(manifest_path)
                    inputs.text(candidate)
                    break
        if archive is None:
            raise ValueError("Historical code version not found in a matching frozen runtime: " + relative)
        inputs.historical_code_bindings.append({"original_code_path": relative, "historical_sha256": wanted,
            "current_code_sha256": current, "verified_frozen_code_path": archive.relative_to(ROOT).as_posix(),
            "current_source_reproduction_claimed": False})


def pool(records):
    """Pool one learned policy across explicitly supplied matched scenes."""
    rows = [r["metrics"] for r in records]
    for row in rows:
        if row["generated"] != row["completed"] + row["expired"] + row["truncated"]:
            raise ValueError("Task conservation differs")
        if not close(row["total_energy_j"], row["cpu_energy_j"] + row["tx_energy_j"]):
            raise ValueError("Execution energy conservation differs")
        if any(v is not None and not math.isfinite(float(v)) for v in row.values()):
            raise ValueError("Non-finite saved metric")
    counts = {key: sum(r[key] for r in rows) for key in ("generated", "completed", "expired", "truncated")}
    done, generated = counts["completed"], counts["generated"]
    energy = math.fsum(r["total_energy_j"] for r in rows)
    return {**counts, "completion_ratio": done / generated if generated else None,
        "total_energy_j": energy, "energy_per_completed_task_j": energy / done if done else None,
        "completed_task_weighted_e2e_delay_s": math.fsum((r["completed_task_e2e_delay_s"] or 0) * r["completed"] for r in rows) / done if done else None}


def check_scenes(records, scenes=SCENES, horizon=500):
    if len(records) != len(scenes) or [r["evaluation_seed"] for r in records] != list(scenes):
        raise ValueError("Saved scene order/coverage differs")
    if any(r["episode_horizon"] != horizon or r["method_id"] != METHOD for r in records):
        raise ValueError("Policy or horizon differs")


def pair_difference(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("Paired scene coverage differs")
    for a, b in zip(left, right):
        if (a["evaluation_seed"] != b["evaluation_seed"] or a["external_trace_sha256"] != b["external_trace_sha256"]
                or a["metrics"]["generated"] != b["metrics"]["generated"]):
            raise ValueError("Paired scene/exogenous identity differs")
    diffs = [a["metrics"]["completed"] - b["metrics"]["completed"] for a, b in zip(left, right)]
    denominator = sum(a["metrics"]["generated"] for a in left)
    return {"completed_difference": sum(diffs), "completion_percentage_points": 100 * sum(diffs) / denominator,
        "scene_wins": sum(d > 0 for d in diffs), "scene_ties": sum(d == 0 for d in diffs),
        "scene_losses": sum(d < 0 for d in diffs)}, diffs


def publish_json(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    publish_bytes(path, data)


def publish_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("Existing derived output differs; preserve: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(data)


def publish_csv(name, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = TABLES / name
    publish_bytes(path, b"\xef\xbb\xbf" + stream.getvalue().encode("utf-8"))
    return {"path": path.relative_to(ROOT).as_posix(), "rows": len(rows), "sha256": sha(path)}


def development_row(variant, step, summary, source, *, scope):
    return {"variant": variant, "training_seed": 42, "training_steps": int(step),
        "evaluation_set": "development_1042_1046", **{key: summary[key] for key in METRICS},
        "matched_reference": REFERENCES.get(variant, ""), "scope": scope, "source_records": str(source)}


def collect_development(inputs):
    old_receipt = inputs.json(ROOT / "logs/analysis/ablation_review_20261030/data_validation.json")
    if old_receipt["status"] != "PASS":
        raise ValueError("Previous saved-data reconciliation missing")
    reconcile_historical_inputs(inputs, old_receipt["source_sha256"])
    previous = inputs.csv(OLD / "full_verified_checkpoints.csv")
    rows, method_scene_records = [], 0
    for row in previous:
        source = row["source_records"]
        records = [json.loads(line) for line in inputs.text(ROOT / source).splitlines() if line.strip()]
        method = "ca_gat_mappo" if row["variant"].startswith("C") else METHOD
        summary = validate_frozen_records(records, method=method)
        expected = {k: None if row[k] == "" else float(row[k]) for k in summary}
        check_values(summary, expected, row["variant"] + "/" + row["training_steps"])
        rows.append(development_row(row["variant"], row["training_steps"], summary, source, scope=row["scope"]))
        method_scene_records += len(records)
    point = inputs.json(UNIFORM / "points/step_040000.json")
    receipt = inputs.json(UNIFORM / "stage_040000/03_evaluation_validation.json")
    comparison = inputs.json(UNIFORM / "stage_040000/04_comparison.json")
    if point["status"] != "PASS" or receipt["status"] != "PASS" or comparison["status"] != "PASS":
        raise ValueError("Uniform development endpoint not accepted")
    records = [json.loads(line) for line in inputs.text(ROOT / point["records_path"]).splitlines() if line.strip()]
    summary = validate_frozen_records(records)
    check_values(summary, point["summary"], "Uniform development")
    check_values(summary, next(r for r in comparison["rows"] if r["variant"] == "Shared+Uniform-TD"), "Uniform comparison")
    manifest = inputs.json(ROOT / point["manifest_path"])
    if manifest["network_updates"] != 0:
        raise ValueError("Development endpoint was not frozen")
    rows.append(development_row("Shared+Uniform-TD", 40000, summary, point["records_path"], scope="final_only40k"))
    keys = [(r["variant"], r["training_steps"]) for r in rows]
    if len(keys) != len(set(keys)) or len(rows) != 76:
        raise ValueError("Development checkpoint coverage differs")
    for variant in ("Shared−Responsibility", "Shared+Uniform-TD"):
        if [r["training_steps"] for r in rows if r["variant"] == variant] != [40000]:
            raise ValueError("Final-only control acquired fictitious curve points")
    return rows, method_scene_records + len(records)


def collect_credit(inputs):
    state = inputs.json(OFF / "run_state.json")
    if state["status"] != "completed" or state["factual_steps_total"] != 40000:
        raise ValueError("OFF43 campaign not completed")
    predecessor = inputs.json(OFF / "predecessor_completion_evidence.json")
    if predecessor["status"] != "PASS" or predecessor["factual_steps_total"] != 80000:
        raise ValueError("Previous80k completion evidence differs")
    for directory in (OFF / "off/stage_040000", CREDIT / "responsibility/stage_040000", CREDIT / "uniform/stage_040000"):
        proof = inputs.json(directory / "02_training_validation.json")
        receipt = inputs.json(directory / "03_evaluation_validation.json")
        if (proof["status"] != "PASS" or (proof["factual_steps"], proof["episodes"], proof["optimizer_updates"]) != (40000, 80, 1249)
                or receipt["status"] != "PASS" or receipt["actual_executed_episodes"] != 20
                or receipt["network_updates"] != 0 or receipt["training_calls"] != 0):
            raise ValueError("Seed43 actual production/frozen acceptance differs")
    paths = [*inputs.json(CREDIT / "protocol.json")["validation_jobs"],
             str(CREDIT / "jobs/responsibility43.json"), str(CREDIT / "jobs/uniform43.json"), str(OFF / "jobs/off43.json")]
    groups, summaries, scenes = {}, [], []
    for path in paths:
        job = inputs.json(path)
        output = Path(job["output"])
        receipt = inputs.json(output / "validation.json")
        manifest = inputs.json(output / "manifest.json")
        if (receipt["status"] != "PASS" or receipt["job_sha256"] != sha(path)
                or receipt["checkpoint_sha256"] != job["checkpoint_sha256"] or receipt["actual_executed_episodes"] != 20
                or receipt["network_updates"] != 0 or receipt["training_calls"] != 0
                or manifest["network_updates"] != 0 or manifest["training_calls"] != 0
                or job["expected_steps"] != 40000):
            raise ValueError("Saved selective evaluation receipt differs")
        for artifact, expected in receipt["artifacts_sha256"].items():
            if sha(artifact) != expected:
                raise ValueError("Saved frozen artifact changed")
            inputs.text(artifact)
        records = [json.loads(line) for line in inputs.text(output / "episodes.jsonl").splitlines()]
        check_scenes(records)
        summary = pool(records)
        if summary != receipt["summary"] or summary["generated"] != 2373:
            raise ValueError("Actual independent summary/denominator differs")
        label, seed = job["label"], manifest["training_seed"]
        groups[label] = records
        summaries.append({"variant": label, "training_seed": seed, "training_steps": 40000,
            "evaluation_set": "independent_validation_20_scenes", **{k: summary[k] for k in METRICS},
            "evaluation_scenes": 20, "source_records": str(output / "episodes.jsonl")})
        for record in records:
            scenes.append({"variant": label, "training_seed": seed, "evaluation_seed": record["evaluation_seed"],
                **record["metrics"], "external_trace_sha256": record["external_trace_sha256"]})
    comparison = inputs.json(OFF / "off/stage_040000/04_comparison.json")
    csv_rows = inputs.csv(comparison["csv"])
    if comparison["status"] != "PASS" or len(csv_rows) != 6 or sha(comparison["csv"]) != comparison["csv_sha256"]:
        raise ValueError("Final six-row comparison differs")
    for row in summaries:
        previous = next(r for r in comparison["rows"] if r["variant"] == row["variant"])
        saved = next(r for r in csv_rows if r["variant"] == row["variant"])
        for key in METRICS:
            if not close(row[key], previous[key]) or not close(row[key], float(saved[key])):
                raise ValueError("Actual pooled/CSV/receipt metric differs")
    contrasts, scene_differences = [], []
    for seed in (42, 43):
        for left, right in (("responsibility", "off"), ("responsibility", "uniform"), ("uniform", "off")):
            label = left + "_minus_" + right
            difference, per_scene = pair_difference(groups[left + str(seed)], groups[right + str(seed)])
            contrasts.append({"training_seed": seed, "contrast": label, "generated": 2373, **difference,
                "claim_boundary": "two training seeds; scene pairing is not training replication"})
            scene_differences.extend({"training_seed": seed, "contrast": label, "evaluation_seed": scene,
                "completed_difference": value} for scene, value in zip(SCENES, per_scene))
    return summaries, scenes, contrasts, scene_differences


def main():
    inputs = Inputs()
    curves, development_records = collect_development(inputs)
    credit, scenes, contrasts, scene_differences = collect_credit(inputs)
    final = [r for r in curves if r["training_steps"] == 40000 and r["variant"] in REFERENCES]
    if len(final) != 9:
        raise ValueError("Expected original D plus eight completed seed42 variants")
    outputs = [publish_csv("development_final40k.csv", final), publish_csv("verified_development_checkpoints.csv", curves),
        publish_csv("shared_credit_two_training_seeds.csv", credit), publish_csv("shared_credit_per_scene.csv", scenes),
        publish_csv("credit_paired_contrasts.csv", contrasts), publish_csv("credit_paired_scene_differences.csv", scene_differences)]
    if any(sha(ROOT / p) != expected for p, expected in inputs.hashes.items()):
        raise ValueError("Saved input changed during read-only analysis")
    publish_json(AUDIT / "data_validation.json", {"status": "PASS", "scope": "saved-file arithmetic only; no training/environment/model/optimizer/evaluation execution",
        "development_checkpoint_cells": len(curves), "development_method_scene_records": development_records,
        "seed42_development_final_configurations": len(final), "independent_saved_learned_policy_records": len(scenes),
        "training_seeds_in_credit_comparison": [42, 43], "independent_scene_seeds": list(SCENES),
        "only_final_shared_off_and_uniform_development_points": True, "input_files": len(inputs.hashes),
        "source_sha256": inputs.hashes, "inputs_unchanged": True, "outputs": outputs,
        "historical_code_versions_traced_to_frozen_runtime": inputs.historical_code_bindings,
        "claim_boundary": "development605 and independent2373 kept separate; no significance/equivalence or novel-mechanism claim"})
    print(json.dumps({"status": "PASS", "development_cells": len(curves), "development_records": development_records,
        "credit_records": len(scenes), "derived_tables": len(outputs), "input_files_unchanged": len(inputs.hashes)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
