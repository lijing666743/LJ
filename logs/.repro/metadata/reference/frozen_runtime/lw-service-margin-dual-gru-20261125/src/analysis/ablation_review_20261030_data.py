"""Read saved experiment evidence and publish derived review tables only.

No model, optimizer, environment, evaluator, or plotting library is imported.
The previous 74-cell reconciliation is reused without changing its script or
outputs. One accepted final-only Shared responsibility-off cell is appended.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from src.analysis.ablation_summary_20261029 import (
    FIELDS, METHOD, ROOT, SEEDS, STEPS, check_values, close,
    collect_saved_evidence, filesystem_path, pooled_metrics,
)

TABLES = ROOT / "dashboard_logs/ablations/review_20261030"
AUDIT = ROOT / "logs/analysis/ablation_review_20261030"
NEW_AUDIT = ROOT / "metadata/audits/ablations/20261029_shared_responsibility"
NEW_VARIANT = "Shared−Responsibility"
VARIANTS = ("D", "D-Shared", "D-LR", "D−Event", "Shared−Event", "D−TX-Pair",
            "D−Responsibility", NEW_VARIANT)
REFERENCES = {"D": "", "D-Shared": "D", "D-LR": "D", "D−Event": "D",
              "Shared−Event": "D-Shared", "D−TX-Pair": "D",
              "D−Responsibility": "D", NEW_VARIANT: "D-Shared"}
METRICS = ("completed", "completion_ratio", "total_energy_j",
           "energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s")


def sha256(path):
    with filesystem_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_expected_inputs(expected, *, root=ROOT):
    """Verify immutable source bytes, rejecting escaping metadata paths."""
    actual = {}
    root = Path(root).resolve()
    for relative, digest in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("source evidence path escapes root")
        value = sha256(path)
        if value != digest:
            raise ValueError("saved source identity changed: " + relative)
        actual[path.relative_to(root).as_posix()] = value
    return actual


def validate_frozen_records(records, *, method=METHOD, expected_generated=605):
    expected = {(name, seed) for name in (method, "local_only", "heuristic", "random") for seed in SEEDS}
    if len(records) != 20 or {(r["method_id"], r["evaluation_seed"]) for r in records} != expected:
        raise ValueError("frozen method/scene coverage is not exactly four by five")
    if any(r["episode_horizon"] != 500 for r in records):
        raise ValueError("engineering/unequal horizon cannot enter frozen result tables")
    actual = pooled_metrics(records, method)
    if actual["generated"] != expected_generated:
        raise ValueError("frozen task denominator differs from the locked scenario set")
    return actual


def validate_checkpoint_coverage(rows):
    keys = [(r["variant"], int(r["training_steps"])) for r in rows]
    expected = {(name, step) for name in VARIANTS[:-1] for step in STEPS}
    expected |= {(NEW_VARIANT, 40000)}
    expected |= {(name, step) for name in ("C", "C-Shared") for step in (4000, 8000)}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("saved checkpoint coverage differs; final-only arm must have only40k")


def write_csv(path, rows):
    """Publish a new derived CSV; a repeated identical run is harmless."""
    if not rows:
        raise ValueError("refuse an empty derived table")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    content = b"\xef\xbb\xbf" + output.getvalue().encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError("existing derived table differs; do not overwrite: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(content)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "rows": len(rows)}


def append_shared_final(rows, evidence):
    stage = NEW_AUDIT / "shared-responsibility-off/stage_040000"
    state = evidence.read_json(NEW_AUDIT / "run_state.json")
    training = evidence.read_json(stage / "02_training_validation.json")
    validation = evidence.read_json(stage / "03_evaluation_validation.json")
    comparison = evidence.read_json(stage / "04_comparison.json")
    history = evidence.read_json(NEW_AUDIT / "recovery_20261029/final_recovery_history_validation.json")
    if (state["status"] != "completed" or state["factual_steps_total"] != 40000
            or training["status"] != "PASS" or training["factual_steps"] != 40000
            or training["episodes"] != 80 or training["optimizer_updates"] != 1249
            or validation["status"] != "PASS" or validation["total_records"] != 20
            or validation["network_updates"] != 0 or validation["training_calls"] != 0
            or validation["new_checkpoint_steps"] != [40000]
            or comparison["status"] != "PASS" or history["status"] != "PASS"
            or history["prefix_exact"] is not True):
        raise ValueError("new final-only campaign is not fully accepted")
    reference = evidence.read_json(NEW_AUDIT / "original_four_cell_reference.json")
    evidence.hashes.update(verify_expected_inputs(reference["source_files_sha256"]))
    if validation["reference_sha256"] != sha256(NEW_AUDIT / "original_four_cell_reference.json"):
        raise ValueError("new frozen comparison reference changed")
    receipt_path = NEW_AUDIT / "shared-responsibility-off/points/step_040000.json"
    item = evidence.read_json(receipt_path)
    if item["status"] != "PASS" or item["checkpoint_steps"] != 40000:
        raise ValueError("new final receipt differs")
    evidence.hashes.update(verify_expected_inputs(item["artifact_sha256"]))
    evidence.hashes.update(verify_expected_inputs(item["evaluation_source_sha256"]))
    row = evidence.point(NEW_VARIANT, 40000, item)
    actual = validate_frozen_records(evidence.records[(NEW_VARIANT, 40000)])
    check_values(actual, item["summary"], "new final-only record")
    rows.append(row)
    indexed = {(r["variant"], r["training_steps"]): r for r in rows}
    for saved in comparison["rows"]:
        check_values(indexed[(saved["variant"], saved["training_steps"])], saved, "new four-cell comparison")
    saved_csv = list(csv.DictReader(io.StringIO(evidence.read_text(Path(comparison["comparison_csv"])))))
    if len(saved_csv) != 4:
        raise ValueError("new final comparison CSV is not four cells")
    for saved in saved_csv:
        expected = {key: None if saved[key] == "" else float(saved[key]) for key in FIELDS}
        check_values(indexed[(saved["variant"], int(saved["training_steps"]))], expected, "new four-cell CSV")
    original = {(r["method_id"], r["evaluation_seed"]): r for r in evidence.records[("D", 40000)]}
    for new in evidence.records[(NEW_VARIANT, 40000)]:
        old = original[(new["method_id"], new["evaluation_seed"])]
        if old["external_trace_sha256"] != new["external_trace_sha256"]:
            raise ValueError("new final external scenario trace differs")
        if new["method_id"] != METHOD and (old["metrics"] != new["metrics"]
                or old["action_trace_sha256"] != new["action_trace_sha256"]):
            raise ValueError("new final fixed baseline differs")
    return comparison, history


def final_scene_rows(final, evidence):
    output = []
    for row in final:
        for item in evidence.records[(row["variant"], 40000)]:
            if item["method_id"] != METHOD:
                continue
            metrics = item["metrics"]
            output.append({"variant": row["variant"], "training_seed": 42, "training_steps": 40000,
                "evaluation_seed": item["evaluation_seed"],
                **{key: metrics[key] for key in ("generated", "completed", "expired", "truncated",
                    "completion_ratio", "total_energy_j", "cpu_energy_j", "tx_energy_j",
                    "energy_per_completed_task_j", "completed_task_e2e_delay_s")},
                "source_records": row["source_records"]})
    return output


def component_effects(final):
    cells = {r["variant"]: r for r in final}
    output = []
    for treatment in VARIANTS[1:]:
        reference = REFERENCES[treatment]
        removal = treatment not in {"D-Shared", "D-LR"}
        for metric in METRICS:
            on, off = cells[reference][metric], cells[treatment][metric]
            difference = on - off
            higher = metric in {"completed", "completion_ratio"}
            output.append({"intervention": treatment, "reference_variant": reference,
                "treatment_variant": treatment, "is_component_removal": removal,
                "comparison_kind": "component_supervision_removal" if removal else "structure_control" if treatment == "D-Shared" else "optimizer_control",
                "metric": metric, "reference_value": on, "treatment_value": off,
                "treatment_minus_reference": -difference,
                "benefit_reference_minus_treatment": difference,
                "reference_advantage_in_preferred_direction": difference if higher else -difference,
                "preferred_direction": "higher" if higher else "lower",
                "claim_boundary": "raw total energy alone is not utility; completion and energy-per-completion must be read together"})
    return output


def interactions(final):
    cells = {r["variant"]: r for r in final}
    output = []
    for factor, d_off, s_off in (("Route event Q", "D−Event", "Shared−Event"),
                                ("Responsibility TD", "D−Responsibility", NEW_VARIANT)):
        for metric in METRICS:
            d, do, s, so = (cells[name][metric] for name in ("D", d_off, "D-Shared", s_off))
            output.append({"factor": factor, "metric": metric, "dual_on": d, "dual_off": do,
                "shared_on": s, "shared_off": so, "dual_on_minus_off": d - do,
                "shared_on_minus_off": s - so, "dual_benefit_minus_shared_benefit": (d - do) - (s - so),
                "claim_boundary": "single training seed descriptive interaction; not significance or pure-capacity causal isolation"})
    return output


def historical_rows(evidence):
    plan = evidence.read_json(ROOT / "metadata/cleanup/20261020_retire_ab/plan.json")
    output = []
    for item in plan["retired_historical_summary"]:
        source = item["source"]
        match = re.search(r"/(4|8|12|16)k/", source)
        step = 4000 if "/checkpoint_progress/20261013_4k8k/" in source else int(match.group(1)) * 1000
        values = item["pooled"]
        if (values["generated"] != 605 or item["evaluation_seeds"] != list(SEEDS)
                or item["episode_count"] != 5 or not close(values["completion_ratio"], values["completed"] / 605)):
            raise ValueError("historical aggregate identity differs")
        output.append({"variant": item["group"], "training_seed": 42, "training_steps": step,
            "completed": values["completed"], "completion_ratio": values["completion_ratio"],
            "evidence_scope": "retained_historical_aggregate_only", "original_source": source,
            "original_source_still_present": filesystem_path(ROOT / source).exists()})
    if {(r["variant"], r["training_steps"]) for r in output} != {(v, s) for v in ("A", "B") for s in (4000, 8000, 12000, 16000)}:
        raise ValueError("historical A/B coverage differs")
    return sorted(output, key=lambda x: (x["variant"], x["training_steps"]))


def frozen_diagnostic_rows(evidence):
    directory = ROOT / "metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k"
    report = evidence.read_json(directory / "03_independent_analysis.json")
    reporting = evidence.read_json(directory / "04_reporting_check.json")
    if report["status"] != "PASS" or reporting["status"] != "PASS" or report["network_updates"] != 0:
        raise ValueError("saved frozen diagnostic is not accepted")
    source_map = {Path(s["path"]).as_posix(): s["sha256"] for s in report["sources"]}
    evidence.hashes.update(verify_expected_inputs(source_map))
    result = []
    for item in report["per_seed"]:
        control, intervention = item["control"], item["intervention"]
        if control["generated"] != 605 or intervention["generated"] != 605:
            raise ValueError("frozen CPU intervention denominator differs")
        result.append({"method": item["method"], "training_seed": item["training_seed"],
            "training_steps": 40000, "scope": "frozen_inference_rule_diagnostic_not_training_ablation",
            "control_completed": control["completed"], "intervention_completed": intervention["completed"],
            "completed_delta": intervention["completed"] - control["completed"],
            "control_completion_ratio": control["completion_ratio"], "intervention_completion_ratio": intervention["completion_ratio"],
            "control_total_energy_j": control["total_energy_j"], "intervention_total_energy_j": intervention["total_energy_j"],
            "control_energy_per_completed_task_j": control["energy_per_completed_task_j"],
            "intervention_energy_per_completed_task_j": intervention["energy_per_completed_task_j"],
            "control_completed_task_weighted_e2e_delay_s": control["completed_task_e2e_delay_s"],
            "intervention_completed_task_weighted_e2e_delay_s": intervention["completed_task_e2e_delay_s"],
            "source_report": (directory / "03_independent_analysis.json").relative_to(ROOT).as_posix()})
    return result


def baseline_seed_sensitivity(evidence):
    output = []
    for seed in (42, 43, 44):
        base = filesystem_path(ROOT / f"logs/strong_baselines/development/{METHOD}/seed{seed}/40k")
        paths = list(base.glob("*/checkpoint_progress/step_040000/*/episode_metrics.jsonl"))
        if len(paths) != 1:
            raise ValueError("original D endpoint path is not unique")
        raw = Path(str(paths[0]).removeprefix("\\\\?\\"))
        records = [json.loads(line) for line in evidence.read_text(raw).splitlines() if line]
        manifest = evidence.read_json(raw.parent / "evaluation_manifest.json")
        if (manifest["training_seed"] != seed or manifest["training_steps"] != 40000
                or manifest["network_updates"] != 0 or manifest["device"] != "cpu"):
            raise ValueError("original D seed endpoint identity differs")
        values = validate_frozen_records(records)
        aggregate = evidence.read_json(raw.parent / "aggregate_metrics.json")["methods"][METHOD]
        if aggregate["pooled"]["completed"] != values["completed"]:
            raise ValueError("original D seed endpoint aggregate differs")
        output.append({"variant": "D", "training_seed": seed, "training_steps": 40000,
            "scope": "original_D_seed_sensitivity_not_ablation_replication", **values,
            "source_records": raw.relative_to(ROOT).as_posix()})
    return output


def inventory_rows(rows):
    interventions = {
        "D": "original dual-path reference; all auxiliary targets on",
        "D-Shared": "shared encoder and single GRU; existing legacy optimizer allocation retained",
        "D-LR": "Route private encoder LR raised; heads and structure unchanged",
        "D−Event": "dual-path Route event-Q auxiliary optimization off; TV/bootstrap retained",
        "Shared−Event": "shared Route event-Q auxiliary optimization off; TV/bootstrap retained",
        "D−TX-Pair": "dual-path TX-pair auxiliary optimization off; shadow and raw labels retained",
        "D−Responsibility": "dual-path responsibility-TD auxiliary optimization off; environment attribution retained",
        NEW_VARIANT: "shared responsibility-TD auxiliary optimization off; environment attribution retained"}
    result = []
    for name in VARIANTS:
        series = [r for r in rows if r["variant"] == name]
        result.append({"variant": name, "classification": "reference" if name == "D" else "completed_training_ablation",
            "status": "completed_40000", "intervention": interventions[name],
            "reference_variant": REFERENCES[name], "training_seed": 42,
            "accepted_steps": "|".join(str(r["training_steps"]) for r in sorted(series, key=lambda x:x["training_steps"])),
            "frozen_method_scene_records": len(series) * 20,
            "source": series[-1]["source_records"]})
    for name in ("C", "C-Shared"):
        result.append({"variant": name, "classification": "partial_reference" if name == "C" else "cancelled_training_ablation",
            "status": "reference_at_partial_points" if name == "C" else "cancelled_at15000_only4000_and8000_frozen_accepted",
            "intervention": "shared backbone comparison; cancelled before40k", "reference_variant": "" if name == "C" else "C",
            "training_seed": 42, "accepted_steps": "4000|8000", "frozen_method_scene_records": 40,
            "source": "metadata/audits/ablations/20261024_c_shared_backbone/run_state.json"})
    for name in ("A", "B"):
        result.append({"variant": name, "classification": "retired_historical_summary", "status": "retired_original_raw_and_models_removed_by_user",
            "intervention": "historical old-method comparison; aggregate evidence only", "reference_variant": "",
            "training_seed": 42, "accepted_steps": "4000|8000|12000|16000", "frozen_method_scene_records": "",
            "source": "metadata/cleanup/20261020_retire_ab/plan.json"})
    for name in ("CPU Idle frozen rule", "Local gradient audit"):
        result.append({"variant": name, "classification": "frozen_diagnostic_not_training_ablation",
            "status": "accepted_saved_diagnostic", "intervention": "frozen inference rule" if name.startswith("CPU") else "local fixed-replay gradient analysis",
            "reference_variant": "C/D" if name.startswith("CPU") else "D/D-Shared", "training_seed": "42|43|44" if name.startswith("CPU") else "42",
            "accepted_steps": "40000", "frozen_method_scene_records": "",
            "source": "metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k/03_independent_analysis.json" if name.startswith("CPU") else "sections/results/20261024_D_SHARED_DIAGNOSTIC_RESULTS.md"})
    for name in ("D−Physical", "D−Route-Credit"):
        result.append({"variant": name, "classification": "proposal_only", "status": "no_verified_completed_training_curve",
            "intervention": "explicit physical residual off" if name.endswith("Physical") else "whole Route-credit package off consistently",
            "reference_variant": "D", "training_seed": "", "accepted_steps": "", "frozen_method_scene_records": "",
            "source": "sections/planning/20261029_NEXT_EXPERIMENTS_ABLATION_ROBUSTNESS.md"})
    return result


def main():
    rows, evidence, comparisons = collect_saved_evidence()
    old_proof = evidence.read_json(ROOT / "logs/analysis/ablation_summary_20261029/validation.json")
    if old_proof["status"] != "PASS":
        raise ValueError("old reconciliation was not accepted")
    evidence.hashes.update(verify_expected_inputs(old_proof["source_sha256"]))
    comparison, recovery = append_shared_final(rows, evidence)
    for step in (4000, 8000):
        original = {(r["method_id"], r["evaluation_seed"]): r for r in evidence.records[("C", step)]}
        for row in evidence.records[("C-Shared", step)]:
            old = original[(row["method_id"], row["evaluation_seed"])]
            if old["external_trace_sha256"] != row["external_trace_sha256"]:
                raise ValueError("partial C comparison external scenario trace differs")
            if row["method_id"] != "ca_gat_mappo" and (old["metrics"] != row["metrics"]
                    or old["action_trace_sha256"] != row["action_trace_sha256"]):
                raise ValueError("partial C fixed baseline differs")
    validate_checkpoint_coverage(rows)
    rows.sort(key=lambda x: (list(VARIANTS).index(x["variant"]) if x["variant"] in VARIANTS else 8 + (x["variant"] == "C-Shared"), x["training_steps"]))
    final = [{**r, "matched_reference": REFERENCES[r["variant"]]} for r in rows if r["training_steps"] == 40000]
    if len(final) != 8:
        raise ValueError("fixed40k final table must contain eight configurations")
    effects, interaction = component_effects(final), interactions(final)
    for record in interaction:
        if record["factor"] == "Responsibility TD":
            saved = comparison["interaction"]["metrics"][record["metric"]]
            if not close(saved["dual_benefit_minus_shared_benefit"], record["dual_benefit_minus_shared_benefit"]):
                raise ValueError("recomputed responsibility interaction differs from accepted comparison")
    historical = historical_rows(evidence)
    diagnostic = frozen_diagnostic_rows(evidence)
    sensitivity = baseline_seed_sensitivity(evidence)
    outputs = []
    for filename, data in (("full_verified_checkpoints.csv", rows), ("final40k.csv", final),
            ("per_scene40k.csv", final_scene_rows(final, evidence)), ("component_effects.csv", effects),
            ("interactions.csv", interaction), ("inventory.csv", inventory_rows(rows)),
            ("historical_AB_summary_only.csv", historical),
            ("cancelled_C_partial.csv", [r for r in rows if r["variant"] in {"C", "C-Shared"}]),
            ("frozen_cpu_idle_diagnostic.csv", diagnostic), ("baseline_seed_sensitivity.csv", sensitivity)):
        outputs.append(write_csv(TABLES / filename, data))
    # Read all source bytes again after publishing: analysis must not mutate inputs.
    source_after = verify_expected_inputs(evidence.hashes)
    if source_after != evidence.hashes:
        raise ValueError("source input map changed during analysis")
    proof = {"status": "PASS", "scope": "saved-source readback and arithmetic only; no training/model/environment/evaluation execution",
        "verified_checkpoint_cells": len(rows), "full_D_family_checkpoint_cells": 71,
        "partial_C_family_checkpoint_cells": 4, "raw_method_scene_records_verified": len(rows) * 20,
        "completed_new_training_variants": 7, "fixed40k_configurations_including_reference": 8,
        "training_seed": 42, "evaluation_seeds": list(SEEDS), "episode_horizon": 500,
        "generated_tasks_per_learned_policy_point": 605, "source_input_files": len(evidence.hashes),
        "source_sha256": evidence.hashes, "source_inputs_unchanged_after_analysis": True,
        "all_raw_summary_aggregate_receipt_comparison_CSV_metrics_match": True,
        "all_fixed_baselines_and_external_trace_identities_match": True,
        "only40k_shared_responsibility_off_no_intermediate_curve": True,
        "undefined_rows": [{"variant": r["variant"], "training_steps": r["training_steps"]} for r in rows if r["completed"] == 0],
        "historical_scope": "eight saved aggregate summaries; excluded from1500 raw method-scene record count",
        "CPU_idle_scope": "frozen action-rule diagnostic only; excluded from training ablation count",
        "baseline_seed_scope": "original D three-seed sensitivity; not replicated ablation treatments",
        "recovery_known_recomputed_steps": recovery["known_discarded_recomputed_steps"],
        "comparison_files": [*comparisons, (NEW_AUDIT / "shared-responsibility-off/stage_040000/04_comparison.json").relative_to(ROOT).as_posix()],
        "outputs": outputs, "analysis_script_sha256": sha256(Path(__file__)),
        "regeneration": "D:/Miniconda/python.exe -B -X utf8 -m src.analysis.ablation_review_20261030_data",
        "claim_boundary": "single-seed descriptive development ablations; fixed40k main endpoint; no significance or causal purity claim"}
    AUDIT.mkdir(parents=True, exist_ok=True)
    path = AUDIT / "data_validation.json"
    content = json.dumps(proof, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise FileExistsError("existing data validation differs; preserve it")
    if not path.exists():
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(json.dumps({k: proof[k] for k in ("status", "verified_checkpoint_cells", "raw_method_scene_records_verified", "source_input_files", "outputs")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
