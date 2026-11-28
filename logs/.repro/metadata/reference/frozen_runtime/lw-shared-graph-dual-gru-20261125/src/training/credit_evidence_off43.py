"""Isolated contracts and saved-result comparison for the authorized OFF43 arm."""
from __future__ import annotations

import copy
import csv
import io
from pathlib import Path

from .credit_evidence_protocol import ROOT, SCENES, validate_pair_records, summarize, read_verified_result
from .d_lr_campaign import read_json, digest, publish, source_fingerprints

AUDIT = ROOT / "metadata/audits/credit_evidence/20261031_off43"
PREDECESSOR = ROOT / "metadata/audits/credit_evidence/20261031"
PROFILES = ROOT / "experiments/credit_evidence/20261031_off43"
PROFILE = PROFILES / "off-seed43-40k.json"
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/credit_evidence_off43_20261101"
MODE = "responsibility_td_off_v1"
LABELS = ("responsibility42", "off42", "uniform42", "responsibility43", "uniform43", "off43")


def validate_config(config):
    from ..config import load_run_config
    on = load_run_config(ROOT / "experiments/credit_evidence/20261031/responsibility-seed43-40k.json")
    current, original = copy.deepcopy(config.resolved_dict()), on.resolved_dict()
    if (config.seed != 43 or config.mode != "rl" or config.training.qmix.responsibility_td_supervision_mode != MODE
            or config.training.qmix.max_training_environment_steps != 40000
            or config.training.qmix.max_training_episodes != 80 or config.environment.episode_horizon != 500
            or config.training.qmix.checkpoint_interval_steps != 4000):
        raise ValueError("OFF43 budget/seed/mode differs")
    for data in (current, original):
        data.pop("output")
        data["training"]["qmix"].pop("responsibility_td_supervision_mode", None)
    if current != original:
        raise ValueError("OFF43 changes scientific settings beyond auxiliary mode")
    for name, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
        if (ROOT / getattr(config.output, name)).resolve() != ROOT / f"{prefix}/credit_evidence/20261031_off43/off/seed43/40k":
            raise ValueError("OFF43 output is not isolated")


def verify_predecessor():
    evidence = read_json(AUDIT / "predecessor_completion_evidence.json")
    handoff = read_json(AUDIT / "handoff_state.json")
    state = read_json(PREDECESSOR / "run_state.json")
    if (evidence.get("status") != "PASS" or not handoff.get("predecessor_completed_and_reported")
            or not evidence.get("final_five_model_table_displayed_in_original_chat")
            or state.get("status") != "completed" or state.get("factual_steps_total") != 80000
            or state.get("active_child_pid") is not None or (PREDECESSOR / "campaign.lock").exists()
            or evidence["native_exit"].get("exit_code") != 0
            or not evidence["native_exit"].get("actual_tool_completion_observed")
            or digest(PREDECESSOR / "run_state.json") != evidence["completion_state_sha256"]
            or digest(evidence["comparison_csv"]) != evidence["comparison_csv_sha256"]):
        raise ValueError("Predecessor completion/report/exit differs")
    if digest(evidence["readonly_crosscheck"]) != evidence["readonly_crosscheck_sha256"]:
        raise ValueError("Predecessor verified-result evidence changed")
    crosscheck = read_json(evidence["readonly_crosscheck"])
    for path, expected in crosscheck["evidence_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Predecessor model/config/result changed: " + path)
    return evidence


def verify_old_scientific_sources():
    from ..models.qmix_trainer import implementation_fingerprints
    frozen = read_json(SNAPSHOT / "manifest.json")
    for path, expected in implementation_fingerprints().items():
        if frozen["files"].get(path) != expected:
            raise ValueError("Scientific learning/evaluation implementation changed: " + path)
    for path, expected in frozen["files"].items():
        if path.startswith("experiments/") and digest(ROOT / path) != expected:
            raise ValueError("Existing config identity changed: " + path)
    return {"learning_source_sha256": implementation_fingerprints(),
            "old_configs_checked": sum(p.startswith("experiments/") for p in frozen["files"])}


def read_old_groups():
    paths = [*read_json(PREDECESSOR / "protocol.json")["validation_jobs"],
             str(PREDECESSOR / "jobs/responsibility43.json"), str(PREDECESSOR / "jobs/uniform43.json")]
    return {read_json(path)["label"]: read_verified_result(read_json(path))[0] for path in paths}


def write_comparison(groups, scenes, directory, csv_path, *, horizon=500):
    """Pool actual records; engineering calls use their explicit short horizon."""
    validate_pair_records(groups, scenes, horizon)
    rows = [{"variant": label, "evaluation_scenes": len(scenes), **summarize(records)} for label, records in groups.items()]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(out.getvalue())
    proof = {"status": "PASS", "rows": rows, "csv": str(csv_path), "csv_sha256": digest(csv_path),
             "actual_saved_learned_policy_episodes": sum(map(len, groups.values())), "scenes": list(scenes),
             "horizon": horizon, "external_traces_paired": True,
             "claim_boundary": "Descriptive validation only; two training seeds do not establish significance/equivalence"}
    publish(Path(directory) / "04_comparison.json", proof)
    return proof


def write_final_comparison(groups):
    if set(groups) != set(LABELS):
        raise ValueError("Final comparison requires all six preregistered models")
    return write_comparison({label: groups[label] for label in LABELS}, SCENES,
        AUDIT / "off/stage_040000", ROOT / "dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv")


def check_preflight():
    from ..config import load_run_config
    from .credit_evidence_protocol import verify_snapshot
    proof = read_json(AUDIT / "01_preflight.json")
    auth = read_json(AUDIT / "authorization.json")
    if (proof.get("status") != "PASS" or proof.get("source_sha256") != source_fingerprints()
            or auth.get("additional_production_real_steps") != 40000 or auth.get("seed") != 43
            or auth.get("intermediate_frozen_evaluation") is not False
            or proof.get("authorization_sha256") != digest(AUDIT / "authorization.json")
            or proof.get("protocol_sha256") != digest(AUDIT / "protocol.json")
            or proof.get("config_sha256") != digest(PROFILE)):
        raise ValueError("OFF43 source/authorization/protocol/config preflight differs")
    config = load_run_config(PROFILE)
    validate_config(config)
    if config.config_hash != proof["config_hash"]:
        raise ValueError("OFF43 resolved identity differs")
    for path, expected in proof["evidence_sha256"].items():
        if digest(path) != expected:
            raise ValueError("OFF43 engineering evidence changed: " + path)
    verify_snapshot(SNAPSHOT, proof["snapshot_manifest_sha256"])
    verify_predecessor()
    verify_old_scientific_sources()
    return proof
