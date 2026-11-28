"""Run the seed42 common-scenario comparison after both training chains pass."""

from dataclasses import replace
from pathlib import Path
from time import sleep
from unittest.mock import patch
import argparse
import csv
import os

from . import qmix_runner
from .development_bridge import read_rows, summarize, validate_pair, validate_rows
from ..config import load_run_config
from ..training.d_lr_campaign import CampaignState, ROOT, STAGES, digest, publish, read_json
from ..training.d_main_to_route_campaign import CAMPAIGN, PROFILES, VARIANTS


SCENES = tuple(range(2026103100, 2026103120))
METHOD = "c_feature_credit_qmix"
BATCH = CAMPAIGN / "development20"
ARCHIVE_AUDIT = ROOT / "metadata/audits/development_bridge/20261104/evaluation_crosscheck.json"
ARCHIVES = {
    "D42": ROOT / "logs/development_bridge/20261104/development/D42",
    "Shared42": ROOT / "logs/credit_evidence/20261031/independent_validation/responsibility42",
}


def archived_reference():
    audit = read_json(ARCHIVE_AUDIT)
    if audit["status"] != "PASS":
        raise ValueError("Common development archive has no successful cross-check")
    result = {}
    for label, directory in ARCHIVES.items():
        path = directory / "episodes.jsonl"
        receipt_path = directory / "validation.json"
        expected = audit["receipt_hashes"][label]
        receipt = read_json(receipt_path)
        if (digest(path) != expected["record_sha256"]
                or digest(receipt_path) != expected["receipt_sha256"]
                or (receipt["status"], receipt["network_updates"]) != ("PASS", 0)):
            raise ValueError(f"Archived baseline identity changed: {label}")
        rows = read_rows(path)
        validate_rows(rows, SCENES, METHOD)
        result[label] = rows
    validate_pair(result["Shared42"], result["D42"])
    return result


def training_is_ready(state):
    if state["status"] == "failed":
        raise RuntimeError(f"Training chain failed before unified evaluation: {state.get('error')}")
    if state["status"] != "completed":
        return False
    expected = [CAMPAIGN / variant / f"{step // 1000}k" / "validation.json"
                for variant in VARIANTS for step in STAGES]
    if state["active_child_pid"] is not None or [Path(p) for p in state["completed_stages"]] != expected:
        raise ValueError("Completed training state does not list both full accepted chains")
    if any(read_json(path)["status"] != "PASS" for path in expected):
        raise ValueError("At least one training stage has no successful acceptance")
    return True


def accepted_model(variant, plan):
    receipt = read_json(CAMPAIGN / variant / "40k/validation.json")
    profile = ROOT / PROFILES / f"d-main-to-route-{variant}-seed42-40k.json"
    source = load_run_config(profile)
    scheduled, = (row for row in plan["stages"] if row["variant"] == variant and row["target"] == 40000)
    expected = ROOT / source.artifact_paths()["final_checkpoint"]
    values = (receipt["status"], receipt["seed"], receipt["factual_steps"], receipt["optimizer_updates"])
    if (values != ("PASS", 42, 40000, 1249)
            or receipt["config_hash"] != source.config_hash or source.config_hash != scheduled["config_hash"]
            or receipt["run_id"] != scheduled["run_id"] or expected != Path(receipt["checkpoint_path"])
            or digest(profile) != plan["profile_sha256"][variant] or digest(expected) != receipt["checkpoint_sha256"]):
        raise ValueError(f"Final training checkpoint identity differs: {variant}")
    return source, expected, receipt["checkpoint_sha256"]


def evaluate(variant, source, checkpoint, checkpoint_hash, state):
    import torch
    from ..models.qmix_continuation import state_digest
    from ..models.qmix_trainer import QMIXTrainer

    output = ROOT / f"logs/ablations/d-main-to-route/{variant}/seed42/development20"
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    config = replace(source, mode="evaluation", launch_profile=None,
                     evaluation=replace(source.evaluation, evaluation_seeds=SCENES, update_network=False),
                     training=replace(source.training, formal_rl_enabled=False),
                     output=replace(source.output, logs_dir=str(output)))
    runner = qmix_runner.QMIXEvaluationRunner(
        config, checkpoint, device="cpu", expected_training_steps=40000,
    )
    if runner.checkpoint_hash != checkpoint_hash or runner.source_seed != 42:
        raise ValueError("Evaluation opened a different checkpoint")
    before = state_digest(runner.agent.state_dict())
    state.update(phase="frozen_evaluation", active_variant=variant, completed_scenes=0)
    completed = 0

    def progress(event):
        nonlocal completed
        completed += 1
        state.update(completed_scenes=completed, latest_scene=event["evaluation_seed"])

    with (
        patch.object(qmix_runner, "method_suite", return_value=(METHOD,)),
        patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Evaluation cannot optimize")),
        patch.object(QMIXTrainer, "train", side_effect=AssertionError("Evaluation cannot train")),
    ):
        runner.run(progress=progress)
    if state_digest(runner.agent.state_dict()) != before or digest(checkpoint) != checkpoint_hash:
        raise ValueError("Frozen model or checkpoint changed")
    paths = runner.artifact_paths()
    rows = read_rows(paths["episodes"])
    validate_rows(rows, SCENES, METHOD)
    return rows, {"checkpoint_sha256": checkpoint_hash, "evaluation_run_id": runner.run_id,
                  "episodes_path": str(paths["episodes"]), "episodes_sha256": digest(paths["episodes"])}


def publish_comparison(rows, sources, batch):
    summaries = [{"model": label, "training_seed": 42, "training_steps": 40000, "scenes": len(records),
                  "record_origin": "reused" if label in ARCHIVES else "new", **summarize(records)}
                 for label, records in rows.items()]
    output = ROOT / "dashboard_logs/ablations/d-main-to-route/seed42/development20"
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("model_summary.csv", summaries), ("per_scene_metrics.csv", [
        {"model": label, "scene": r["evaluation_seed"], "external_trace_sha256": r["external_trace_sha256"],
         **r["metrics"]} for label, group in rows.items() for r in group
    ])):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            report = csv.DictWriter(stream, fieldnames=tuple(records[0]))
            report.writeheader()
            report.writerows(records)
    publish(batch / "comparison.json", {
        "status": "PASS", "protocol": "fixed_40k_common_development_scenarios", "scenes": list(SCENES),
        "new_evaluation_episodes": 40, "reused_baseline_episodes": 40,
        "training_calls": 0, "network_updates": 0, "sources": sources,
        "baseline_archive_sha256": digest(ARCHIVE_AUDIT), "model_summary": summaries,
        "summary_csv": str(output / "model_summary.csv"),
        "per_scene_csv": str(output / "per_scene_metrics.csv"),
    })


def main(*, retry=False):
    from ..models.qmix_trainer import implementation_fingerprints

    batch = BATCH
    if retry:
        original = read_json(BATCH / "run_state.json")
        if (original["status"] != "failed" or original["evaluation_episodes"] != 0
                or original.get("completed_scenes", 0) != 0):
            raise ValueError("Retry requires a failed evaluation before any scene finished")
        batch = BATCH.with_name("development20_retry_01")
    batch.mkdir(parents=True, exist_ok=False)
    plan = read_json(CAMPAIGN / "plan.json")
    eval_sources = qmix_runner.evaluation_fingerprints()
    references = archived_reference()
    state_path = batch / "run_state.json"
    publish(state_path, {"status": "armed", "phase": "waiting_for_both_40k",
                         "process_id": os.getpid(), "scenes_per_model": len(SCENES),
                         "evaluation_episodes": 0, "training_calls": 0})
    state = CampaignState(state_path)
    state.start()
    try:
        while not training_is_ready(read_json(CAMPAIGN / "run_state.json")):
            sleep(45)
        state.update(status="running", phase="validating_both_checkpoints")
        if (implementation_fingerprints() != plan["scientific_source_sha256"]
                or qmix_runner.evaluation_fingerprints() != eval_sources):
            raise ValueError("Training or evaluation sources changed since handoff")
        models = {variant: accepted_model(variant, plan) for variant in VARIANTS}
        sources = {}
        for label, variant in (("D-Fixed", "fixed"), ("D-Gated", "gated")):
            rows, sources[label] = evaluate(variant, *models[variant], state)
            validate_pair(rows, references["D42"])
            references[label] = rows
        publish_comparison(references, sources, batch)
        state.update(status="completed", phase="completed", evaluation_episodes=40,
                     comparison=str(batch / "comparison.json"))
    except BaseException as exc:
        state.update(status="failed", phase="failed", error=str(exc))
        raise
    finally:
        state.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", action="store_true", help="Retry a failed batch that evaluated zero scenes")
    main(retry=parser.parse_args().retry)
