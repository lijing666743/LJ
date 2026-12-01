"""Independently compare margin-only EDF with the two-restriction CPU rule."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import cpu_edf_factorial as factorial
import cpu_edf_independent as archive
import cpu_edf_independent_summary as analysis


ROOT, LOGS, SEEDS = archive.ROOT, archive.LOGS, archive.SEEDS
read, digest = archive.read, archive.digest
PREFIX = "cpu_edf_margin_independent_20261129"
SCENES = {"B": tuple(range(2026113000, 2026113030)), "LW": tuple(range(2026113040, 2026113070))}
ORIGINAL, DIRECT, BOTH = archive.ORIGINAL, archive.DIRECT, archive.RESTRICTED
MARGIN = factorial.MARGIN
ARMS = (ORIGINAL, DIRECT, BOTH, MARGIN)


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def protocol():
    previous = archive.registered()
    development = {condition: factorial.registered(condition) for condition in SCENES}
    history = set().union(*(map(set, previous["conditions"].values())),
                          *(set(plan["evaluation_seeds"]) for plan in development.values()),
                          previous["risk_calibration_scenes"], SEEDS)
    scene_ids = [scene for block in SCENES.values() for scene in block]
    if len(set(scene_ids)) != 60 or any(len(block) != 30 for block in SCENES.values()) or history.intersection(scene_ids):
        raise ValueError("The independent confirmation must reserve distinct B and LW scenes")
    for condition, plan in development.items():
        for seed in map(str, SEEDS):
            job, reference = previous["jobs"][seed], plan["jobs"][seed]
            if (job["environment_contract_sha256"][condition] != reference["environment_contract_sha256"]
                    or any(job[key] != reference[key] for key in ("checkpoint_sha256", "actor_sha256",
                                                                 "runtime_manifest_sha256", "source_config_hash"))):
                raise ValueError("Independent and factorial archives disagree on checkpoint or environment identity")
    sources = (Path(__file__), Path(archive.__file__), Path(analysis.__file__),
               Path(factorial.__file__), archive.output("protocol.json"),
               *(factorial.output(condition, name) for condition in SCENES
                 for name in ("protocol.json", "summary.json", "by_scene.csv")))
    return {
        **{key: previous[key] for key in ("training_steps", "training_seeds", "training_updates", "exploration", "jobs",
                                          "risk_samples_sha256", "bootstrap_seed", "bootstrap_draws")},
        "scope": "independent 4-UAV confirmation of the margin-only candidate after development ablation",
        "scenario_selection": "fixed new seed blocks, checked against development and previous independent scenes",
        "conditions": {condition: list(block) for condition, block in SCENES.items()},
        "arms": list(ARMS), "episodes": len(scene_ids) * len(SEEDS) * len(ARMS),
        "primary_condition": "B", "secondary_condition": "LW",
        "primary_contrast": "margin_only minus restricted_edf",
        "additional_contrasts": ["margin_only minus original", "margin_only minus direct_edf"],
        "primary_metric": "on-time completions / generated tasks",
        "promotion_evidence": "a positive paired 95% lower bound versus both restrictions in B and LW, with "
                              "supportive control contrasts; task latency and energy costs assessed alongside gains",
        "cost_metrics": ["same-task paired completion delay", "completed-task weighted delay",
                         "TX energy", "CPU energy", "total energy", "energy per completion", "expiration", "truncation"],
        "margin_only_rule": "all legal alternative queue heads, 0–10 inclusive peak compute margin, no lookup; "
                            "native idle and legal per-queue frequencies, rank by deadline/task/source",
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
    }


def registered():
    plan = read(output("protocol.json"))
    if plan != protocol():
        raise ValueError("Independent confirmation protocol or registered inputs changed")
    return plan


def cpu_choice(arm, proposal, mask, scores, support, delta_t, task_ids, table):
    if arm == MARGIN:
        return factorial.choose_queue(proposal, mask, scores, support, delta_t, task_ids, None,
                                      local_only=False, margin_only=True)
    return archive_default_choice(arm, proposal, mask, scores, support, delta_t, task_ids, table)


archive_default_choice = archive.cpu_choice


@contextmanager
def evaluation_scope(plan):
    with patch.multiple(archive, PREFIX=PREFIX, SCENES=SCENES, ARMS=ARMS,
                        registered=lambda: plan, cpu_choice=cpu_choice):
        yield


def preflight(seed):
    plan = registered()
    _, _, job = archive.preflight(seed, plan, verify_bytes=True)
    archive.write_once(output(f"seed{seed}_preflight.json"), {
        "status": "PASS", "training_seed": seed, "checkpoint_sha256": job["checkpoint_sha256"],
        "protocol_sha256": digest(output("protocol.json")),
    })
    print(f"seed{seed}: archived 40k file and runtime hashes verified", flush=True)


def worker(condition, seed, resume):
    plan = registered()
    with evaluation_scope(plan):
        archive.worker(condition, seed, resume)


def margin_labels(values):
    return {key.replace("restricted_minus_", "margin_only_minus_", 1)
            if key.startswith("restricted_minus_") else key: value for key, value in values.items()}


def publish(condition):
    plan = registered()
    screen = runpy.run_path(str(archive.frozen.SCREEN))
    batches, receipts = {}, {}
    with evaluation_scope(plan), patch.multiple(
        analysis, SCENES=SCENES, ARMS=ARMS, RESTRICTED=MARGIN, BENEFIT=BOTH, output=output
    ):
        for seed in SEEDS:
            records, name, sha = analysis.worker_records(plan, condition, seed)
            batches[seed] = records
            receipts[name] = sha
        metrics, rows, deadline, locality = analysis.summarize(condition, batches, screen)
    metrics["contrasts"] = margin_labels(metrics["contrasts"])
    csv_text = analysis.PAIRED.csv_text
    tables = {"by_scene.csv": csv_text([margin_labels(row) for row in rows]),
              "deadline_budget.csv": csv_text(deadline), "locality.csv": csv_text(locality)}
    report = {
        "status": "PASS", "condition": condition, "training_seeds": list(SEEDS), "evaluation_seeds": list(SCENES[condition]),
        "new_frozen_episodes": len(rows) * len(ARMS), "training_updates": 0, "exploration": False,
        "protocol_sha256": digest(output("protocol.json")), "worker_receipt_sha256": receipts,
        "table_sha256": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in tables.items()},
        "bootstrap_seed": plan["bootstrap_seed"], "bootstrap_draws": plan["bootstrap_draws"], **metrics,
    }
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    files = [(output(f"{condition}_{name}"), value) for name, value in tables.items()]
    files.append((output(f"{condition}_summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n"))
    atomic_write_text_group(files, group_name=f"{condition} margin-only independent confirmation")
    print(f"{condition}: {report['new_frozen_episodes']} frozen episodes verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "preflight", "worker", "aggregate"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=SCENES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if ((args.seed is not None) != (args.phase in ("preflight", "worker"))
            or (args.condition is not None) != (args.phase in ("worker", "aggregate"))
            or (args.resume and args.phase != "worker")):
        parser.error("Select only the seed, condition and resume options required by the phase")
    if args.phase == "register":
        archive.write_once(output("protocol.json"), protocol())
        print("Registered 60 new B and LW scenes", flush=True)
    elif args.phase == "preflight":
        preflight(args.seed)
    elif args.phase == "worker":
        worker(args.condition, args.seed, args.resume)
    else:
        publish(args.condition)
