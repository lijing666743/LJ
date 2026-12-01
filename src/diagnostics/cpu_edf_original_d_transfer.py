"""Test the frozen margin-only CPU EDF rule on the original dual-path D."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import cpu_edf_independent as archive
import cpu_edf_independent_summary as analysis
import cpu_edf_margin_independent as shared


ROOT, LOGS, SEEDS, SCENES = shared.ROOT, shared.LOGS, shared.SEEDS, shared.SCENES
read, digest = archive.read, archive.digest
ORIGINAL, DIRECT, MARGIN = ARMS = (shared.ORIGINAL, shared.DIRECT, shared.MARGIN)
PREFIX = "cpu_edf_original_d_transfer_20261129"
original_archive = archive.broad.matched
FIELDS = analysis.METRICS


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def protocol():
    reference = shared.registered()
    summaries = {condition: shared.output(f"{condition}_summary.json") for condition in SCENES}
    tables = {condition: shared.output(f"{condition}_by_scene.csv") for condition in SCENES}
    shared_sha = digest(shared.output("protocol.json"))
    for condition, summary_path in summaries.items():
        row = read(summary_path)
        if ((row["status"], row["training_updates"], row["new_frozen_episodes"], row["protocol_sha256"])
                != ("PASS", 0, 360, shared_sha)
                or row["evaluation_seeds"] != reference["conditions"][condition]
                or row["table_sha256"]["by_scene.csv"] != digest(tables[condition])):
            raise ValueError("The D-Shared comparison does not match the registered scenes")
    runs = read(LOGS / "experiment_batches.json")["runs"]
    jobs = {}
    for seed in SEEDS:
        _, physical, manifest, receipt = archive.broad.references("d", seed)
        run = runs[f"d_seed{seed}"]
        environments = reference["jobs"][str(seed)]["environment_contract_sha256"]
        if ((run["model"], run["training_seed"], run["steps"]) != ("D", seed, 40_000)
                or run["checkpoint_sha256"] != manifest["job"]["checkpoint_sha256"]
                or run["config_hash"] != manifest["source_training_config_hash"]
                or physical[0]["environment_contract_sha256"] != environments["B"]):
            raise ValueError("The original D weight or source condition differs from its archived identity")
        jobs[str(seed)] = {
            "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": receipt["actor_sha256"],
            "source_config_hash": run["config_hash"], "runtime_manifest_sha256": manifest["job"]["runtime_manifest_sha256"],
            "runtime_name": original_archive.RUNTIME.name, "environment_contract_sha256": environments,
            "checkpoint": run["checkpoint"], "snapshot": run["snapshot"], "run_id": run["run_id"],
        }
    sources = (Path(__file__), Path(archive.__file__), Path(analysis.__file__), Path(shared.__file__),
               Path(shared.factorial.__file__), Path(original_archive.__file__), archive.frozen.SCREEN,
               LOGS / "experiment_batches.json", shared.output("protocol.json"), *summaries.values(), *tables.values())
    return {
        "scope": "4-UAV cross-backbone frozen validation on the same B/LW scenes as D-Shared",
        "model": "original dual-path D", "training_steps": 40_000,
        "training_seeds": list(SEEDS), "training_updates": 0, "exploration": False,
        "conditions": reference["conditions"], "jobs": jobs, "arms": list(ARMS),
        "episodes": sum(map(len, SCENES.values())) * len(SEEDS) * len(ARMS),
        "primary_metric": "on-time completions divided by generated tasks",
        "contrasts": ["margin_only minus original", "margin_only minus direct_edf", "direct_edf minus original",
                      "margin-only gain in D minus the matched gain in D-Shared"],
        "primary_condition": "B", "secondary_condition": "LW",
        "interpretation": "report paired 95% intervals and each training seed, with cost metrics alongside gains",
        "cpu_rule": reference["margin_only_rule"],
        "risk_samples_sha256": reference["risk_samples_sha256"],
        "bootstrap_seed": reference["bootstrap_seed"], "bootstrap_draws": reference["bootstrap_draws"],
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
    }


def registered():
    plan = read(output("protocol.json"))
    if plan != protocol():
        raise ValueError("Original D transfer protocol or its registered inputs changed")
    return plan


@contextmanager
def evaluation_scope(plan):
    with patch.multiple(archive, PREFIX=PREFIX, SCENES=SCENES, ARMS=ARMS,
                        registered=lambda: plan, cpu_choice=shared.cpu_choice):
        yield


def preflight(seed):
    plan = registered()
    runtime, _, job = archive.preflight(seed, plan, verify_bytes=True)
    screen = runpy.run_path(str(archive.frozen.SCREEN))
    sys.path.insert(0, str(runtime))
    from src.config import load_run_config

    source = load_run_config(ROOT / job["snapshot"])
    if (source.config_hash != job["source_config_hash"] or source.seed != seed
            or not source.training.mappo.route_private_backbone):
        raise ValueError("Preflight requires the original D training configuration with private Route backbone")
    for condition, scenes in SCENES.items():
        config = screen["target_config"](source, condition, scenes)
        contract = screen["identity"](screen["environment_contract"](config))
        if contract != job["environment_contract_sha256"][condition]:
            raise ValueError("Original D does not match the corresponding D-Shared environment")
    archive.write_once(output(f"seed{seed}_preflight.json"), {
        "status": "PASS", "training_seed": seed, "checkpoint_sha256": job["checkpoint_sha256"],
        "protocol_sha256": digest(output("protocol.json")),
    })
    print(f"seed{seed}: original dual-path D weight and matched B/LW contracts verified", flush=True)


def worker(condition, seed, resume):
    plan = registered()
    with evaluation_scope(plan):
        archive.worker(condition, seed, resume)


def worker_records(plan, condition, seed):
    job = plan["jobs"][str(seed)]
    path = output(f"{condition}_seed{seed}_validation.json")
    proof = read(path)
    protocol_sha = digest(output("protocol.json"))
    if ((proof["status"], proof["condition"], proof["training_seed"], proof["training_updates"],
         proof["exploration"], proof["new_frozen_episodes"])
            != ("PASS", condition, seed, 0, False, len(SCENES[condition]) * len(ARMS))
            or proof["actor_sha256"] != job["actor_sha256"] or proof["checkpoint_sha256"] != job["checkpoint_sha256"]
            or proof["protocol_sha256"] != protocol_sha):
        raise ValueError("Original D worker receipt differs from the registered run")
    with evaluation_scope(plan):
        parts = archive.parts_for(condition, seed)
        if {part.name: digest(part) for part in parts} != proof["segments_sha256"]:
            raise ValueError("A verified original D part changed")
        records = archive.accepted_families(parts, condition, seed, job, protocol_sha)
    if tuple(records) != SCENES[condition]:
        raise ValueError("Missing original D scenes")
    return records, path.name, digest(path)


def summarize(plan, condition, batches, screen):
    with shared.output(f"{condition}_by_scene.csv").open(encoding="utf-8", newline="") as stream:
        shared_rows = {(int(row["training_seed"]), int(row["evaluation_seed"])): row
                       for row in csv.DictReader(stream)}
    pairs = ((MARGIN, ORIGINAL), (MARGIN, DIRECT), (DIRECT, ORIGINAL))
    subjects = {seed: {arm: [] for arm in ARMS} for seed in SEEDS}
    rows = []
    for seed, block in batches.items():
        for scene, family in block.items():
            arms = family["arms"]
            native = arms[ORIGINAL]
            control = shared_rows[seed, scene]
            generated = native["metrics"]["generated"]
            if ((int(control["generated"]), control["external_trace_sha256"])
                    != (generated, native["external_trace_sha256"])):
                raise ValueError("The two backbones do not share exogenous settings")
            row = {"training_seed": seed, "evaluation_seed": scene, "generated": generated,
                   "external_trace_sha256": native["external_trace_sha256"],
                   "shared_original_completed": int(control["original_completed"]),
                   "shared_margin_only_completed": int(control["margin_only_completed"])}
            for arm, result in arms.items():
                subjects[seed][arm].append(result)
                row.update({f"{arm}_{key}": result["metrics"][key] for key in FIELDS})
                row[f"{arm}_cpu_queue_changes"] = sum(result["queue_changes"].values())
            for after, before in pairs:
                label = f"{after}_minus_{before}"
                delays = [20 * (a["completion_slot"] - b["completion_slot"])
                          for a, b in zip(arms[after]["tasks"], arms[before]["tasks"], strict=True)
                          if a["outcome"] == b["outcome"] == "done"]
                row[f"{label}_common_n"] = len(delays)
                row[f"{label}_common_delay_sum_ms"] = sum(delays)
            rows.append(row)

    def matrix(key):
        return np.array([row[key] for row in rows]).reshape(len(SEEDS), len(SCENES[condition]))

    rng = np.random.default_rng(plan["bootstrap_seed"])
    samples = plan["bootstrap_draws"]
    scene_ids = rng.integers(len(SCENES[condition]), size=(samples, len(SCENES[condition])))
    seed_ids = rng.integers(len(SEEDS), size=(samples, len(SEEDS)))

    def paired_sum(values):
        return values[seed_ids[:, :, None], scene_ids[:, None, :]].sum(axis=(1, 2))

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    generated = matrix("generated")
    sampled_n = paired_sum(generated)

    def comparison(delta):
        return {
            "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / generated.sum()),
            "paired_interval_95_pp": interval(100 * paired_sum(delta) / sampled_n),
            "paired_seed_scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "by_seed_completed_delta": {str(seed): int(delta[i].sum()) for i, seed in enumerate(SEEDS)},
        }

    contrasts = {}
    for after, before in pairs:
        label = f"{after}_minus_{before}"
        delta = matrix(f"{after}_completed") - matrix(f"{before}_completed")
        counts = matrix(f"{label}_common_n")
        delay = matrix(f"{label}_common_delay_sum_ms")
        sampled_common = paired_sum(counts)
        valid = sampled_common > 0
        contrasts[label] = {
            **comparison(delta), "common_completed": int(counts.sum()),
            "common_delay_delta_ms": float(delay.sum() / counts.sum()) if counts.sum() else None,
            "paired_common_delay_interval_95_ms": interval(paired_sum(delay)[valid] / sampled_common[valid])
            if valid.any() else None,
        }
    original_gain = matrix(f"{MARGIN}_completed") - matrix(f"{ORIGINAL}_completed")
    shared_gain = matrix("shared_margin_only_completed") - matrix("shared_original_completed")
    relative = comparison(original_gain - shared_gain)
    pooled = {arm: [row for seed in SEEDS for row in subjects[seed][arm]] for arm in ARMS}
    with patch.object(analysis, "ARMS", ARMS):
        deadline = analysis.cohort_rows(condition, subjects, "deadline_budget_slots", analysis.BUDGET)
        locality = analysis.cohort_rows(condition, subjects, "realized_destination", analysis.LOCALITY)
    return {
        "pooled": {arm: analysis.policy_summary(screen, records) for arm, records in pooled.items()},
        "by_seed": {str(seed): {arm: analysis.policy_summary(screen, records) for arm, records in arms.items()}
                    for seed, arms in subjects.items()},
        "contrasts": contrasts, "original_d_minus_d_shared_margin_gain": relative,
    }, rows, deadline, locality


def publish(condition):
    plan = registered()
    screen = runpy.run_path(str(archive.frozen.SCREEN))
    batches, receipts = {}, {}
    for seed in SEEDS:
        records, name, sha = worker_records(plan, condition, seed)
        batches[seed] = records
        receipts[name] = sha
    metrics, rows, deadline, locality = summarize(plan, condition, batches, screen)
    csv_text = analysis.PAIRED.csv_text
    tables = {"by_scene.csv": csv_text(rows), "deadline_budget.csv": csv_text(deadline), "locality.csv": csv_text(locality)}
    report = {
        "status": "PASS", "condition": condition, "training_seeds": list(SEEDS), "evaluation_seeds": list(SCENES[condition]),
        "new_frozen_episodes": len(rows) * len(ARMS), "training_updates": 0, "exploration": False,
        "protocol_sha256": digest(output("protocol.json")), "worker_receipt_sha256": receipts,
        "table_sha256": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in tables.items()},
        "bootstrap_seed": plan["bootstrap_seed"], "bootstrap_draws": plan["bootstrap_draws"], **metrics,
    }
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    files = [(output(f"{condition}_{name}"), content) for name, content in tables.items()]
    files.append((output(f"{condition}_summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n"))
    atomic_write_text_group(files, group_name=f"{condition} original D margin-only transfer")
    print(f"{condition}: {report['new_frozen_episodes']} original D frozen episodes verified", flush=True)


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
        parser.error("Select the seed, condition and resume options required by the phase")
    if args.phase == "register":
        archive.write_once(output("protocol.json"), protocol())
        print("Registered three original D policies on the 60 matched B and LW scenes", flush=True)
    elif args.phase == "preflight":
        preflight(args.seed)
    elif args.phase == "worker":
        worker(args.condition, args.seed, args.resume)
    else:
        publish(args.condition)
