"""Verify and summarize the independent paired EDF experiment."""

import argparse
from collections import Counter
import hashlib
import json
import math
import runpy
import sys

import numpy as np

import cpu_edf_independent as experiment


ARMS, SCENES, SEEDS = experiment.ARMS, experiment.SCENES, experiment.SEEDS
ORIGINAL, DIRECT, RESTRICTED, BENEFIT = ARMS
output, read, digest = experiment.output, experiment.read, experiment.digest
PAIRED = experiment.broad.matched.PAIRED
BUDGET = ("1-20", "21-50", "51+")
LOCALITY = ("local", "remote", "unbound")
OUTCOME = ("done", "expired", "truncated")
METRICS = (*experiment.frozen.matched.baseline.METRICS, "tx_energy_j", "cpu_energy_j")


def worker_records(plan, condition, seed):
    job = plan["jobs"][str(seed)]
    protocol_sha = digest(output("protocol.json"))
    path = output(f"{condition}_seed{seed}_validation.json")
    proof = read(path)
    if ((proof["status"], proof["condition"], proof["training_seed"], proof["training_updates"],
         proof["exploration"], proof["new_frozen_episodes"]) != ("PASS", condition, seed, 0, False, 120)
            or proof["actor_sha256"] != job["actor_sha256"] or proof["checkpoint_sha256"] != job["checkpoint_sha256"]
            or proof["protocol_sha256"] != protocol_sha):
        raise ValueError("Frozen worker receipt does not match the registered identity")
    parts = experiment.parts_for(condition, seed)
    if {part.name: digest(part) for part in parts} != proof["segments_sha256"]:
        raise ValueError("A worker segment changed after verification")
    records = experiment.accepted_families(parts, condition, seed, job, protocol_sha)
    if tuple(records) != SCENES[condition]:
        raise ValueError("Missing or misordered evaluation scenes")
    return records, path.name, digest(path)


def policy_summary(screen, records):
    report = screen["summarize"](records)
    for key in ("tx_energy_j", "cpu_energy_j"):
        report[key] = math.fsum(row["metrics"][key] for row in records)
    report["cpu_energy_by_queue_j"] = {
        queue: math.fsum(row["cpu_j_by_queue"][queue] for row in records) for queue in ("local", "remote")}
    changes = Counter()
    for row in records:
        changes.update(row["queue_changes"])
    report["queue_changes"] = dict(changes)
    return report


def cohort_rows(condition, by_seed, scope, groups):
    rows = []
    selections = {str(seed): records for seed, records in by_seed.items()}
    selections["all"] = {arm: [row for seed in SEEDS for row in by_seed[seed][arm]] for arm in ARMS}
    for seed, arms in selections.items():
        for arm, episodes in arms.items():
            counts = Counter()
            for row in episodes:
                for task in row["tasks"]:
                    if scope == "deadline_budget_slots":
                        budget = task["deadline_budget_slots"]
                        group = BUDGET[0] if budget <= 20 else BUDGET[1] if budget <= 50 else BUDGET[2]
                    else:
                        destination = task["destination"]
                        group = ("unbound" if destination is None else
                                 "local" if destination == task["source_uav"] else "remote")
                    counts[group, task["outcome"]] += 1
            n = sum(counts.values())
            if n != sum(row["metrics"]["generated"] for row in episodes):
                raise ValueError("Task cohorts do not reconcile with generated task records")
            for group in groups:
                values = [counts[group, outcome] for outcome in OUTCOME]
                total = sum(values)
                rows.append({"condition": condition, "training_seed": seed, "arm": arm, scope: group,
                             "tasks": total, "completed": values[0], "expired": values[1], "truncated": values[2],
                             "completion_ratio": values[0] / total if total else None})
    return rows


def summarize(condition, batches, screen):
    subjects = {seed: {arm: [] for arm in ARMS} for seed in SEEDS}
    traces, rows = {}, []
    comparators = (ORIGINAL, DIRECT, BENEFIT)
    for seed, families in batches.items():
        for scene, entry in families.items():
            arms = entry["arms"]
            original = arms[ORIGINAL]
            baseline = [(original["external_trace_sha256"], original["metrics"]["generated"]),
                        *[tuple(task[key] for key in experiment.TASK_FIELDS) for task in original["tasks"]]]
            if traces.setdefault(scene, baseline) != baseline:
                raise ValueError("Training seeds must share task attributes and exogenous trajectories")
            row = {"condition": condition, "training_seed": seed, "evaluation_seed": scene,
                   "generated": original["metrics"]["generated"], "external_trace_sha256": original["external_trace_sha256"]}
            for arm, episode in arms.items():
                subjects[seed][arm].append(episode)
                row.update({f"{arm}_{key}": episode["metrics"][key] for key in METRICS})
                row.update({f"{arm}_cpu_{queue}_j": energy for queue, energy in episode["cpu_j_by_queue"].items()})
                row[f"{arm}_cpu_queue_changes"] = sum(episode["queue_changes"].values())
            for arm in comparators:
                differences = [
                    (a["completion_slot"] - b["completion_slot"]) * 20
                    for a, b in zip(arms[RESTRICTED]["tasks"], arms[arm]["tasks"], strict=True)
                    if a["outcome"] == b["outcome"] == "done"
                ]
                row[f"restricted_minus_{arm}_common_n"] = len(differences)
                row[f"restricted_minus_{arm}_common_delay_sum_ms"] = sum(differences)
            rows.append(row)

    def matrix(key):
        return np.array([row[key] for row in rows]).reshape(len(SEEDS), len(SCENES[condition]))

    rng = np.random.default_rng(experiment.BOOTSTRAP_SEED)
    draws = experiment.BOOTSTRAP_SAMPLES
    scene_ids = rng.integers(len(SCENES[condition]), size=(draws, len(SCENES[condition])))
    seed_ids = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))

    def draw(array):
        return array[seed_ids[:, :, None], scene_ids[:, None, :]].sum(axis=(1, 2))

    def interval(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()

    generated = matrix("generated")
    conditional_n = generated[:, scene_ids].sum(axis=2)
    sampled_n = draw(generated)
    contrasts = {}
    for arm in comparators:
        label = f"restricted_minus_{arm}"
        counts = matrix(f"{RESTRICTED}_completed") - matrix(f"{arm}_completed")
        common = matrix(f"{label}_common_n")
        delay = matrix(f"{label}_common_delay_sum_ms")
        sampled_common = draw(common)
        contrast = {
            "completed_delta": int(counts.sum()), "delta_pp": float(100 * counts.sum() / generated.sum()),
            "paired_interval_95_pp": interval(100 * draw(counts) / sampled_n),
            "paired_seed_scene_win_tie_loss": [int((counts > 0).sum()), int((counts == 0).sum()),
                                                int((counts < 0).sum())],
            "common_completed": int(common.sum()),
            "common_delay_delta_ms": float(delay.sum() / common.sum()) if common.sum() else None,
            "paired_common_delay_interval_95_ms": interval(
                draw(delay)[sampled_common > 0] / sampled_common[sampled_common > 0])
            if (sampled_common > 0).any() else None,
            "by_seed": {},
        }
        for i, seed in enumerate(SEEDS):
            contrast["by_seed"][str(seed)] = {
                "completed_delta": int(counts[i].sum()), "delta_pp": float(100 * counts[i].sum() / generated[i].sum()),
                "paired_scene_interval_95_pp": interval(100 * counts[i, scene_ids].sum(axis=1) / conditional_n[i]),
            }
        contrasts[label] = contrast
    pooled = {arm: [row for seed in SEEDS for row in subjects[seed][arm]] for arm in ARMS}
    summary = {
        "pooled": {arm: policy_summary(screen, episodes) for arm, episodes in pooled.items()},
        "by_seed": {str(seed): {arm: policy_summary(screen, episodes) for arm, episodes in arms.items()}
                    for seed, arms in subjects.items()},
        "contrasts": contrasts,
    }
    fields = ("completed", "completion_ratio", "expired", "expiration_ratio", "truncated", "truncation_ratio",
              "completed_task_e2e_delay_s", "tx_energy_j", "cpu_energy_j", "total_energy_j", "energy_per_completed_task_j")
    summary["per_scene_descriptives"] = {}
    for arm, episodes in pooled.items():
        summary["per_scene_descriptives"][arm] = {}
        for field in fields:
            valid = [row["metrics"][field] for row in episodes if row["metrics"][field] is not None]
            summary["per_scene_descriptives"][arm][field] = {
                "mean": float(np.mean(valid)) if valid else None,
                "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else None, "valid_sample_count": len(valid),
            }
    return summary, rows, cohort_rows(condition, subjects, "deadline_budget_slots", BUDGET), cohort_rows(
        condition, subjects, "realized_destination", LOCALITY)


def publish(condition):
    plan = experiment.registered()
    screen = runpy.run_path(str(experiment.frozen.SCREEN))
    batches, receipts = {}, {}
    for seed in SEEDS:
        records, name, sha = worker_records(plan, condition, seed)
        batches[seed] = records
        receipts[name] = sha
    summary, rows, deadline, locality = summarize(condition, batches, screen)
    tables = {"by_scene.csv": PAIRED.csv_text(rows), "deadline_budget.csv": PAIRED.csv_text(deadline),
              "locality.csv": PAIRED.csv_text(locality)}
    report = {
        "status": "PASS", "condition": condition, "training_seeds": list(SEEDS), "evaluation_seeds": list(SCENES[condition]),
        "new_frozen_episodes": len(rows) * len(ARMS), "training_updates": 0, "exploration": False,
        "protocol_sha256": digest(output("protocol.json")), "worker_receipt_sha256": receipts,
        "table_sha256": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in tables.items()},
        "bootstrap_seed": experiment.BOOTSTRAP_SEED, "bootstrap_draws": experiment.BOOTSTRAP_SAMPLES, **summary,
    }
    sys.path.insert(0, str(experiment.ROOT))
    from src.artifacts import atomic_write_text_group

    files = [(output(f"{condition}_{name}"), payload) for name, payload in tables.items()]
    files.append((output(f"{condition}_summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n"))
    atomic_write_text_group(files, group_name=f"Independent EDF {condition} locked comparisons")
    print(f"{condition}: {len(rows) * len(ARMS)} frozen episodes verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=SCENES)
    publish(parser.parse_args().condition)
