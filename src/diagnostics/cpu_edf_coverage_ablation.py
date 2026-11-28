"""Ablate calibration coverage in the existing matched EDF selector."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import b_cpu_matched_edf_validation as frozen
import lw_cpu_matched_edf_validation as lw


SEEDS = frozen.SEEDS
read, jsonl, digest = frozen.read, frozen.jsonl, frozen.digest
PREFIX = "cpu_edf_coverage_ablation_20261127"
CONDITIONS = ("B", "LW")
ORIGINAL, COMPLETE = frozen.ARMS
SIMPLE = "edf_without_coverage"
ARMS = (ORIGINAL, COMPLETE, SIMPLE)


class AllowAllEstimates:
    """Supply the availability marker only. EDF ranks by deadline."""

    @staticmethod
    def benefit(role, cycles, deadline, peak_cycles, frequency, waiting_slots):
        return 0.0


def output(condition, name):
    return frozen.LOGS / f"{PREFIX}_{condition}_{name}"


def reference(condition):
    return frozen if condition == "B" else lw


def proposed_plan(condition):
    ref = reference(condition)
    plan, _ = frozen.check_protocol() if condition == "B" else lw.build_plan()
    if read(ref.output("protocol.json")) != plan:
        raise ValueError("Reference development-validation protocol has changed")
    summary_path = ref.output("summary.json")
    summary = read(summary_path)
    protocol_sha = digest(ref.output("protocol.json"))
    if (summary["status"] != "PASS" or summary["training_updates"] != 0
            or summary["protocol_sha256"] != protocol_sha
            or summary["scenario_csv_sha256"] != digest(ref.output("by_scene.csv"))):
        raise ValueError("Reference summary or scene table changed")
    histories = {}
    for seed in SEEDS:
        for arm in (ORIGINAL, COMPLETE):
            name = f"seed{seed}_{arm}"
            val, raw = (ref.output(f"{name}_{suffix}") for suffix in ("validation.json", "episodes.jsonl"))
            proof = read(val)
            if (summary["receipt_sha256"][val.name] != digest(val)
                    or (proof["status"], proof["training_seed"], proof["arm"], proof["training_updates"],
                        proof["exploration"]) != ("PASS", seed, arm, 0, False)
                    or proof["raw_sha256"] != digest(raw) or proof["protocol_sha256"] != protocol_sha
                    or proof["job"] != plan["jobs"][str(seed)]):
                raise ValueError(f"Reference validation or raw episodes changed: {name}")
            histories[name] = proof["raw_sha256"]
    return {
        **plan, "source_sha256": digest(Path(__file__)), "scope": f"registered {condition} development validation",
        "condition": condition, "arms": list(ARMS), "reference_protocol_sha256": protocol_sha,
        "reference_summary_sha256": digest(summary_path), "reference_raw_sha256": histories,
        "ablation": "Count every queue head as covered. Retain the existing peak-margin window, local/remote "
                    "competition, native idle and legal frequencies, and exact EDF ordering.",
        "primary_contrast": "without coverage minus complete matched EDF, paired on-time completion rate",
        "secondary_contrasts": "Both unchanged arms as references, weighted and common-task completion delay, "
                               "total and per-completion energy, expirations and truncations.",
    }


def checked_plan(condition):
    plan = proposed_plan(condition)
    if read(output(condition, "protocol.json")) != plan:
        raise ValueError(f"The posted {condition} ablation protocol or references changed")
    return plan


def worker(condition, seed):
    plan = checked_plan(condition)
    with ExitStack() as stack:
        screen = runpy if condition == "B" else SimpleNamespace(run_path=partial(lw.load_lw_screen, stack=stack))
        stack.enter_context(patch.multiple(
            frozen, PREFIX=f"{PREFIX}_{condition}", SCENES=tuple(plan["evaluation_seeds"]),
            proposed_plan=lambda: (plan, AllowAllEstimates()), runpy=screen,
        ))
        frozen.worker(seed, SIMPLE)


def aggregate(condition):
    plan = checked_plan(condition)
    ref = reference(condition)
    protocol_sha = digest(output(condition, "protocol.json"))
    screen = runpy.run_path(str(frozen.SCREEN))
    paired = frozen.matched.baseline.matched.PAIRED
    scenarios = tuple(plan["evaluation_seeds"])
    rng = np.random.default_rng(paired.BOOTSTRAP_SEED)
    draws = paired.BOOTSTRAP_SAMPLES
    scene_ids = rng.integers(len(scenarios), size=(draws, len(scenarios)))
    seed_ids = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))

    groups, receipts, rows = {}, {}, []
    for seed in SEEDS:
        name = f"seed{seed}_{SIMPLE}"
        val, raw = (output(condition, f"{name}_{suffix}") for suffix in ("validation.json", "episodes.jsonl"))
        proof = read(val)
        if ((proof["status"], proof["training_seed"], proof["arm"], proof["training_steps"],
             proof["training_updates"], proof["exploration"]) != ("PASS", seed, SIMPLE, 40_000, 0, False)
                or proof["raw_sha256"] != digest(raw) or proof["protocol_sha256"] != protocol_sha
                or proof["job"] != plan["jobs"][str(seed)] or proof["slot_duration_s"] != 0.02):
            raise ValueError(f"Unverified {condition} ablation receipt for {name}")
        receipts[val.name] = digest(val)
        arms = {arm: jsonl(ref.output(f"seed{seed}_{arm}_episodes.jsonl")) for arm in (ORIGINAL, COMPLETE)}
        arms[SIMPLE] = jsonl(raw)
        for episodes in arms.values():
            if (tuple(row["evaluation_seed"] for row in episodes) != scenarios
                    or any(row["condition"] != condition for row in episodes)):
                raise ValueError("Unexpected evaluation condition or scene order")
        groups[seed] = arms
        for original, complete, simple in zip(*(arms[arm] for arm in ARMS), strict=True):
            frozen.verify_pair(original, complete)
            frozen.verify_pair(original, simple)
            common_delay = [after["completion_slot"] - before["completion_slot"]
                            for before, after in zip(complete["tasks"], simple["tasks"], strict=True)
                            if before["outcome"] == after["outcome"] == "done"]
            row = {"training_seed": seed, "evaluation_seed": original["evaluation_seed"],
                   "generated": original["metrics"]["generated"], "external_trace_sha256": original["external_trace_sha256"],
                   "common_completed": len(common_delay), "common_completion_slot_delta_sum": sum(common_delay)}
            for arm, record in zip(ARMS, (original, complete, simple), strict=True):
                row.update({f"{arm}_{metric}": record["metrics"][metric] for metric in frozen.matched.baseline.METRICS})
                row[f"{arm}_cpu_queue_changes"] = len(record["cpu_queue_changes"])
            rows.append(row)

    def matrix(key):
        return np.array([row[key] for row in rows]).reshape(len(SEEDS), len(scenarios))

    def resample_sum(values):
        return values[seed_ids[:, :, None], scene_ids[:, None, :]].sum(axis=(1, 2))

    generated = matrix("generated")
    sampled_generated = resample_sum(generated)
    contrasts = {}
    for compared, reference_arm in ((SIMPLE, COMPLETE), (SIMPLE, ORIGINAL), (COMPLETE, ORIGINAL)):
        delta = matrix(f"{compared}_completed") - matrix(f"{reference_arm}_completed")
        contrasts[f"{compared}_minus_{reference_arm}"] = {
            "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / generated.sum()),
            "interval_95_pp": np.quantile(100 * resample_sum(delta) / sampled_generated, [0.025, 0.975]).tolist(),
            "by_seed_completed_delta": dict(zip(map(str, SEEDS), delta.sum(axis=1).tolist(), strict=True)),
            "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        }
    delay = 20 * matrix("common_completion_slot_delta_sum")
    common = matrix("common_completed")
    common_n = resample_sum(common)
    common_reps = resample_sum(delay)
    common_delta = float(delay.sum() / common.sum()) if common.sum() else None
    common_ci = (np.quantile(common_reps[common_n > 0] / common_n[common_n > 0], [0.025, 0.975]).tolist()
                 if (common_n > 0).any() else None)
    csv_text = paired.csv_text(rows)
    summary = {"status": "PASS", "condition": condition,
               "new_frozen_episodes": len(rows), "reused_frozen_episodes": 2 * len(rows), "training_updates": 0,
               "protocol_sha256": protocol_sha, "receipt_sha256": receipts,
               "scenario_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
               "bootstrap_seed": paired.BOOTSTRAP_SEED, "bootstrap_draws": draws, "contrasts": contrasts,
               "common_tasks_simple_vs_complete": int(common.sum()), "common_delay_delta_ms": common_delta,
               "common_delay_interval_95_ms": common_ci,
               "pooled": {arm: screen["summarize"]([row for seed in SEEDS for row in groups[seed][arm]]) for arm in ARMS},
               "by_seed": {str(seed): {arm: screen["summarize"](records) for arm, records in arms.items()}
                           for seed, arms in groups.items()}}
    sys.path.insert(0, str(frozen.ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output(condition, "by_scene.csv"), csv_text),
                             (output(condition, "summary.json"), json.dumps(summary, indent=2, allow_nan=False) + "\n")),
                            group_name=f"{condition} EDF calibration-coverage ablation")
    print(f"{condition}: verified {len(rows)} paired model and scene combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.register and args.seed is not None:
        parser.error("Use --register, --seed, or neither to aggregate")
    if args.register:
        plan = proposed_plan(args.condition)
        with output(args.condition, "protocol.json").open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        print(f"{args.condition}: registered the single-factor coverage ablation", flush=True)
    elif args.seed is None:
        aggregate(args.condition)
    else:
        worker(args.condition, args.seed)
