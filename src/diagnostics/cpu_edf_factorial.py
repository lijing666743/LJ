"""Freeze the two CPU EDF restrictions and measure their paired effects."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import b_cpu_queue_rules as broad
import cpu_edf_coverage_ablation as coverage


frozen = coverage.frozen
ROOT, LOGS, SEEDS = frozen.ROOT, frozen.LOGS, frozen.SEEDS
read, digest, jsonl = frozen.read, frozen.digest, frozen.jsonl
PREFIX = "cpu_edf_factorial_20261129"
BOTH, LOCAL, MARGIN, NEITHER = ARMS = ("both", "local_only", "margin_only", "neither")
FLAGS = {BOTH: (True, True), LOCAL: (True, False), MARGIN: (False, True), NEITHER: (False, False)}
CONTRASTS = {
    "local_when_margin_on": {BOTH: 1, MARGIN: -1},
    "local_when_margin_off": {LOCAL: 1, NEITHER: -1},
    "margin_when_local_on": {BOTH: 1, LOCAL: -1},
    "margin_when_local_off": {MARGIN: 1, NEITHER: -1},
    "both_minus_neither": {BOTH: 1, NEITHER: -1},
    "interaction": {BOTH: 1, LOCAL: -1, MARGIN: -1, NEITHER: 1},
}


def choose_queue(proposal, mask, scores, support, delta_t, task_ids, _table, *, local_only, margin_only):
    original, local = proposal.cpu_queue, mask.uav_id
    if original == mask.cpu_idle_action:
        return proposal, None
    atoms = frozen.matched.FIXED.best_atoms(mask, scores, support)
    if original not in atoms or atoms[original][1] != proposal.cpu_frequency:
        raise ValueError("The proposed CPU action does not use its highest-scored legal frequency")

    def priority(source):
        index = mask.cpu_queue_domain.index(source) - 1
        return (mask.cpu_deadline_context[index][1], int(task_ids[source]), source)

    def eligible(source):
        if local_only and (source == local) == (original == local):
            return False
        if margin_only:
            index = mask.cpu_queue_domain.index(source) - 1
            cycles, deadline, fmax = mask.cpu_deadline_context[index]
            margin = deadline - math.ceil(cycles / (fmax * delta_t))
            return 0 <= margin <= frozen.matched.FIXED.MAX_CANDIDATE_MARGIN
        return True

    candidates = [original] + [source for source in atoms if source != original and eligible(source)]
    chosen = min(candidates, key=priority)
    if chosen == original:
        return proposal, None
    level = atoms[chosen][1]
    actual = replace(proposal, cpu_queue=chosen, cpu_frequency=level)
    if not mask.is_legal(actual):
        raise ValueError("EDF ablation proposed an illegal CPU action")
    return actual, {"uav_id": local, "original_source": original, "chosen_source": chosen,
                    "original_task_id": int(task_ids[original]), "chosen_task_id": int(task_ids[chosen]),
                    "chosen_frequency": level}


def output(condition, name):
    return LOGS / f"{PREFIX}_{condition}_{name}"


def source_paths(condition, seed, arm):
    if arm == BOTH:
        suffix = f"seed{seed}_{coverage.SIMPLE}"
        return tuple(coverage.output(condition, f"{suffix}_{item}") for item in ("episodes.jsonl", "validation.json"))
    suffix = f"seed{seed}_{arm}"
    return tuple(output(condition, f"{suffix}_{item}") for item in ("episodes.jsonl", "validation.json"))


def protocol(condition):
    reference = coverage.checked_plan(condition)
    parent = coverage.output(condition, "protocol.json")
    summary_path = coverage.output(condition, "summary.json")
    summary = read(summary_path)
    if (summary["status"] != "PASS" or summary["training_updates"] != 0
            or summary["protocol_sha256"] != digest(parent)
            or summary["scenario_csv_sha256"] != digest(coverage.output(condition, "by_scene.csv"))):
        raise ValueError("Calibration-coverage ablation provenance is invalid")
    reused = {}
    for seed in SEEDS:
        raw, receipt = source_paths(condition, seed, BOTH)
        if summary["receipt_sha256"][receipt.name] != digest(receipt) or read(receipt)["raw_sha256"] != digest(raw):
            raise ValueError("Reused both-on result has changed")
        reused.update({raw.name: digest(raw), receipt.name: digest(receipt)})
    return {
        **{key: reference[key] for key in ("evaluation_seeds", "training_seeds", "training_steps",
                                          "training_updates", "exploration", "model", "jobs")},
        "condition": condition, "scope": "4 UAV development-only CPU EDF factorial; no holdout replay",
        "checkpoint_init": "historical B contract; replay with registered condition",
        "arms": {arm: {"local_remote_only": local, "peak_margin_window_slots": [0, 10] if margin else None}
                 for arm, (local, margin) in FLAGS.items()},
        "shared_rule": "Native idle, highest-scored legal per-queue CPU frequency, original action retained "
                       "if EDF finds no earlier-ranked eligible alternative, tie order deadline/task/source",
        "primary_metric": "paired on-time completions per generated task",
        "contrasts": CONTRASTS,
        "confidence_intervals": "unadjusted percentile intervals, paired training-seed and scene resampling",
        "bootstrap_seed": broad.matched.PAIRED.BOOTSTRAP_SEED, "bootstrap_draws": broad.matched.PAIRED.BOOTSTRAP_SAMPLES,
        "reused_episodes": len(SEEDS) * len(reference["evaluation_seeds"]),
        "planned_new_episodes": (len(ARMS) - 1) * len(SEEDS) * len(reference["evaluation_seeds"]),
        "reused_sha256": reused, "source_sha256": {
            path.name: digest(path) for path in (Path(__file__), parent, summary_path, Path(coverage.__file__),
                                               Path(frozen.__file__), Path(frozen.matched.__file__), Path(broad.__file__),
                                               Path(coverage.lw.__file__), frozen.SCREEN, Path(frozen.matched.FIXED.__file__))
        },
    }


def register(condition):
    plan = protocol(condition)
    with output(condition, "protocol.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")


def registered(condition):
    plan = read(output(condition, "protocol.json"))
    if plan != protocol(condition):
        raise ValueError("Registered factorial protocol or one of its sources changed")
    return plan


def load_arm(plan, seed, arm):
    condition = plan["condition"]
    raw, receipt = source_paths(condition, seed, arm)
    proof = read(receipt)
    protocol_path = (coverage.output(condition, "protocol.json") if arm == BOTH
                     else output(condition, "protocol.json"))
    if ((proof["status"], proof["training_seed"], proof["arm"], proof["training_steps"],
         proof["training_updates"], proof["exploration"], proof["slot_duration_s"])
            != ("PASS", seed, coverage.SIMPLE if arm == BOTH else arm, 40_000, 0, False, 0.02)
            or proof["raw_sha256"] != digest(raw) or proof["protocol_sha256"] != digest(protocol_path)
            or proof["job"] != plan["jobs"][str(seed)]):
        raise ValueError(f"Invalid frozen worker receipt for {condition} seed{seed} {arm}")
    rows = jsonl(raw)
    if ([row["evaluation_seed"] for row in rows] != plan["evaluation_seeds"]
            or any(row["condition"] != condition for row in rows)):
        raise ValueError("Unexpected scenes")
    return rows


def worker(condition, seed):
    plan = registered(condition)
    for arm in (LOCAL, MARGIN, NEITHER):
        raw, receipt = source_paths(condition, seed, arm)
        if raw.exists() or receipt.exists():
            load_arm(plan, seed, arm)
            continue
        local, margin = FLAGS[arm]
        selector = partial(choose_queue, local_only=local, margin_only=margin)
        with ExitStack() as stack:
            screen = runpy if condition == "B" else SimpleNamespace(
                run_path=partial(coverage.lw.load_lw_screen, stack=stack))
            stack.enter_context(patch.multiple(
                frozen, PREFIX=f"{PREFIX}_{condition}", SCENES=tuple(plan["evaluation_seeds"]),
                proposed_plan=lambda: (plan, None), runpy=screen))
            stack.enter_context(patch.object(frozen.matched, "choose_queue", new=selector))
            frozen.worker(seed, arm)
        load_arm(plan, seed, arm)


def aggregate(condition):
    plan = registered(condition)
    scenes = plan["evaluation_seeds"]
    rows, subjects, exogenous, receipts = [], {}, {}, {}
    for seed in SEEDS:
        arms = {arm: load_arm(plan, seed, arm) for arm in ARMS}
        subjects[str(seed)] = arms
        original_prefix = coverage.reference(condition)
        original = jsonl(original_prefix.output(f"seed{seed}_original_episodes.jsonl"))
        for arm in ARMS:
            _, receipt = source_paths(condition, seed, arm)
            receipts[receipt.name] = digest(receipt)
        for idx, base in enumerate(original):
            scene = scenes[idx]
            trace = (base["external_trace_sha256"], base["arrival_trace_sha256"], base["metrics"]["generated"])
            if base["evaluation_seed"] != scene or exogenous.setdefault(scene, trace) != trace:
                raise ValueError("Seeds must share the registered exogenous traces")
            row = {"training_seed": seed, "evaluation_seed": scene, "generated": trace[-1],
                   "external_trace_sha256": trace[0], "arrival_trace_sha256": trace[1]}
            for arm, episodes in arms.items():
                result = episodes[idx]
                frozen.verify_pair(base, result)
                row.update({f"{arm}_{key}": result["metrics"][key] for key in (
                    "completed", "expired", "truncated", "completed_task_e2e_delay_s",
                    "total_energy_j", "energy_per_completed_task_j")})
                for key in ("local_to_remote", "remote_to_local", "remote_to_remote"):
                    row[f"{arm}_{key}"] = 0
                for change in result["cpu_queue_changes"]:
                    local = change["uav_id"]
                    before = "local" if change["original_source"] == local else "remote"
                    after = "local" if change["chosen_source"] == local else "remote"
                    row[f"{arm}_{before}_to_{after}"] += 1
                common = [20 * (a["completion_slot"] - b["completion_slot"]) for a, b in
                          zip(arms[BOTH][idx]["tasks"], result["tasks"], strict=True)
                          if a["outcome"] == b["outcome"] == "done"]
                row[f"both_minus_{arm}_common_n"] = len(common)
                row[f"both_minus_{arm}_common_delay_sum_ms"] = sum(common)
            rows.append(row)

    def matrix(key):
        return np.array([row[key] for row in rows]).reshape(len(SEEDS), len(scenes))

    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = plan["bootstrap_draws"]
    scene_ids = rng.integers(len(scenes), size=(draws, len(scenes)))
    seed_ids = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))

    def paired_sum(values):
        return values[seed_ids[:, :, None], scene_ids[:, None, :]].sum(axis=(1, 2))

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    generated = matrix("generated")
    total = generated.sum()
    boot_n = paired_sum(generated)
    contrasts = {}
    for name, terms in CONTRASTS.items():
        delta = sum(multiplier * matrix(f"{arm}_completed") for arm, multiplier in terms.items())
        contrasts[name] = {
            "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / total),
            "paired_interval_95_pp": interval(100 * paired_sum(delta) / boot_n),
            "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "by_seed": {str(seed): int(delta[i].sum()) for i, seed in enumerate(SEEDS)},
        }
    common_delay = {}
    for arm in (LOCAL, MARGIN, NEITHER):
        n, ms = (matrix(f"both_minus_{arm}_common_{key}") for key in ("n", "delay_sum_ms"))
        sampled_n = paired_sum(n)
        valid = sampled_n > 0
        common_delay[f"both_minus_{arm}"] = {
            "common_n": int(n.sum()), "delta_ms": float(ms.sum() / n.sum()) if n.sum() else None,
            "paired_interval_95_ms": interval(paired_sum(ms)[valid] / sampled_n[valid]) if valid.any() else None,
        }
    screen = runpy.run_path(str(frozen.SCREEN))
    pooled = {arm: [row for seed in SEEDS for row in subjects[str(seed)][arm]] for arm in ARMS}
    csv = broad.matched.PAIRED.csv_text(rows)
    report = {
        "status": "PASS", "condition": condition, "training_updates": 0, "exploration": False,
        "new_frozen_episodes": plan["planned_new_episodes"], "reused_frozen_episodes": plan["reused_episodes"],
        "protocol_sha256": digest(output(condition, "protocol.json")), "receipt_sha256": receipts,
        "scenario_csv_sha256": hashlib.sha256(csv.encode()).hexdigest(),
        "pooled": {arm: screen["summarize"](episodes) for arm, episodes in pooled.items()},
        "by_seed": {seed: {arm: screen["summarize"](episodes) for arm, episodes in arms.items()}
                    for seed, arms in subjects.items()},
        "queue_changes": {arm: {direction: int(matrix(f"{arm}_{direction}").sum()) for direction in (
            "local_to_remote", "remote_to_local", "remote_to_remote")} for arm in ARMS},
        "completion_contrasts": contrasts, "common_task_delay": common_delay,
    }
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output(condition, "by_scene.csv"), csv),
                             (output(condition, "summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name=f"{condition} CPU EDF factorial")
    print(f"{condition}: {len(rows)} four-way pairings verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "worker", "aggregate"))
    parser.add_argument("condition", choices=coverage.CONDITIONS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if (args.phase == "worker") != (args.seed is not None):
        parser.error("--seed is required for worker only")
    if args.phase == "register":
        register(args.condition)
    elif args.phase == "worker":
        worker(args.condition, args.seed)
    else:
        aggregate(args.condition)
