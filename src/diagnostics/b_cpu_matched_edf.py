"""Rank the service-benefit rule's eligible CPU alternatives by deadline."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import b_cpu_queue_rules as baseline


FIXED = baseline.matched.FIXED
ROOT, LOGS = baseline.ROOT, baseline.LOGS
SCENES, SEEDS, MODELS = baseline.SCENES, baseline.SEEDS, baseline.MODELS
read, jsonl, digest = baseline.read, baseline.jsonl, baseline.digest
PREFIX = "b_cpu_matched_edf_20261127"
RULE = "matched_edf"
ARMS = ("original", RULE, "physical")


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def choose_queue(proposal, mask, scores, support, delta_t, task_ids, table):
    original, local = proposal.cpu_queue, mask.uav_id
    if original == mask.cpu_idle_action or not mask.cpu_queue_mask[mask.cpu_queue_domain.index(local)]:
        return proposal, None
    atoms = FIXED.best_atoms(mask, scores, support)
    if original not in atoms or atoms[original][1] != proposal.cpu_frequency:
        raise ValueError("Native CPU action must use the queue's highest-scored legal frequency")
    alternatives = [source for source in atoms if (source == local) != (original == local)]
    if not alternatives:
        return proposal, None

    def context(source):
        qi = mask.cpu_queue_domain.index(source) - 1
        cycles, deadline, fmax = mask.cpu_deadline_context[qi]
        peak_cycles = fmax * delta_t
        margin = deadline - math.ceil(cycles / peak_cycles)
        role = "local" if source == local else "remote"
        # The fixed physical table does not use waiting history.
        benefit = table.benefit(role, cycles, deadline, peak_cycles, atoms[source][1], 0)
        return deadline, margin, benefit

    deadline, _, original_benefit = context(original)
    if original_benefit is None:
        return proposal, "unseen_original_stratum"
    order = (deadline, int(task_ids[original]), original)
    candidates = []
    for source in alternatives:
        deadline, margin, benefit = context(source)
        if benefit is not None and 0 <= margin <= FIXED.MAX_CANDIDATE_MARGIN:
            candidates.append((deadline, int(task_ids[source]), source))
    if not candidates:
        return proposal, "no_eligible_alternative_in_window"
    favored = min(candidates)
    if favored >= order:
        return proposal, "original_precedes_eligible_alternatives"
    _, task_id, selected = favored
    actual = replace(proposal, cpu_queue=selected, cpu_frequency=atoms[selected][1])
    if not mask.is_legal(actual):
        raise ValueError("Matched EDF selected an illegal CPU action")
    return actual, {"uav_id": local, "original_source": original, "chosen_source": selected,
                    "original_task_id": order[1], "chosen_task_id": task_id,
                    "old_deadline_slots": order[0], "new_deadline_slots": favored[0],
                    "chosen_frequency": actual.cpu_frequency}


def plan_and_table():
    samples, sample_sha = FIXED.load_samples()
    reference_scenes = sorted({row["evaluation_seed"] for row in samples})
    if set(reference_scenes).intersection(SCENES):
        raise ValueError("Calibration and B evaluation scenes must be disjoint")
    eligibility_source = digest(Path(FIXED.__file__))
    historical = {}
    for model in MODELS:
        for seed in SEEDS:
            _, _, _, proof = baseline.references(model, seed)
            if (proof["risk_samples_sha256"], proof["fixed_rule_sha256"]) != (sample_sha, eligibility_source):
                raise ValueError("Calibration or eligibility source differs from the physical-rule reference")
            historical[f"{model}_seed{seed}"] = proof["treatment_raw_sha256"]
    plan = {
        "scene_scope": "registered B development only",
        "evaluation_seeds": list(SCENES), "training_seeds": list(SEEDS), "models": list(MODELS),
        "training_steps": 40_000, "training_updates": 0, "exploration": False,
        "fixed_rule_sha256": eligibility_source, "risk_samples_sha256": sample_sha,
        "reference_LW_scene_seeds": reference_scenes, "physical_reference_sha256": historical,
        "diagnostic_sha256": digest(Path(__file__)),
        "frozen_worker_sha256": digest(Path(baseline.__file__)),
        "archive_worker_sha256": digest(Path(baseline.shared.__file__)),
        "environment_screen_sha256": digest(ROOT / "src/evaluation/cfc_qmix_complexity.py"),
        "peak_margin_window_slots": [0, FIXED.MAX_CANDIDATE_MARGIN],
        "gate": "Keep native idle and compare local against remote heads across legal actions. "
                "Require calibrated estimates for the original and alternatives and the fixed "
                "peak-margin window for alternatives.",
        "ranking": "EDF compares the native head and eligible alternatives by deadline, task ID, and source. "
                   "The physical control ranks by estimated gain. "
                   "Both use each queue's native highest-scored legal frequency.",
        "primary_contrast": "physical-minus-matched-EDF completion rate on D-Shared",
        "secondary_contrasts": "Same comparison on original D, matched EDF minus original on both, "
                               "completed-task delay and energy per completion.",
    }
    return plan, FIXED.RiskTable(samples, None, False)


def checked_plan():
    plan, table = plan_and_table()
    if read(output("protocol.json")) != plan:
        raise ValueError("The predeclared experiment scope or source checksums changed")
    return plan, table


def worker(model, seed):
    plan, table = checked_plan()

    def rank(rule, proposal, mask, scores, support, delta_t, task_ids):
        if rule != RULE:
            raise ValueError("Unexpected treatment")
        return choose_queue(proposal, mask, scores, support, delta_t, task_ids, table)

    print(f"{model} seed{seed}: matched EDF uses the pinned B protocol", flush=True)
    with patch.multiple(baseline, PREFIX=PREFIX, RULES=(RULE,), choose_queue=rank):
        baseline.worker(model, seed)
    if read(output("protocol.json")) != plan or digest(Path(__file__)) != plan["diagnostic_sha256"]:
        raise ValueError("The protocol or diagnostic changed during execution")


def aggregate():
    plan, _ = checked_plan()
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    paired = baseline.matched.PAIRED
    rng = np.random.default_rng(paired.BOOTSTRAP_SEED)
    draws = paired.BOOTSTRAP_SAMPLES
    scenes = rng.integers(len(SCENES), size=(draws, len(SCENES)))
    seeds = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))

    results, receipts, csv_rows = {}, {}, []
    for model in MODELS:
        grouped, alterations = {}, {}
        for seed in SEEDS:
            original, physical, archived, _ = baseline.references(model, seed)
            name = f"{model}_seed{seed}"
            receipt = output(f"{name}_validation.json")
            raw = output(f"{name}_episodes.jsonl")
            proof = read(receipt)
            if ((proof["status"], proof["model"], proof["training_seed"], proof["training_steps"],
                 proof["training_updates"], proof["exploration"]) != ("PASS", model, seed, 40_000, 0, False)
                    or proof["checkpoint_sha256"] != archived["job"]["checkpoint_sha256"]
                    or proof["source_sha256"] != plan["frozen_worker_sha256"]
                    or proof["physical_raw_sha256"] != plan["physical_reference_sha256"][name]
                    or proof["raw_sha256"] != digest(raw)):
                raise ValueError(f"Unverified receipt for {name}")
            ranked = jsonl(raw)
            if tuple((row["rule"], row["evaluation_seed"]) for row in ranked) != tuple(
                    (RULE, scene) for scene in SCENES):
                raise ValueError(f"Unexpected rules or seed order for {name}")
            for row, control, new_rule in zip(ranked, original, physical, strict=True):
                baseline.verify_scene(row, control, new_rule)
                report_row = {"model": model, "training_seed": seed, "evaluation_seed": row["evaluation_seed"],
                              "generated": row["metrics"]["generated"],
                              "external_trace_sha256": row["external_trace_sha256"]}
                for arm, episode in zip(ARMS, (control, row, new_rule), strict=True):
                    report_row.update({f"{arm}_{metric}": episode["metrics"][metric] for metric in baseline.METRICS})
                    report_row[f"{arm}_cpu_queue_changes"] = len(episode.get("cpu_priority_events", ()))
                csv_rows.append(report_row)
            grouped[seed] = dict(zip(ARMS, (original, ranked, physical), strict=True))
            alterations[str(seed)] = {arm: sum(len(row.get("cpu_priority_events", ())) for row in episodes)
                                      for arm, episodes in grouped[seed].items()}
            receipts[receipt.name] = digest(receipt)

        def counts(arm, metric):
            return np.array([[row["metrics"][metric] for row in grouped[seed][arm]] for seed in SEEDS])

        n = counts("original", "generated")
        sample_n = n[seeds[:, :, None], scenes[:, None, :]].sum(axis=(1, 2))
        contrasts = {}
        for a, b in ((RULE, "original"), ("physical", RULE), ("physical", "original")):
            delta = counts(a, "completed") - counts(b, "completed")
            sampled = delta[seeds[:, :, None], scenes[:, None, :]].sum(axis=(1, 2))
            contrasts[f"{a}_minus_{b}"] = {
                "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / n.sum()),
                "interval_95_pp": np.quantile(100 * sampled / sample_n, [0.025, 0.975]).tolist(),
                "by_seed_completed_delta": dict(zip(map(str, SEEDS), delta.sum(axis=1).tolist(), strict=True)),
                "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            }
        results[model] = {
            "by_seed": {str(seed): {arm: screen["summarize"](rows) for arm, rows in group.items()}
                        for seed, group in grouped.items()},
            "pooled": {arm: screen["summarize"]([row for seed in SEEDS for row in grouped[seed][arm]])
                       for arm in ARMS},
            "cpu_queue_changes_by_seed": alterations, "contrasts": contrasts,
        }

    csv_text = paired.csv_text(csv_rows)
    summary = {"status": "PASS", "protocol_sha256": digest(output("protocol.json")),
               "training_updates": 0, "new_frozen_episodes": len(csv_rows),
               "reused_frozen_episodes": 2 * len(csv_rows),
               "bootstrap_seed": paired.BOOTSTRAP_SEED, "bootstrap_draws": draws,
               "receipt_sha256": receipts, "scenario_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
               "models": results}
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output("by_scene.csv"), csv_text),
                             (output("summary.json"), json.dumps(summary, indent=2, allow_nan=False) + "\n")),
                            group_name="B matched EDF comparison")
    print(f"Verified {len(csv_rows)} paired model, training seed and scene combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    if (args.model is None) != (args.seed is None) or (args.register and args.model is not None):
        parser.error("Use --register, --model and --seed, or no flags to aggregate")
    if args.register:
        plan, _ = plan_and_table()
        with output("protocol.json").open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        print("Registered the matched EDF eligibility and references", flush=True)
    elif args.model is None:
        aggregate()
    else:
        worker(args.model, args.seed)
