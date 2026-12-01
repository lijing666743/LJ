"""Transfer the fixed LW physical CPU ranking to the archived B development scenarios."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import lw_shared_cpu_wait_multiseed as replication


PREFIX = "b_shared_cpu_physical_transfer_20261127"
ROOT, LOGS = replication.ROOT, replication.LOGS
FIXED = replication.fixed
PAIRED = replication.PAIRED
read, jsonl, digest = replication.read, replication.jsonl, replication.digest
SCENES = tuple(range(2026103100, 2026103120))
TRAINING_SEEDS = (42, 43, 44)
ARCHIVES = {
    42: "credit_evidence/20261031/independent_validation/responsibility42",
    43: "credit_evidence/20261031/final_validation/responsibility43",
    44: "credit_evidence/20261104_shared_on44/development/Shared44",
}


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def baseline(seed):
    directory = LOGS / ARCHIVES[seed]
    metrics = directory / "episodes.jsonl"
    manifest = directory / "manifest.json"
    if seed in (42, 43):
        audit = read(LOGS / ".repro/metadata/audits/development_bridge/20261104/evaluation_crosscheck.json")
        entry = audit["receipt_hashes"][f"Shared{seed}"]
        expected = entry["record_sha256"]
        if digest(directory / "validation.json") != entry["receipt_sha256"]:
            raise ValueError("Archived B reference validation changed")
    else:
        audit = read(LOGS / "baselines_shared_vs_d_3seeds_validation.json")
        expected, = (value for key, value in audit["sources_sha256"].items()
                     if Path(key).parent.name == "Shared44" and Path(key).name == "episodes.jsonl")
    if digest(metrics) != expected:
        raise ValueError("Archived B control differs from its registered hash")
    original = jsonl(metrics)
    meta = read(manifest)
    if (tuple(r["evaluation_seed"] for r in original) != SCENES or meta["training_seed"] != seed
            or meta["network_updates"] or meta["exploration"] is not False):
        raise ValueError("B reference scenario or training identity changed")
    return original, meta, expected


def replay_treatments(runner, run_episode, config, contract, references, feasibility, observed):
    """Reuse the B receipts' external hashes, which include task arrivals."""
    native = runner.agent.actions
    events, outcomes = [], []
    counts = Counter()
    slot = 0

    def actions(batch, hidden, contracts):
        nonlocal slot
        proposal = native(batch, hidden, contracts)
        scores = proposal.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = proposal.credit_values["cpu_support"][0, 0].tolist()
        result = []
        for current, mask, q, allowed in zip(proposal.proposals[0][0], contracts[0][0], scores, support, strict=True):
            changed, event = PAIRED.prioritize(current, mask, q, allowed, config.environment.slot_duration_s, feasibility)
            result.append(changed)
            if isinstance(event, dict):
                events.append({"slot": slot, **event})
                counts["changed"] += 1
            elif event is not None:
                counts[event] += 1
        slot += 1
        return replace(proposal, proposals=((tuple(result),),))

    with patch.object(runner.agent, "actions", new=actions):
        for seed, original in zip(SCENES, references, strict=True):
            observed.clear()
            events.clear()
            counts.clear()
            slot = 0
            row = run_episode(runner, config, "d_shared_physical_cpu_risk_B", "B", seed, contract)
            env, = observed
            row["tasks"] = env.terminal_tasks()
            if (slot != 500 or row["external_trace_sha256"] != original["external_trace_sha256"]
                    or row["metrics"]["generated"] != original["metrics"]["generated"]
                    or (row["action_trace_sha256"] != original["action_trace_sha256"]) != bool(events)):
                raise ValueError(f"B scene or changed action verification failed at {seed}")
            status = Counter(t["outcome"] for t in row["tasks"])
            if any(status[tag] != row["metrics"][metric] for tag, metric in (
                    ("done", "completed"), ("expired", "expired"), ("truncated", "truncated"))):
                raise ValueError("Recorded B task outcomes do not reconcile")
            row["cpu_priority_events"] = list(events)
            row["cpu_priority_counts"] = dict(counts)
            outcomes.append(row)
            print(f"B scene {seed}: {row['metrics']['completed']}/{row['metrics']['generated']} on time, "
                  f"original {original['metrics']['completed']}, changed {len(events)} CPU choices", flush=True)
    return outcomes


def run_seed(seed):
    original, archived, original_sha = baseline(seed)
    run = read(LOGS / "experiment_batches.json")["runs"][f"d_shared_seed{seed}"]
    checkpoint = ROOT / run["checkpoint"]
    runtime = LOGS / ".repro/metadata/reference/frozen_runtime" / Path(archived["job"]["runtime"]).name
    manifest = runtime / "manifest.json"
    lw_proof = read(LOGS / f"{FIXED.PREFIX}_validation.json")
    if ((run["training_seed"], run["steps"]) != (seed, 40_000)
            or run["checkpoint_sha256"] != archived["job"]["checkpoint_sha256"]
            or digest(checkpoint) != run["checkpoint_sha256"]
            or digest(manifest) != archived["job"]["runtime_manifest_sha256"]
            or any(digest(runtime / key) != value for key, value in read(manifest)["files"].items())
            or digest(Path(FIXED.__file__)) != lw_proof["evaluation_source_sha256"]):
        raise ValueError("Historical checkpoint, source runtime or fixed CPU rule changed")
    samples, sample_digest = FIXED.load_samples()
    reference_scenes = {row["evaluation_seed"] for row in samples}
    if sample_digest != lw_proof["risk_samples_sha256"] or reference_scenes != set(FIXED.SEEDS) or reference_scenes.intersection(SCENES):
        raise ValueError("B and LW calibration evidence must have disjoint scene identities")
    table = FIXED.RiskTable(samples, None, False)
    tables = {scene: table for scene in SCENES}
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    episodes, validation = (output(f"seed{seed}_{suffix}") for suffix in ("episodes.jsonl", "validation.json"))
    require_artifact_targets_absent((episodes, validation), group_name="D-Shared CPU physical B transfer")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Evaluation escaped the archived checkpoint runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != archived["source_training_config_hash"] or source.config_hash != run["config_hash"]:
        raise ValueError("D-Shared training snapshot changed")
    config = screen["target_config"](source, "B", SCENES)
    contract = screen["identity"](screen["environment_contract"](config))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (actor != archived["agent_state_sha256_before_and_after"] or runner.agent.training
            or runner.source_seed != seed or any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("Frozen actor differs from the original B receipt")
    print(f"seed{seed}: verified the archived B actor and 20 original B episodes, starting physical rule transfer", flush=True)
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
          patch.object(PAIRED, "evaluate", new=replay_treatments)):
        treated = FIXED.evaluate_arm(runner, config, contract, original, qmix_runner,
                                     screen["run_episode"], tables, "physical")
    if (digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor
            or runner.agent.training):
        raise ValueError("Frozen B checkpoint or actor changed")
    for row in treated:
        row["model"] = "d_shared_cpu_risk_physical_B_transfer"
        row["evaluation_run_id"] += "__B_transfer"
    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in treated)
    receipt = {"status": "PASS", "training_seed": seed, "checkpoint_sha256": run["checkpoint_sha256"],
               "source_config_hash": source.config_hash, "actor_sha256": actor, "training_updates": 0,
               "evaluation_source_sha256": digest(Path(__file__)), "fixed_rule_sha256": lw_proof["evaluation_source_sha256"],
               "reference_LW_scene_seeds": sorted(reference_scenes), "risk_calibration_training_seed": 42,
               "risk_samples_sha256": sample_digest, "evaluation_seeds": SCENES, "original_raw_sha256": original_sha,
               "treatment_raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "new_treatment_episodes": len(treated),
               "reused_original_episodes": len(original), "original": screen["summarize"](original),
               "physical": screen["summarize"](treated),
               "cpu_queue_changes": sum(len(row["cpu_priority_events"]) for row in treated)}
    atomic_write_text_group(((episodes, raw), (validation, json.dumps(receipt, indent=2, allow_nan=False) + "\n")),
                            group_name=f"D-Shared seed{seed} physical B transfer")
    print(f"seed{seed} completed counts: {receipt['original']['completed']} -> {receipt['physical']['completed']}", flush=True)


def paired_summary(groups, baseline_d):
    rng = np.random.default_rng(PAIRED.BOOTSTRAP_SEED)
    draws = rng.integers(len(SCENES), size=(PAIRED.BOOTSTRAP_SAMPLES, len(SCENES)))
    seed_draws = rng.integers(len(TRAINING_SEEDS), size=(PAIRED.BOOTSTRAP_SAMPLES, len(TRAINING_SEEDS)))
    summaries, all_deltas, by_scene = {}, [], []
    sample_count = None
    for seed, (before, after, receipt) in groups.items():
        deltas, totals = [], []
        for left, right in zip(before, after, strict=True):
            if ((left["evaluation_seed"], left["external_trace_sha256"]) !=
                    (right["evaluation_seed"], right["external_trace_sha256"])):
                raise ValueError("B comparison scenes and exogenous trajectories differ")
            a, b = left["metrics"], right["metrics"]
            counts = (a["generated"], b["generated"])
            if counts[0] != counts[1]:
                raise ValueError("B comparison has different generated task counts")
            deltas.append(b["completed"] - a["completed"])
            totals.append(a["generated"])
            by_scene.append({"training_seed": seed, "evaluation_seed": left["evaluation_seed"],
                             "generated": a["generated"], "original_completed": a["completed"],
                             "physical_completed": b["completed"], "completed_delta": deltas[-1],
                             **{f"{arm}_{metric}": group[metric] for arm, group in (("original", a), ("physical", b))
                                for metric in ("expired", "truncated", "completed_task_e2e_delay_s", "energy_per_completed_task_j")}})
        d, n = np.array(deltas), np.array(totals)
        if sample_count is None:
            sample_count = n
        if not np.array_equal(sample_count, n):
            raise ValueError("B scenario generated counts differ across training seeds")
        all_deltas.append(d)
        summaries[str(seed)] = {key: receipt[key] for key in ("original", "physical", "cpu_queue_changes")}
        summaries[str(seed)].update(
            completed_delta=int(d.sum()), completion_rate_delta_pp=float(100*d.sum()/n.sum()),
            paired_interval_95_pp=np.quantile(100*d[draws].sum(axis=1)/n[draws].sum(axis=1), [0.025, 0.975]).tolist(),
            scene_win_tie_loss=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
            original_dual_reference_completed=baseline_d[seed],
            physical_minus_unchanged_dual_completed=receipt["physical"]["completed"] - baseline_d[seed],
        )
    delta = np.array(all_deltas)
    paired = 100*delta[seed_draws[:,:,None], draws[:,None,:]].sum(axis=(1,2))/(len(TRAINING_SEEDS)*sample_count[draws].sum(axis=1))
    aggregate = {"completed_delta": int(delta.sum()),
                 "mean_training_seed_completion_rate_delta_pp": float(100*delta.sum()/(len(TRAINING_SEEDS)*sample_count.sum())),
                 "seed_and_scene_resample_interval_95_pp": np.quantile(paired,[0.025,0.975]).tolist()}
    return summaries, by_scene, aggregate


def aggregate():
    groups, artifacts = {}, {}
    for seed in TRAINING_SEEDS:
        original, _, expected = baseline(seed)
        episodes, receipt = (output(f"seed{seed}_{suffix}") for suffix in ("episodes.jsonl", "validation.json"))
        source = read(receipt)
        if ((source["status"], source["training_seed"], source["training_updates"]) != ("PASS", seed, 0)
                or digest(Path(__file__)) != source["evaluation_source_sha256"] or expected != source["original_raw_sha256"]
                or digest(episodes) != source["treatment_raw_sha256"]):
            raise ValueError("Completed B transfer does not match its frozen receipt")
        groups[seed] = original, jsonl(episodes), source
        artifacts[receipt.name] = digest(receipt)
    context = read(LOGS / "baselines_shared_vs_d_3seeds_validation.json")
    baseline_d = {r["training_seed"]: r["completed"] for r in context["model_summary"] if r["policy"] in {"D42", "D43", "D44"}}
    summaries, scene_rows, contrast = paired_summary(groups, baseline_d)
    data = PAIRED.csv_text(scene_rows)
    receipt = {"status": "PASS", "training_seeds": TRAINING_SEEDS, "B_evaluation_seeds": SCENES,
               "new_frozen_episodes": 60, "reused_original_episodes": 60, "training_updates": 0,
               "calibration_source": "all ten disjoint LW development scenes from the prior seed42 reference",
               "per_training_seed": summaries, "aggregate_contrast": contrast,
               "receipt_sha256": artifacts, "scenario_csv_sha256": hashlib.sha256(data.encode()).hexdigest()}
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output("by_scene.csv"), data),
                             (output("summary.json"), json.dumps(receipt, indent=2, allow_nan=False) + "\n")),
                            group_name="D-Shared B transfer summary")
    print(json.dumps(contrast, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=TRAINING_SEEDS, type=int)
    args = parser.parse_args()
    if args.seed:
        run_seed(args.seed)
    else:
        aggregate()
