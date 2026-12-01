"""Repeat the identical frozen CPU waiting-risk comparison on D-Shared seeds 43 and 44."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import lw_shared_cpu_wait_risk as fixed


PREFIX = "lw_shared_cpu_wait_multiseed_20261127"
ROOT, LOGS, SEEDS = fixed.ROOT, fixed.LOGS, fixed.SEEDS
TRAINING_SEEDS = (43, 44)
ARMS = ("original", *fixed.ARMS)
TASK_IDENTITY = ("task_id", "source_uav", "data_bits", "cpu_cycles", "arrival_slot",
                 "deadline_slot", "deadline_budget_slots")
RUNTIME = LOGS / ".repro/metadata/reference/frozen_runtime/credit_evidence_20261031"
MANIFEST_SHA256 = "8ac157bea13ea4b2afe9e6124ed39385afd4f2c46b85925fb8b88003f5729b37"
read, jsonl, digest = fixed.read, fixed.jsonl, fixed.digest
PAIRED = fixed.PAIRED


def path(name):
    return LOGS / f"{PREFIX}_{name}"


def frozen_reference():
    proof_path = LOGS / f"{fixed.PREFIX}_validation.json"
    proof = read(proof_path)
    base = LOGS / "lw_task_expiry_diagnostic_20261127_baseline_tasks.jsonl"
    arms = {arm: LOGS / f"{fixed.PREFIX}_{arm}_episodes.jsonl" for arm in fixed.ARMS}
    if (proof["status"] != "PASS" or proof["training_updates"] or digest(Path(fixed.__file__)) != proof["evaluation_source_sha256"]
            or digest(base) != proof["baseline_raw_sha256"] or
            any(digest(item) != proof["sha256"][item.name] for item in arms.values())):
        raise ValueError("Previous seed42 evaluation differs from its accepted source")
    return {"original": jsonl(base), **{arm: jsonl(file) for arm, file in arms.items()}}, proof


def archived_b(seed):
    if seed == 43:
        manifest = read(LOGS / ".repro/metadata/audits/model_backup/20261102_MODEL_BACKUP_MANIFEST.json")
        model, = (m for m in manifest["models"] if m["variant"] == "D-Shared" and m["training_seed"] == seed)
        source, = (e for e in model["existing_final_evaluation_evidence"] if e["scene_seeds"][0] == 2026103100)
        path_in = ROOT / source["records_path"]
        sha = source["records_sha256"]
    else:
        folder = LOGS / "credit_evidence/20261104_shared_on44/development/Shared44"
        proof = read(folder / "validation.json")
        path_in = folder / "episodes.jsonl"
        sha, = (value for key, value in proof["artifacts_sha256"].items() if Path(key).name == path_in.name)
    if digest(path_in) != sha:
        raise ValueError("Historical B evaluation file changed")
    row, = (r for r in jsonl(path_in) if r["evaluation_seed"] == 2026103100 and r["method_id"] == "c_feature_credit_qmix")
    manifest = read(path_in.with_name("manifest.json"))
    if (manifest["training_seed"] != seed or manifest["job"]["runtime_manifest_sha256"] != MANIFEST_SHA256
            or manifest["network_updates"] != 0 or manifest["exploration"] is not False):
        raise ValueError("B reference runtime and seed do not match their historical evaluation")
    return row, manifest


def verify_pairs(model, reference, seed, arm, checkpoint_hash, contract):
    if tuple(row["evaluation_seed"] for row in model) != SEEDS:
        raise ValueError(f"Wrong {seed}/{arm} LW scene coverage")
    for row, previous in zip(model, reference, strict=True):
        if (row["training_seed"], row["checkpoint_sha256"], row["risk_arm"]) != (seed, checkpoint_hash, arm):
            raise ValueError("Archived diagnostic arm has a different model identity")
        if row["environment_contract_sha256"] != contract or any(row[key] != previous[key]
            for key in ("external_trace_sha256", "arrival_trace_sha256", "evaluation_seed")):
            raise ValueError(f"Exogenous trace mismatch at {seed}/{arm}/{row['evaluation_seed']}")
        for task, original in zip(row["tasks"], previous["tasks"], strict=True):
            if any(task[k] != original[k] for k in TASK_IDENTITY):
                raise ValueError("Task attributes differ on the matched execution trajectory")


def run_seed(seed):
    reference, seed42_proof = frozen_reference()
    runs = read(LOGS / "experiment_batches.json")["runs"]
    run = runs[f"d_shared_seed{seed}"]
    checkpoint = ROOT / run["checkpoint"]
    manifest = RUNTIME / "manifest.json"
    ref_snapshot = read(ROOT / runs["d_shared_seed42"]["snapshot"])
    snapshot = read(ROOT / run["snapshot"])
    if (run["training_seed"], run["steps"], snapshot["seed"]) != (seed, 40_000, seed) or any(
            value != ref_snapshot[key] for key, value in snapshot.items() if key not in {"seed", "output", "_metadata"}
    ):
        raise ValueError("Training snapshots differ beyond the seed and run output identity")
    if (digest(checkpoint) != run["checkpoint_sha256"] or digest(manifest) != MANIFEST_SHA256
            or any(digest(RUNTIME / key) != sha for key, sha in read(manifest)["files"].items())):
        raise ValueError("D-Shared checkpoint or runtime hash changed")
    samples, sample_digest = fixed.load_samples()
    if sample_digest != seed42_proof["risk_samples_sha256"]:
        raise ValueError("Risk calibration data changed")
    tables = {arm: {scene: fixed.RiskTable(samples, scene, arm == "wait_history") for scene in SEEDS} for arm in fixed.ARMS}
    if any(table.used_scenes != set(SEEDS) - {scene} for group in tables.values() for scene, table in group.items()):
        raise ValueError("A held-out scene has the wrong reference data")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(RUNTIME))
    import torch
    from src.artifacts import atomic_write_text_group
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    if not Path(qmix_runner.__file__).resolve().is_relative_to(RUNTIME):
        raise ValueError("Evaluation escaped the fixed D-Shared runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"]:
        raise ValueError("Seed's evaluation snapshot hash differs")
    b = screen["target_config"](source, "B", SEEDS)
    lw = screen["target_config"](source, "LW", SEEDS)
    contract = screen["identity"](screen["environment_contract"](lw))
    if contract != reference["original"][0]["environment_contract_sha256"]:
        raise ValueError("LW settings changed from the seed42 comparison")
    runner = qmix_runner.QMIXEvaluationRunner(b, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if runner.source_seed != seed or runner.agent.training or any(p.requires_grad for p in runner.agent.parameters()):
        raise ValueError("Seed or frozen status mismatch")
    run_episode = screen["run_episode"]
    outputs = {arm: path(f"seed{seed}_{arm}.jsonl") for arm in ARMS}
    proof_path = path(f"seed{seed}_validation.json")
    if proof_path.exists():
        raise FileExistsError(f"Seed{seed} has an accepted validation file")

    def baseline_lw():
        observed = []

        class Observer(qmix_runner.U2UMECEnvironment):
            def __init__(self, config):
                super().__init__(config)
                observed.append(self)

        rows = []
        with patch.object(qmix_runner, "U2UMECEnvironment", Observer):
            for scene in SEEDS:
                observed.clear()
                row = run_episode(runner, lw, "d_shared_original", "LW", scene, contract)
                env, = observed
                row["tasks"] = [task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())]
                rows.append(row)
                print(f"seed{seed} original LW {scene}: {row['metrics']['completed']}/{row['metrics']['generated']}", flush=True)
        return rows

    results = {}
    prior, original_manifest = archived_b(seed)
    if (original_manifest["job"]["checkpoint_sha256"] != runner.checkpoint_hash
            or original_manifest["agent_state_sha256_before_and_after"] != actor):
        raise ValueError("Loaded actor does not match the original recorded checkpoint/actor identity")
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        b_control = run_episode(runner, b, "d_shared_control", "B", prior["evaluation_seed"],
                                screen["identity"](screen["environment_contract"](b)))
        keys = ("metrics", "action_trace_sha256", "external_trace_sha256", "hidden_trace_sha256")
        if any(b_control[key] != prior[key] for key in keys):
            mismatch = [key for key in keys if b_control[key] != prior[key]]
            raise ValueError(f"seed{seed} did not reproduce the archived B control: {mismatch}")
        print(f"seed{seed} verified the original B action, external, hidden and metric records", flush=True)
        for arm, target in outputs.items():
            if target.exists():
                rows = jsonl(target)
                verify_pairs(rows, reference["original"], seed, arm, run["checkpoint_sha256"], contract)
                print(f"seed{seed} retained existing verified {arm} arm", flush=True)
            else:
                print(f"seed{seed} starting {arm} LW arm", flush=True)
                rows = baseline_lw() if arm == "original" else fixed.evaluate_arm(
                    runner, lw, contract, results["original"], qmix_runner, run_episode, tables[arm], arm)
                for row in rows:
                    row.update(training_seed=seed, checkpoint_sha256=run["checkpoint_sha256"], risk_arm=arm)
                verify_pairs(rows, reference["original"], seed, arm, run["checkpoint_sha256"], contract)
                payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
                atomic_write_text_group(((target, payload),), group_name=f"D-Shared seed{seed} {arm} evaluation")
            results[arm] = rows
    if digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor or runner.agent.training:
        raise ValueError("D-Shared state changed during its frozen evaluation")
    summary = {arm: screen["summarize"](rows) for arm, rows in results.items()}
    proof = {"status": "PASS", "training_seed": seed, "training_steps_in_checkpoint": 40000,
             "training_updates": 0, "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": actor,
             "runtime_manifest_sha256": MANIFEST_SHA256,
             "source_config_hash": source.config_hash, "fixed_rule_sha256": seed42_proof["evaluation_source_sha256"],
             "risk_samples_sha256": sample_digest, "b_control_reproduced": prior["evaluation_seed"],
             "lw_evaluation_seeds": SEEDS, "lw_comparison_episodes": 30, "lw_control_replays": 2,
             "outcomes": summary, "artifacts_sha256": {item.name: digest(item) for item in outputs.values()}}
    atomic_write_text_group(((proof_path, json.dumps(proof, indent=2, allow_nan=False) + "\n"),),
                            group_name=f"D-Shared seed{seed} evaluation validation")
    print(f"seed{seed} accepted counts: " + ", ".join(f"{arm}={stats['completed']}" for arm, stats in summary.items()), flush=True)


def paired_latency(baseline, compared):
    deltas = [(y["completion_slot"] - x["completion_slot"]) * 20
              for b, a in zip(baseline, compared, strict=True)
              for x, y in zip(b["tasks"], a["tasks"], strict=True)
              if x["outcome"] == y["outcome"] == "done"]
    return {"both_completed": len(deltas), "mean_delta_ms": float(np.mean(deltas)) if deltas else None}


def summarize_comparison(groups):
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    scenario_counts = np.array([r["metrics"]["generated"] for r in groups[42]["original"]])
    specs = (("physical_vs_original", "original", "physical"), ("history_vs_original", "original", "wait_history"),
             ("history_vs_physical", "physical", "wait_history"))
    summaries, scene_rows, compact = {}, [], {}
    for seed, condition in groups.items():
        summaries[str(seed)] = {"arms": {arm: screen["summarize"](rows) for arm, rows in condition.items()}}
        for name, baseline, compared in specs:
            pairs, scenes = PAIRED.pair_results(condition[baseline], condition[compared])
            summary = PAIRED.statistics(scenes, pairs)
            summaries[str(seed)][name] = {**summary, **paired_latency(condition[baseline], condition[compared])}
            compact.setdefault(name, []).append([row["completed_delta"] for row in scenes])
        for rows in zip(*(condition[arm] for arm in ARMS), strict=True):
            scene_rows.append({"training_seed": seed, "evaluation_seed": rows[0]["evaluation_seed"],
                               "generated": rows[0]["metrics"]["generated"],
                               **{f"{arm}_{metric}": row["metrics"][metric] for arm, row in zip(ARMS, rows, strict=True)
                                  for metric in ("completed", "expired", "truncated", "completed_task_e2e_delay_s",
                                                 "energy_per_completed_task_j")}})
    rng = np.random.default_rng(PAIRED.BOOTSTRAP_SEED)
    scenario_draws = rng.integers(len(SEEDS), size=(PAIRED.BOOTSTRAP_SAMPLES, len(SEEDS)))
    seed_draws = rng.integers(len(groups), size=(PAIRED.BOOTSTRAP_SAMPLES, len(groups)))
    joint = {}
    for name, data in compact.items():
        delta = np.array(data)
        scene_samples = delta.sum(axis=0)[scenario_draws].sum(axis=1)
        seed_and_scene_samples = delta[seed_draws[:, :, None], scenario_draws[:, None, :]].sum(axis=(1, 2))
        n = scenario_counts[scenario_draws].sum(axis=1) * len(groups)
        joint[name] = {
            "pooled_completed_delta": int(delta.sum()),
            "mean_training_seed_delta_pp": float(delta.sum() * 100 / (scenario_counts.sum() * len(groups))),
            "scene_resample_interval_95_pp": np.quantile(100 * scene_samples / n, [0.025, 0.975]).tolist(),
            "seed_and_scene_resample_interval_95_pp": np.quantile(100 * seed_and_scene_samples / n, [0.025, 0.975]).tolist(),
            "training_seed_win_tie_loss": [int((delta.sum(axis=1) > 0).sum()), int((delta.sum(axis=1) == 0).sum()),
                                           int((delta.sum(axis=1) < 0).sum())],
        }
    return summaries, scene_rows, joint


def aggregate():
    reference, seed42_proof = frozen_reference()
    groups = {42: reference}
    receipts = {}
    for seed in TRAINING_SEEDS:
        proof_path = path(f"seed{seed}_validation.json")
        proof = read(proof_path)
        outputs = {arm: path(f"seed{seed}_{arm}.jsonl") for arm in ARMS}
        if ((proof["status"], proof["training_seed"], proof["training_updates"]) != ("PASS", seed, 0)
                or proof["fixed_rule_sha256"] != seed42_proof["evaluation_source_sha256"]
                or proof["risk_samples_sha256"] != seed42_proof["risk_samples_sha256"]
                or any(digest(item) != proof["artifacts_sha256"][item.name] for item in outputs.values())):
            raise ValueError("Frozen output differs from its validated seed receipt")
        groups[seed] = {arm: jsonl(item) for arm, item in outputs.items()}
        receipts[proof_path.name] = digest(proof_path)
    details, scenes, pooled = summarize_comparison(groups)
    data = PAIRED.csv_text(scenes)
    proof = {"status": "PASS", "training_seeds": list(groups), "evaluation_seeds": SEEDS,
             "new_lw_comparison_episodes": 60, "reused_seed42_episodes": 30, "training_updates": 0,
             "new_b_checks": 2, "new_lw_control_checks": 4,
             "same_ten_development_scenarios_per_seed": True, "risk_calibration_source_seed": 42,
             "risk_samples_sha256": seed42_proof["risk_samples_sha256"], "by_training_seed": details,
             "pooled_contrasts": pooled, "source_receipt_sha256": receipts,
             "scenario_csv_sha256": hashlib.sha256(data.encode()).hexdigest()}
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((path("by_scene.csv"), data),
                             (path("summary.json"), json.dumps(proof, indent=2, allow_nan=False) + "\n")),
                            group_name="D-Shared multiseed CPU risk summary")
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=TRAINING_SEEDS, type=int)
    args = parser.parse_args()
    if args.seed:
        run_seed(args.seed)
    else:
        aggregate()
