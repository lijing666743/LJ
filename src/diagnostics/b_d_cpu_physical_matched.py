"""Apply the identical physical CPU rule to original dual-path D on B."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import b_shared_cpu_physical_transfer as shared


PREFIX = "b_d_cpu_physical_matched_20261127"
ROOT, LOGS, SCENES, TRAINING_SEEDS = shared.ROOT, shared.LOGS, shared.SCENES, shared.TRAINING_SEEDS
FIXED, PAIRED = shared.FIXED, shared.PAIRED
read, jsonl, digest = shared.read, shared.jsonl, shared.digest
RUNTIME = LOGS / ".repro/metadata/reference/frozen_runtime/cd40k_20261023"
RUNTIME_SHA256 = "fb88406a143f4ffda8ea751b7ea4c470b7adf0bb5ff2107a0cce14cba715463a"
TASK_FIELDS = ("task_id", "source_uav", "data_bits", "cpu_cycles", "arrival_slot", "deadline_slot",
               "deadline_budget_slots")
ARM_NAMES = ("d_original", "d_physical", "shared_original", "shared_physical")


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def original_d(seed):
    folder = LOGS / "development_bridge/20261104/development" / f"D{seed}"
    audit = read(LOGS / ".repro/metadata/audits/development_bridge/20261104/evaluation_crosscheck.json")
    expected = audit["receipt_hashes"][f"D{seed}"]
    archive = folder / "episodes.jsonl"
    if (digest(archive) != expected["record_sha256"]
            or digest(folder / "validation.json") != expected["receipt_sha256"]):
        raise ValueError("Archived original D validation or evaluation changed")
    manifest = read(folder / "manifest.json")
    episodes = jsonl(archive)
    if (manifest["training_seed"] != seed or manifest["network_updates"] or manifest["exploration"] is not False
            or manifest["job"]["runtime_manifest_sha256"] != RUNTIME_SHA256
            or tuple(row["evaluation_seed"] for row in episodes) != SCENES):
        raise ValueError("Archived original D evaluation has a different seed, runtime or scenario set")
    return episodes, manifest, expected["record_sha256"]


def shared_arm(seed):
    data = shared.output(f"seed{seed}_episodes.jsonl")
    val_path = shared.output(f"seed{seed}_validation.json")
    overall = read(shared.output("summary.json"))
    val = read(val_path)
    if (overall["status"] != "PASS" or digest(val_path) != overall["receipt_sha256"][val_path.name]
            or (val["status"], val["training_seed"], val["training_updates"]) != ("PASS", seed, 0)
            or digest(data) != val["treatment_raw_sha256"]):
        raise ValueError("D-Shared matched rule receipt or outcomes changed")
    return jsonl(data), val


def worker(seed):
    original, manifest, original_hash = original_d(seed)
    _, shared_proof = shared_arm(seed)
    run = read(LOGS / "experiment_batches.json")["runs"][f"d_seed{seed}"]
    checkpoint = ROOT / run["checkpoint"]
    runtime_manifest = RUNTIME / "manifest.json"
    if ((run["training_seed"], run["steps"]) != (seed, 40_000)
            or run["checkpoint_sha256"] != manifest["job"]["checkpoint_sha256"]
            or digest(checkpoint) != run["checkpoint_sha256"]
            or digest(runtime_manifest) != RUNTIME_SHA256
            or any(digest(RUNTIME / key) != value for key, value in read(runtime_manifest)["files"].items())
            or digest(Path(FIXED.__file__)) != shared_proof["fixed_rule_sha256"]
            or digest(Path(shared.__file__)) != shared_proof["evaluation_source_sha256"]):
        raise ValueError("Original D checkpoint, source runtime or matched rule differs from its registration")
    samples, sample_hash = FIXED.load_samples()
    lw = {r["evaluation_seed"] for r in samples}
    if (sample_hash != shared_proof["risk_samples_sha256"] or lw != set(shared_proof["reference_LW_scene_seeds"])
            or lw.intersection(SCENES)):
        raise ValueError("D and D-Shared must use the identical disjoint LW calibration")
    table = FIXED.RiskTable(samples, None, False)
    tables = {scene: table for scene in SCENES}
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(RUNTIME))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    episodes, validation = (output(f"seed{seed}_{name}") for name in ("episodes.jsonl", "validation.json"))
    require_artifact_targets_absent((episodes, validation), group_name="B original D matched CPU rule")
    if not Path(qmix_runner.__file__).resolve().is_relative_to(RUNTIME):
        raise ValueError("Original D runtime was not used")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != manifest["source_training_config_hash"]:
        raise ValueError("Original D configuration changed")
    config = screen["target_config"](source, "B", SCENES)
    contract = screen["identity"](screen["environment_contract"](config))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != seed or not source.training.mappo.route_private_backbone or runner.agent.training
            or any(p.requires_grad for p in runner.agent.parameters())
            or actor != manifest["agent_state_sha256_before_and_after"]):
        raise ValueError("Frozen original D actor or architecture mismatch")
    print(f"seed{seed}: verified original D actor and exact D-Shared CPU rule and calibration", flush=True)
    with (patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
          patch.object(PAIRED, "evaluate", new=shared.replay_treatments)):
        treatment = FIXED.evaluate_arm(runner, config, contract, original, qmix_runner,
                                       screen["run_episode"], tables, "physical")
    if digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor or runner.agent.training:
        raise ValueError("Frozen weights changed during original D evaluation")
    for row in treatment:
        row["model"] = "original_d_cpu_risk_physical_B"
        row["evaluation_run_id"] += "__original_D_B"
    raw = "".join(json.dumps(r, allow_nan=False) + "\n" for r in treatment)
    proof = {
        "status": "PASS", "training_seed": seed, "training_steps": 40_000, "training_updates": 0,
        "checkpoint_sha256": run["checkpoint_sha256"], "source_config_hash": source.config_hash,
        "actor_sha256": actor, "evaluation_source_sha256": digest(Path(__file__)),
        "fixed_rule_sha256": shared_proof["fixed_rule_sha256"], "risk_samples_sha256": sample_hash,
        "baseline_raw_sha256": original_hash, "treatment_raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "evaluation_seeds": SCENES, "new_frozen_episodes": len(treatment), "reused_original_episodes": len(original),
        "original": screen["summarize"](original), "physical": screen["summarize"](treatment),
        "cpu_queue_changes": sum(len(r["cpu_priority_events"]) for r in treatment),
    }
    atomic_write_text_group(((episodes, raw), (validation, json.dumps(proof, indent=2, allow_nan=False) + "\n")),
                            group_name=f"Original D seed{seed} B matched CPU rule")
    print(f"seed{seed} original D completed {proof['original']['completed']} -> {proof['physical']['completed']}", flush=True)


def summarize(groups):
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    rng = np.random.default_rng(PAIRED.BOOTSTRAP_SEED)
    scene_draws = rng.integers(len(SCENES), size=(PAIRED.BOOTSTRAP_SAMPLES, len(SCENES)))
    seed_draws = rng.integers(len(TRAINING_SEEDS), size=(PAIRED.BOOTSTRAP_SAMPLES, len(TRAINING_SEEDS)))
    per_seed, all_deltas, scene_rows = {}, {}, []
    task_counts = None
    for seed, arms in groups.items():
        labels = ["evaluation_seed","external_trace_sha256"]
        scenarios = []
        for rows in zip(*(arms[key] for key in ARM_NAMES), strict=True):
            if any(len({row[key] for row in rows}) != 1 for key in labels):
                raise ValueError("Four matched B arms have different exogenous input")
            counts = [r["metrics"]["generated"] for r in rows]
            if len(set(counts)) != 1:
                raise ValueError("Generated task count differs across the four arms")
            for d_task, shared_task in zip(rows[1]["tasks"], rows[3]["tasks"], strict=True):
                if any(d_task[key] != shared_task[key] for key in TASK_FIELDS):
                    raise ValueError("Task identities differ between the two treated structures")
            scenarios.append(counts[0])
            scene_rows.append({"training_seed": seed, "evaluation_seed": rows[0]["evaluation_seed"], "generated": counts[0],
                               **{f"{arm}_{metric}": row["metrics"][metric] for arm, row in zip(ARM_NAMES, rows, strict=True)
                                  for metric in ("completed","expired","truncated","completed_task_e2e_delay_s",
                                                 "energy_per_completed_task_j","total_energy_j")}})
        n = np.array(scenarios)
        if task_counts is None:
            task_counts = n
        if not np.array_equal(n, task_counts):
            raise ValueError("B task counts differ across training seeds")
        d, dp, s, sp = (np.array([r["metrics"]["completed"] for r in arms[key]]) for key in ARM_NAMES)
        contrasts = {
            "original_D_rule_gain": dp - d, "shared_rule_gain": sp - s, "shared_minus_D_original": s - d,
            "shared_minus_D_both_with_rule": sp - dp, "shared_minus_D_rule_gain": (sp - s) - (dp - d),
        }
        per_seed[str(seed)] = {"models": {key: screen["summarize"](rows) for key, rows in arms.items()}}
        for name, delta in contrasts.items():
            all_deltas.setdefault(name, []).append(delta)
            interval = np.quantile(delta[scene_draws].sum(axis=1)*100/n[scene_draws].sum(axis=1),[0.025,0.975])
            per_seed[str(seed)][name] = {
                "completed_delta": int(delta.sum()), "delta_pp": float(100*delta.sum()/n.sum()),
                "paired_interval_95_pp": interval.tolist(),
                "scene_win_tie_loss": [int((delta>0).sum()), int((delta==0).sum()), int((delta<0).sum())],
            }
    pooled = {}
    for name, rows in all_deltas.items():
        delta = np.array(rows)
        resamples = delta[seed_draws[:,:,None],scene_draws[:,None,:]].sum(axis=(1,2))
        interval = np.quantile(100*resamples/(len(TRAINING_SEEDS)*task_counts[scene_draws].sum(axis=1)), [0.025,0.975])
        squares = delta.sum(axis=1)
        pooled[name] = {
            "completed_delta": int(delta.sum()), "mean_seed_delta_pp": float(100*delta.sum()/(len(TRAINING_SEEDS)*task_counts.sum())),
            "seed_and_scene_interval_95_pp": interval.tolist(),
            "training_seed_win_tie_loss": [int((squares>0).sum()),int((squares==0).sum()),int((squares<0).sum())],
        }
    return per_seed, scene_rows, pooled


def aggregate():
    groups, receipts = {}, {}
    for seed in TRAINING_SEEDS:
        original, _, sha = original_d(seed)
        shared_original, _, _ = shared.baseline(seed)
        shared_treatment, shared_receipt = shared_arm(seed)
        path, val = (output(f"seed{seed}_{name}") for name in ("episodes.jsonl", "validation.json"))
        proof = read(val)
        if ((proof["status"], proof["training_seed"], proof["training_updates"]) != ("PASS", seed, 0)
                or digest(path) != proof["treatment_raw_sha256"] or proof["baseline_raw_sha256"] != sha
                or digest(Path(__file__)) != proof["evaluation_source_sha256"]
                or any(proof[k] != shared_receipt[k] for k in ("fixed_rule_sha256", "risk_samples_sha256"))):
            raise ValueError("Original D and D-Shared receipts do not match the registered comparison")
        groups[seed] = dict(zip(ARM_NAMES,(original,jsonl(path),shared_original,shared_treatment),strict=True))
        receipts[val.name] = digest(val)
    per_seed, scene_rows, pooled = summarize(groups)
    content = PAIRED.csv_text(scene_rows)
    proof = {
        "status":"PASS", "training_seeds":TRAINING_SEEDS, "B_eval_scenes":SCENES, "training_updates":0,
        "new_frozen_episodes":60, "reused_frozen_episodes":180,
        "by_training_seed":per_seed, "pooled_contrasts":pooled, "receipt_sha256":receipts,
        "scenario_csv_sha256":hashlib.sha256(content.encode()).hexdigest(),
    }
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output("by_scene.csv"),content),
                             (output("summary.json"),json.dumps(proof,indent=2,allow_nan=False)+"\n")),
                            group_name="Original D and D-Shared matched B comparison")
    print(json.dumps(pooled,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=TRAINING_SEEDS, type=int)
    args = parser.parse_args()
    if args.seed:
        worker(args.seed)
    else:
        aggregate()
