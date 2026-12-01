"""Compare CPU queue rules on the registered B development scenes."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import b_d_cpu_physical_matched as matched


shared = matched.shared
ROOT, LOGS = matched.ROOT, matched.LOGS
SCENES, SEEDS = matched.SCENES, matched.TRAINING_SEEDS
digest, read, jsonl = matched.digest, matched.read, matched.jsonl
PREFIX = "b_cpu_queue_rules_20261127"
MODELS = ("d", "d_shared")
RULES = ("edf", "llf")
ARMS = ("original", *RULES, "physical")
METRICS = ("completed", "expired", "truncated", "completed_task_e2e_delay_s",
           "energy_per_completed_task_j", "total_energy_j")


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def choose_queue(rule, proposal, mask, scores, support, delta_t, task_ids):
    if proposal.cpu_queue == mask.cpu_idle_action:
        return proposal, None
    atoms = matched.FIXED.best_atoms(mask, scores, support)
    if atoms[proposal.cpu_queue][1] != proposal.cpu_frequency:
        raise ValueError("Native queue did not use its highest-scored legal frequency")

    def priority(source):
        index = mask.cpu_queue_domain.index(source) - 1
        cycles, remaining, fmax = mask.cpu_deadline_context[index]
        if rule == "edf":
            return (remaining, int(task_ids[source]), source)
        slots = math.ceil(cycles / (delta_t * fmax * atoms[source][1]))
        return (remaining - slots, remaining, int(task_ids[source]), source)

    chosen = min(atoms, key=priority)
    if chosen == proposal.cpu_queue:
        return proposal, None
    actual = replace(proposal, cpu_queue=chosen, cpu_frequency=atoms[chosen][1])
    if not mask.is_legal(actual):
        raise ValueError("Queue rule proposed an illegal CPU action")
    return actual, {"uav_id": mask.uav_id, "original_source": proposal.cpu_queue,
                    "chosen_source": chosen, "original_task_id": int(task_ids[proposal.cpu_queue]),
                    "chosen_task_id": int(task_ids[chosen]), "selected_frequency": actual.cpu_frequency}


def references(model, seed):
    if model == "d":
        original, archived, original_sha = matched.original_d(seed)
        record = matched.output(f"seed{seed}_episodes.jsonl")
        receipt = matched.output(f"seed{seed}_validation.json")
        summary = read(matched.output("summary.json"))
        proof = read(receipt)
        if (summary["status"] != "PASS" or digest(receipt) != summary["receipt_sha256"][receipt.name]
                or proof["baseline_raw_sha256"] != original_sha
                or digest(record) != proof["treatment_raw_sha256"]):
            raise ValueError("Original D physical-rule archive failed its registered checksums")
        physical = jsonl(record)
    else:
        original, archived, original_sha = shared.baseline(seed)
        physical, proof = matched.shared_arm(seed)
        if proof["original_raw_sha256"] != original_sha:
            raise ValueError("D-Shared physical-rule archive used a different original")
    if ((proof["status"], proof["training_seed"], proof["training_updates"]) != ("PASS", seed, 0)
            or proof["actor_sha256"] != archived["agent_state_sha256_before_and_after"]
            or proof["checkpoint_sha256"] != archived["job"]["checkpoint_sha256"]
            or tuple(r["evaluation_seed"] for r in physical) != SCENES):
        raise ValueError("Original and physical rule archives refer to different actors or scenes")
    return original, physical, archived, proof


def verify_scene(row, original, physical):
    for key in ("evaluation_seed", "external_trace_sha256"):
        if not row[key] == original[key] == physical[key]:
            raise ValueError(f"Paired scene changed {key}")
    if row["metrics"]["generated"] != physical["metrics"]["generated"]:
        raise ValueError("Paired scene generated a different task count")
    for key in ("evaluation_config_hash", "environment_contract_sha256", "arrival_trace_sha256"):
        if row[key] != physical[key]:
            raise ValueError(f"Paired scene changed {key}")
    for actual, expected in zip(row["tasks"], physical["tasks"], strict=True):
        if any(actual[key] != expected[key] for key in matched.TASK_FIELDS):
            raise ValueError("Paired scene changed exogenous task identities")


def worker(model, seed):
    original, physical, archived, proof = references(model, seed)
    basename = f"{model}_seed{seed}"
    records, receipt = (output(f"{basename}_{name}") for name in ("episodes.jsonl", "validation.json"))
    run = read(LOGS / "experiment_batches.json")["runs"][f"{model}_seed{seed}"]
    checkpoint = ROOT / run["checkpoint"]
    job = archived["job"]
    runtime = (matched.RUNTIME if model == "d" else
               LOGS / ".repro/metadata/reference/frozen_runtime" / Path(job["runtime"]).name)
    manifest = runtime / "manifest.json"
    if ((run["training_seed"], run["steps"]) != (seed, 40_000)
            or run["checkpoint_sha256"] != job["checkpoint_sha256"]
            or digest(checkpoint) != run["checkpoint_sha256"]
            or digest(manifest) != job["runtime_manifest_sha256"]
            or any(digest(runtime / key) != value for key, value in read(manifest)["files"].items())):
        raise ValueError("Registered checkpoint or frozen runtime changed")
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    require_artifact_targets_absent((records, receipt), group_name=basename)
    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Evaluation imported the wrong runtime")
    torch.set_num_threads(1)
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.config_hash != archived["source_training_config_hash"]:
        raise ValueError("Training configuration differs from the historical B evaluation")
    config = screen["target_config"](source, "B", SCENES)
    contract = screen["identity"](screen["environment_contract"](config))
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != seed or actor != proof["actor_sha256"] or runner.agent.training
            or any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("Actor must match the historical frozen actor")

    observed = []

    class TaskRecordingEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            observed.append(self)

        def terminal_tasks(self):
            return [task.snapshot() for _, task in sorted(self.lifecycle.tasks.items())]

    def select(proposal, mask, scores, support, delta_t, _capacity):
        env, = observed
        task_ids = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
        return choose_queue(rule, proposal, mask, scores, support, delta_t, task_ids)

    rows = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", TaskRecordingEnvironment),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
          patch.object(matched.PAIRED, "prioritize", new=select)):
        for rule in RULES:
            print(f"{basename}: {rule.upper()} on the registered B scenes", flush=True)
            arm = shared.replay_treatments(runner, screen["run_episode"], config, contract,
                                           original, None, observed)
            for row, ref, treatment in zip(arm, original, physical, strict=True):
                verify_scene(row, ref, treatment)
                row["model"] = f"{model}_cpu_queue_{rule}"
                row["evaluation_run_id"] += f"__{rule}_20261127"
                row["rule"] = rule
            rows.extend(arm)
    if (digest(checkpoint) != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != actor
            or runner.agent.training):
        raise ValueError("Actor weights changed during evaluation")

    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    result = {
        "status": "PASS", "model": model, "training_seed": seed, "training_steps": 40_000,
        "training_updates": 0, "exploration": False, "evaluation_seeds": SCENES,
        "checkpoint_sha256": run["checkpoint_sha256"], "actor_sha256": actor,
        "runtime_manifest_sha256": job["runtime_manifest_sha256"], "environment_contract_sha256": contract,
        "source_sha256": digest(Path(__file__)), "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "physical_raw_sha256": proof["treatment_raw_sha256"],
        "cpu_changes": {rule: sum(len(row["cpu_priority_events"]) for row in rows if row["rule"] == rule)
                        for rule in RULES},
    }
    atomic_write_text_group(((records, raw), (receipt, json.dumps(result, indent=2) + "\n")), group_name=basename)
    print(f"{basename}: persisted and verified {len(rows)} frozen episodes", flush=True)


def aggregate():
    screen = runpy.run_path(str(ROOT / "src/evaluation/cfc_qmix_complexity.py"))
    rng = np.random.default_rng(matched.PAIRED.BOOTSTRAP_SEED)
    samples = matched.PAIRED.BOOTSTRAP_SAMPLES
    scene_draws = rng.integers(len(SCENES), size=(samples, len(SCENES)))
    seed_draws = rng.integers(len(SEEDS), size=(samples, len(SEEDS)))
    scenes, results, receipts = [], {}, {}
    for model in MODELS:
        groups, per_seed = {}, {}
        for seed in SEEDS:
            original, physical, archived, previous = references(model, seed)
            base = f"{model}_seed{seed}"
            raw = output(f"{base}_episodes.jsonl")
            val = output(f"{base}_validation.json")
            proof = read(val)
            if ((proof["status"], proof["model"], proof["training_seed"], proof["training_updates"],
                 proof["exploration"]) != ("PASS", model, seed, 0, False)
                    or digest(raw) != proof["raw_sha256"] or proof["source_sha256"] != digest(Path(__file__))
                    or proof["checkpoint_sha256"] != archived["job"]["checkpoint_sha256"]
                    or proof["physical_raw_sha256"] != previous["treatment_raw_sha256"]):
                raise ValueError(f"{base} failed archive validation")
            receipts[val.name] = digest(val)
            rows = jsonl(raw)
            if Counter((row["rule"], row["evaluation_seed"]) for row in rows) != Counter(
                    (rule, scene) for rule in RULES for scene in SCENES):
                raise ValueError(f"{base} does not contain one record per rule and scene")
            arms = {"original": original, "physical": physical}
            for rule in RULES:
                arms[rule] = sorted((row for row in rows if row["rule"] == rule),
                                    key=lambda row: row["evaluation_seed"])
                for row, ref, treatment in zip(arms[rule], original, physical, strict=True):
                    verify_scene(row, ref, treatment)
            groups[seed] = arms
            per_seed[str(seed)] = {key: screen["summarize"](arms[key]) for key in ARMS}
            for paired in zip(*(arms[key] for key in ARMS), strict=True):
                row = {"model": model, "training_seed": seed, "evaluation_seed": paired[0]["evaluation_seed"],
                       "generated": paired[0]["metrics"]["generated"],
                       "external_trace_sha256": paired[0]["external_trace_sha256"]}
                for arm, episode in zip(ARMS, paired, strict=True):
                    row.update({f"{arm}_{metric}": episode["metrics"][metric] for metric in METRICS})
                scenes.append(row)

        def counts(arm, key):
            return np.array([[row["metrics"][key] for row in groups[seed][arm]] for seed in SEEDS])

        n = counts("original", "generated")
        contrasts = {}
        for a, b in (("edf", "original"), ("llf", "original"), ("physical", "original"),
                     ("physical", "edf"), ("physical", "llf")):
            delta = counts(a, "completed") - counts(b, "completed")
            sampled_delta = delta[seed_draws[:, :, None], scene_draws[:, None, :]].sum(axis=(1, 2))
            sampled_n = n[seed_draws[:, :, None], scene_draws[:, None, :]].sum(axis=(1, 2))
            contrasts[f"{a}_minus_{b}"] = {
                "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / n.sum()),
                "interval_95_pp": np.quantile(100 * sampled_delta / sampled_n, [0.025, 0.975]).tolist(),
                "by_seed_completed_delta": dict(zip(map(str, SEEDS), delta.sum(axis=1).tolist(), strict=True)),
                "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            }
        results[model] = {
            "by_seed": per_seed, "contrasts": contrasts,
            "pooled": {arm: screen["summarize"]([row for seed in SEEDS for row in groups[seed][arm]])
                       for arm in ARMS},
        }
    csv_text = matched.PAIRED.csv_text(scenes)
    report = {"status": "PASS", "training_updates": 0, "training_seeds": SEEDS,
              "evaluation_seeds": SCENES, "new_frozen_episodes": len(scenes) * len(RULES),
              "reused_frozen_episodes": len(scenes) * (len(ARMS) - len(RULES)),
              "bootstrap_seed": matched.PAIRED.BOOTSTRAP_SEED, "bootstrap_draws": samples,
              "receipt_sha256": receipts, "scenario_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
              "models": results}
    sys.path.insert(0, str(ROOT))
    from src.artifacts import atomic_write_text_group

    atomic_write_text_group(((output("by_scene.csv"), csv_text),
                             (output("summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name="B CPU queue rule comparison")
    print(f"Verified {len(scenes)} paired model, training seed and scene combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    if (args.model is None) != (args.seed is None):
        parser.error("--model and --seed must be given together")
    if args.model is None:
        aggregate()
    else:
        worker(args.model, args.seed)
