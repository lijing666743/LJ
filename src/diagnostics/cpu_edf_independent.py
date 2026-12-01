"""Run the preregistered four-policy, 4-UAV B/LW frozen evaluation."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

import b_cpu_queue_rules as broad
import cpu_edf_coverage_ablation as coverage
import lw_cpu_matched_edf_validation as lw_archive


frozen = coverage.frozen
limited = frozen.matched
fixed = limited.FIXED
ROOT, LOGS, SEEDS = frozen.ROOT, frozen.LOGS, frozen.SEEDS
read, jsonl, digest = frozen.read, frozen.jsonl, frozen.digest
PREFIX = "cpu_edf_independent_20261128"
SCENES = {"B": tuple(range(2026112900, 2026112930)), "LW": tuple(range(2026112940, 2026112970))}
ORIGINAL, DIRECT, RESTRICTED, BENEFIT = ARMS = ("original", "direct_edf", "restricted_edf", "service_benefit")
TASK_FIELDS = frozen.TASK_FIELDS
BOOTSTRAP_SEED = broad.matched.PAIRED.BOOTSTRAP_SEED
BOOTSTRAP_SAMPLES = broad.matched.PAIRED.BOOTSTRAP_SAMPLES


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def write_once(path, item):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(item, indent=2, allow_nan=False) + "\n")


def protocol():
    development_b = coverage.checked_plan("B")
    development_lw = coverage.checked_plan("LW")
    samples, samples_sha = fixed.load_samples()
    calibration = sorted({row["evaluation_seed"] for row in samples})
    reserved = (set(frozen.SCENES) | set(lw_archive.SCENES) | set(limited.SCENES)
                | set(calibration) | set(range(1042, 1047)) | set(range(2026111900, 2026111903)))
    episodes = {int(np.random.SeedSequence([seed, i]).generate_state(1, dtype=np.uint64)[0])
                for seed in SEEDS for i in range(80)}
    b, lw = map(set, SCENES.values())
    if (b.intersection(lw) or (b | lw).intersection(reserved | episodes | set(SEEDS))
            or tuple(map(len, SCENES.values())) != (30, 30)):
        raise ValueError("Independent seed sets overlap or have the wrong size")
    if any(plan["risk_samples_sha256"] != samples_sha for plan in (development_b, development_lw)):
        raise ValueError("Service benefit must use the archived physical-only calibration")
    runs = read(LOGS / "experiment_batches.json")["runs"]
    jobs = {}
    for seed in SEEDS:
        _, archived, _ = broad.shared.baseline(seed)
        run = runs[f"d_shared_seed{seed}"]
        b_job, lw_job = (plan["jobs"][str(seed)] for plan in (development_b, development_lw))
        for key in ("checkpoint_sha256", "source_config_hash", "runtime_manifest_sha256", "actor_sha256"):
            if b_job[key] != lw_job[key]:
                raise ValueError(f"The B and LW seed{seed} archives disagree on {key}")
        if ((run["training_seed"], run["steps"]) != (seed, 40_000)
                or run["checkpoint_sha256"] != b_job["checkpoint_sha256"]
                or run["config_hash"] != b_job["source_config_hash"]
                or archived["job"]["runtime_manifest_sha256"] != b_job["runtime_manifest_sha256"]):
            raise ValueError("Wrong frozen D-Shared training identity")
        jobs[str(seed)] = {
            **b_job, "runtime_name": Path(archived["job"]["runtime"]).name, "checkpoint": run["checkpoint"],
            "snapshot": run["snapshot"], "run_id": run["run_id"],
            "environment_contract_sha256": {key: job["environment_contract_sha256"]
                                            for key, job in zip(SCENES, (b_job, lw_job), strict=True)},
        }
    sources = (Path(__file__), ROOT / "src/diagnostics/cpu_edf_independent_summary.py", frozen.SCREEN,
               Path(broad.__file__), Path(limited.__file__), Path(fixed.__file__), Path(coverage.__file__),
               Path(fixed.diagnosis.__file__))
    return {
        "scope": "preregistered independent four-UAV inference-only test", "training_steps": 40_000,
        "training_seeds": list(SEEDS), "training_updates": 0, "exploration": False,
        "scene_selection": "two fixed blocks registered before outcomes, checked against saved history",
        "conditions": {name: list(seeds) for name, seeds in SCENES.items()}, "episodes": 720,
        "arms": list(ARMS), "primary_condition": "B", "secondary_condition": "LW",
        "primary_contrast": "restricted_edf minus direct_edf",
        "baseline_contrast": "restricted_edf minus original", "additional_contrast": "restricted_edf minus service_benefit",
        "metric": "on-time completions divided by generated tasks",
        "decision_rule": "Support gains in both conditions if both paired completion contrasts have positive 95% "
                         "lower bounds in each condition and all three seed point estimates are positive. "
                         "The service-benefit contrast is a separate comparator.",
        "deadline_budget_bins_slots": ["1-20", "21-50", "51+"],
        "locality": "group by realized bound destination; descriptive because policy determines binding",
        "restricted_rule": "opposite local/remote queue only, candidate peak CPU margin 0 to 10 inclusive, "
                           "keep original action when no higher-ranked eligible EDF candidate, no lookup",
        "service_benefit_rule": "exact frozen physical-only rule; no service history; full previous LW development calibration",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_SAMPLES,
        "risk_samples_sha256": samples_sha, "risk_calibration_scenes": calibration,
        "sources_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources}, "jobs": jobs,
    }


def registered():
    plan = read(output("protocol.json"))
    if plan != protocol():
        raise ValueError("The registered conditions, checkpoint identities or selector source changed")
    return plan


def preflight(seed, plan, *, verify_bytes):
    job = plan["jobs"][str(seed)]
    runtime = LOGS / ".repro/metadata/reference/frozen_runtime" / job["runtime_name"]
    manifest = runtime / "manifest.json"
    checkpoint = (ROOT / job["checkpoint"]).resolve()
    if (not checkpoint.is_relative_to(ROOT) or digest(manifest) != job["runtime_manifest_sha256"]
            or any(digest(runtime / path) != sha for path, sha in read(manifest)["files"].items())
            or (verify_bytes and digest(checkpoint) != job["checkpoint_sha256"])):
        raise ValueError(f"Frozen checkpoint or runtime verification failed for seed{seed}")
    return runtime, checkpoint, job


def cpu_choice(arm, proposal, mask, scores, support, delta_t, task_ids, table):
    if arm == DIRECT:
        return broad.choose_queue("edf", proposal, mask, scores, support, delta_t, task_ids)
    if arm == RESTRICTED:
        return limited.choose_queue(proposal, mask, scores, support, delta_t, task_ids, coverage.AllowAllEstimates())
    if arm == BENEFIT:
        # The physical-only estimate ignores waiting history.
        wait = dict.fromkeys(mask.cpu_queue_domain[1:], 0)
        return fixed.choose_queue(proposal, mask, scores, support, delta_t, table, wait)
    return proposal, None


def verify_scene(family, condition, seed, expected_actor, checkpoint_sha, protocol_sha):
    if ((family["condition"], family["training_seed"], family["actor_sha256"],
         family["checkpoint_sha256"], family["protocol_sha256"]) != (
                condition, seed, expected_actor, checkpoint_sha, protocol_sha)
            or tuple(family["arms"]) != ARMS or family["scene"] not in SCENES[condition]):
        raise ValueError("Scene record is outside the registered execution identity")
    original = family["arms"][ORIGINAL]
    for arm, row in family["arms"].items():
        if ((row["evaluation_seed"], row["condition"], row["episode_horizon"]) != (family["scene"], condition, 500)
                or row["model"] != arm or row["metrics"]["generated"] != original["metrics"]["generated"]):
            raise ValueError("Invalid arm, scenario or task count")
        for key in ("external_trace_sha256", "arrival_trace_sha256", "environment_contract_sha256", "evaluation_config_hash"):
            if row[key] != original[key]:
                raise ValueError(f"Mismatched {key} in paired scenario")
        for a, b in zip(original["tasks"], row["tasks"], strict=True):
            if any(a[field] != b[field] for field in TASK_FIELDS):
                raise ValueError("Paired task identities or exogenous attributes changed")
        n = Counter(task["outcome"] for task in row["tasks"])
        if any(n[tag] != row["metrics"][metric] for tag, metric in (
                ("done", "completed"), ("expired", "expired"), ("truncated", "truncated"))):
            raise ValueError("Terminal task rows do not reconcile")
        if not math.isclose(sum(row["cpu_j_by_queue"].values()), row["metrics"]["cpu_energy_j"],
                            rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Local and remote CPU energy do not sum to the run metric")
        if arm != ORIGINAL and ((row["action_trace_sha256"] != original["action_trace_sha256"])
                                != bool(row["queue_changes"])):
            raise ValueError("Action trace differences do not reconcile with CPU overrides")


def parts_for(condition, seed):
    return sorted(LOGS.glob(f"{PREFIX}_{condition}_seed{seed}_part[0-9][0-9].jsonl"))


def accepted_families(paths, condition, seed, job, protocol_sha):
    result = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # A killed process may leave one unterminated final line. Prior lines are immutable.
                if not line.endswith("\n"):
                    break
                family = json.loads(line)
                verify_scene(family, condition, seed, job["actor_sha256"], job["checkpoint_sha256"], protocol_sha)
                scene = family["scene"]
                if scene in result:
                    raise ValueError("Duplicate paired scene in archived segments")
                result[scene] = family
    if tuple(result) != SCENES[condition][:len(result)]:
        raise ValueError("Persisted scenes must be a prefix of the registered sequence")
    return result


def worker(condition, seed, resume):
    plan = registered()
    protocol_sha = digest(output("protocol.json"))
    preflight_receipt = read(output(f"seed{seed}_preflight.json"))
    if (preflight_receipt["status"] != "PASS" or preflight_receipt["protocol_sha256"] != protocol_sha
            or preflight_receipt["checkpoint_sha256"] != plan["jobs"][str(seed)]["checkpoint_sha256"]):
        raise ValueError("The registered weight preflight is required")
    runtime, checkpoint, job = preflight(seed, plan, verify_bytes=True)
    part_paths = parts_for(condition, seed)
    receipt = output(f"{condition}_seed{seed}_validation.json")
    if receipt.exists() or bool(part_paths) != resume:
        raise ValueError("Existing artifacts require an explicit continuation of an incomplete worker")
    recorded = accepted_families(part_paths, condition, seed, job, protocol_sha)
    sys.path.insert(0, str(runtime))
    import torch
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    if not Path(qmix_runner.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Runner did not load from its source runtime")
    torch.set_num_threads(1)
    screen = runpy.run_path(str(frozen.SCREEN))
    source = load_run_config(ROOT / job["snapshot"])
    b_config = screen["target_config"](source, "B", SCENES[condition])
    config = screen["target_config"](source, condition, SCENES[condition])
    contract = screen["identity"](screen["environment_contract"](config))
    if (source.config_hash != job["source_config_hash"] or contract != job["environment_contract_sha256"][condition]
            or config.evaluation.update_network or config.environment.slot_duration_s != 0.02):
        raise ValueError("Unexpected training snapshot or evaluation condition")
    runner = qmix_runner.QMIXEvaluationRunner(b_config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != seed or runner.checkpoint_hash != job["checkpoint_sha256"]
            or actor != job["actor_sha256"] or runner.agent.training or any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("The loaded actor does not match the accepted D-Shared identity")
    samples, sample_sha = fixed.load_samples()
    if sample_sha != plan["risk_samples_sha256"]:
        raise ValueError("The frozen calibration changed")
    table = fixed.RiskTable(samples, None, False)
    observed, changes = [], Counter()
    native_actions = runner.agent.actions
    arm = ORIGINAL

    class RecordingEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.cpu_j_by_queue = {"local": 0.0, "remote": 0.0}
            observed.append(self)

        def step(self, proposals):
            result = super().step(proposals)
            for cpu in result.info["service"]["cpu"]:
                label = "local" if cpu["executor_uav"] == cpu["queue_source_uav"] else "remote"
                self.cpu_j_by_queue[label] += cpu["cpu_energy_j"]
            return result

    def actions(batch, hidden, contracts):
        result = native_actions(batch, hidden, contracts)
        if arm == ORIGINAL:
            return result
        env, = observed
        scores = result.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = result.credit_values["cpu_support"][0, 0].tolist()
        chosen = []
        for proposal, mask, q, allowed in zip(result.proposals[0][0], contracts[0][0], scores, support, strict=True):
            heads = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
            changed, event = cpu_choice(arm, proposal, mask, q, allowed, config.environment.slot_duration_s, heads, table)
            if isinstance(event, dict):
                orig = "local" if proposal.cpu_queue == mask.uav_id else "remote"
                dest = "local" if changed.cpu_queue == mask.uav_id else "remote"
                changes[f"{orig}_to_{dest}"] += 1
            chosen.append(changed)
        return replace(result, proposals=((tuple(chosen),),))

    print(f"{condition} seed{seed}: frozen actor verified, continuing after {len(recorded)} paired scenes", flush=True)
    part = output(f"{condition}_seed{seed}_part{len(part_paths)+1:02d}.jsonl")
    with (part.open("x", encoding="utf-8", newline="\n") as stream,
          patch.object(qmix_runner, "U2UMECEnvironment", RecordingEnvironment),
          patch.object(runner.agent, "actions", new=actions),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize"))):
        for index, scene in enumerate(SCENES[condition][len(recorded):], start=len(recorded) + 1):
            arms = {}
            for arm in ARMS:
                observed.clear()
                changes.clear()
                row = screen["run_episode"](runner, config, arm, condition, scene, contract)
                row["evaluation_run_id"] += f"__independent_{arm}"
                env, = observed
                row["tasks"] = [task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())]
                row["cpu_j_by_queue"] = env.cpu_j_by_queue
                row["queue_changes"] = dict(changes)
                arms[arm] = row
            family = {"condition": condition, "training_seed": seed, "scene": scene, "arms": arms,
                      "actor_sha256": actor, "checkpoint_sha256": job["checkpoint_sha256"], "protocol_sha256": protocol_sha}
            verify_scene(family, condition, seed, actor, job["checkpoint_sha256"], protocol_sha)
            stream.write(json.dumps(family, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"{condition} seed{seed}: paired scene {index}/{len(SCENES[condition])} verified", flush=True)
    if (state_digest(runner.agent.state_dict()) != actor or runner.agent.training
            or digest(checkpoint) != job["checkpoint_sha256"]):
        raise ValueError("Actor or checkpoint changed during frozen evaluation")
    parts = parts_for(condition, seed)
    if len(accepted_families(parts, condition, seed, job, protocol_sha)) != len(SCENES[condition]):
        raise ValueError("The worker did not persist all registered scenes")
    write_once(receipt, {"status": "PASS", "condition": condition, "training_seed": seed,
                         "training_updates": 0, "exploration": False, "actor_sha256": actor,
                         "checkpoint_sha256": job["checkpoint_sha256"], "protocol_sha256": protocol_sha,
                         "new_frozen_episodes": len(SCENES[condition]) * len(ARMS),
                         "segments_sha256": {path.name: digest(path) for path in parts}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "preflight", "worker"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--condition", choices=SCENES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "register" and args.seed is None and args.condition is None and not args.resume:
        write_once(output("protocol.json"), protocol())
        print("Registered the independent B and LW protocol before evaluation", flush=True)
    elif args.phase == "preflight" and args.seed is not None and args.condition is None and not args.resume:
        plan = registered()
        _, _, job = preflight(args.seed, plan, verify_bytes=True)
        write_once(output(f"seed{args.seed}_preflight.json"), {"status": "PASS", "training_seed": args.seed,
                   "checkpoint_sha256": job["checkpoint_sha256"], "protocol_sha256": digest(output("protocol.json"))})
        print(f"seed{args.seed}: archived 40k file and runtime hashes verified", flush=True)
    elif args.phase == "worker" and args.seed is not None and args.condition is not None:
        worker(args.condition, args.seed, args.resume)
    else:
        parser.error("Specify the required seed and condition for the selected phase")
