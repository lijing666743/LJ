"""Compare seed42 EDF-guided training against the same EDF on old weights."""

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

import cpu_edf_coverage_ablation as ablation


frozen = ablation.frozen
ROOT, LOGS = frozen.ROOT, frozen.LOGS
sys.path.insert(0, str(ROOT / "src/training"))
import b_shared_edf_seed42 as training


read, jsonl, digest = frozen.read, frozen.jsonl, frozen.digest
PREFIX = "b_shared_edf_training_validation_seed42_20261128"
NATIVE, OLD_EDF, NEW_EDF = "old_native", "old_edf", "new_edf"
ARMS = (NATIVE, OLD_EDF, NEW_EDF)
SCENES = frozen.SCENES


def output(suffix):
    return LOGS / f"{PREFIX}_{suffix}"


def registered_inputs():
    controls = ablation.checked_plan("B")
    if tuple(controls["evaluation_seeds"]) != SCENES:
        raise ValueError("The prior EDF ablation used a different B scene set")
    old_native_path = frozen.output("seed42_original_episodes.jsonl")
    old_edf_path = ablation.output("B", f"seed42_{ablation.SIMPLE}_episodes.jsonl")
    old_edf_receipt = ablation.output("B", f"seed42_{ablation.SIMPLE}_validation.json")
    old_summary = read(ablation.output("B", "summary.json"))
    proof = read(old_edf_receipt)
    if (old_summary["status"] != "PASS" or old_summary["receipt_sha256"][old_edf_receipt.name] != digest(old_edf_receipt)
            or (proof["status"], proof["training_seed"], proof["training_steps"], proof["training_updates"],
                proof["exploration"]) != ("PASS", 42, 40_000, 0, False)
            or proof["raw_sha256"] != digest(old_edf_path) or proof["job"] != controls["jobs"]["42"]
            or controls["reference_raw_sha256"]["seed42_original"] != digest(old_native_path)):
        raise ValueError("The frozen old-policy controls have changed")
    old_native, old_edf = (jsonl(path) for path in (old_native_path, old_edf_path))
    for records in (old_native, old_edf):
        if tuple(row["evaluation_seed"] for row in records) != SCENES:
            raise ValueError("The old policy used a different evaluation order")
    for original, edf in zip(old_native, old_edf, strict=True):
        frozen.verify_pair(original, edf)

    trained_path = LOGS / f"{training.PREFIX}_completed.json"
    trained = read(trained_path)
    checkpoint = LOGS / f"{training.PREFIX}_final.pt"
    if ((trained["status"], trained["training_steps"], trained["episodes"], trained["optimizer_updates"])
            != ("PASS", 40_000, 80, 1249)
            or trained["checkpoint_sha256"] == controls["jobs"]["42"]["checkpoint_sha256"]
            or Path(trained["output_paths"]["final_checkpoint"]).resolve() != checkpoint.resolve()
            or trained["selector_sha256"] != digest(training.SELECTOR)
            or trained["ablation_sha256"] != digest(training.ABLATION)
            or trained["edf_contract"] != training.CONTRACT):
        raise ValueError("The EDF-trained final artifact or policy identity is inconsistent")
    plan = {
        "scope": "B development comparison after EDF-guided training", "evaluation_seeds": list(SCENES),
        "training_seed": 42, "training_steps": 40_000, "arms": list(ARMS), "exploration": False, "training_updates": 0,
        "source_sha256": digest(Path(__file__)), "train_receipt_sha256": digest(trained_path),
        "new_checkpoint_sha256": trained["checkpoint_sha256"], "old_checkpoint_sha256": controls["jobs"]["42"]["checkpoint_sha256"],
        "old_native_raw_sha256": digest(old_native_path), "old_edf_raw_sha256": digest(old_edf_path),
        "environment_contract_sha256": controls["jobs"]["42"]["environment_contract_sha256"],
        "selector_sha256": trained["selector_sha256"], "coverage_ablation_sha256": trained["ablation_sha256"],
        "primary_contrast": "new_edf minus old_edf on-time completion rate, paired across scenes",
    }
    return plan, checkpoint, trained, old_native, old_edf


def compare(scenes, screen, arms):
    paired = frozen.matched.baseline.matched.PAIRED
    metrics = frozen.matched.baseline.METRICS
    rows, common_delays = [], {NATIVE: [], OLD_EDF: []}
    for original, old, new in zip(*(arms[key] for key in ARMS), strict=True):
        for reference, arm in ((original, NATIVE), (old, OLD_EDF)):
            # The new output paths have their own config hash. Verify actual scientific identity below.
            if any(new[field] != reference[field] for field in ("condition", "evaluation_seed", "episode_horizon",
                   "environment_contract_sha256", "external_trace_sha256", "arrival_trace_sha256")):
                raise ValueError("A paired evaluation changed the environment or exogenous trace")
            if new["metrics"]["generated"] != reference["metrics"]["generated"]:
                raise ValueError("Generated task count differs across policies")
            deltas = []
            for baseline, candidate in zip(reference["tasks"], new["tasks"], strict=True):
                if any(baseline[field] != candidate[field] for field in frozen.TASK_FIELDS):
                    raise ValueError("Paired tasks have different exogenous attributes")
                if baseline["outcome"] == candidate["outcome"] == "done":
                    deltas.append(candidate["completion_slot"] - baseline["completion_slot"])
            common_delays[arm].append((len(deltas), sum(deltas) * 20))
        rows.append({
            "evaluation_seed": new["evaluation_seed"], "generated": new["metrics"]["generated"],
            "external_trace_sha256": new["external_trace_sha256"],
            **{f"{arm}_{metric}": record["metrics"][metric]
               for arm, record in zip(ARMS, (original, old, new), strict=True) for metric in metrics},
            **{f"{arm}_cpu_queue_changes": len(record["cpu_queue_changes"])
               for arm, record in zip(ARMS, (original, old, new), strict=True)},
        })
    indices = np.random.default_rng(paired.BOOTSTRAP_SEED).integers(
        len(scenes), size=(paired.BOOTSTRAP_SAMPLES, len(scenes)))
    generated = np.array([row["generated"] for row in rows])
    contrasts = {}
    for compared, reference in ((NEW_EDF, OLD_EDF), (NEW_EDF, NATIVE), (OLD_EDF, NATIVE)):
        count = np.array([row[f"{compared}_completed"] - row[f"{reference}_completed"] for row in rows])
        contrasts[f"{compared}_minus_{reference}"] = {
            "completed_delta": int(count.sum()), "delta_pp": float(100 * count.sum() / generated.sum()),
            "interval_95_pp": np.quantile(100 * count[indices].sum(axis=1) / generated[indices].sum(axis=1),
                                         [0.025, 0.975]).tolist(),
            "paired_win_tie_loss": [int((count > 0).sum()), int((count == 0).sum()), int((count < 0).sum())],
        }
    for reference, paired_tasks in common_delays.items():
        n, delays = np.asarray(paired_tasks).T
        sampled_n = n[indices].sum(axis=1)
        sampled_delay = delays[indices].sum(axis=1)[sampled_n > 0]
        contrasts[f"{NEW_EDF}_minus_{reference}"].update({
            "common_completed": int(n.sum()),
            "common_delay_delta_ms": float(delays.sum() / n.sum()) if n.sum() else None,
            "common_delay_interval_95_ms": np.quantile(sampled_delay / sampled_n[sampled_n > 0],
                                                      [0.025, 0.975]).tolist() if len(sampled_delay) else None,
        })
    return paired.csv_text(rows), contrasts, {arm: screen["summarize"](arms[arm]) for arm in ARMS}


def run(plan, checkpoint, trained, old_native, old_edf):
    training.activate_runtime()
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    targets = [output(name) for name in ("new_episodes.jsonl", "by_scene.csv", "summary.json")]
    require_artifact_targets_absent(targets, group_name=PREFIX)
    torch.set_num_threads(1)
    source = training.load_config()
    if (any(trained[key] != value for key, value in training.identity(source).items())
            or digest(checkpoint) != plan["new_checkpoint_sha256"]
            or not Path(qmix_runner.__file__).resolve().is_relative_to(training.RUNTIME)):
        raise ValueError("The new actor or scientific runtime changed after training acceptance")
    screen = runpy.run_path(str(frozen.SCREEN))
    config = screen["target_config"](source, "B", SCENES)
    original_config = screen["target_config"](load_run_config(training.BASE), "B", SCENES)
    a, b = config.resolved_dict(), original_config.resolved_dict()
    a.pop("output")
    b.pop("output")
    contract = screen["identity"](screen["environment_contract"](config))
    if (a != b or contract != plan["environment_contract_sha256"]
            or config.environment.slot_duration_s != 0.02 or config.evaluation.update_network):
        raise ValueError("The candidate evaluation differs from the baseline B protocol")
    print("Restoring the verified seed42 final actor for frozen evaluation", flush=True)
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != 42 or runner.checkpoint_hash != plan["new_checkpoint_sha256"]
            or runner.agent.training or any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("Expected the frozen seed42 budget-end actor")
    observed, events = [], []
    native_actions = runner.agent.actions
    selector = frozen.matched.choose_queue
    table = ablation.AllowAllEstimates()

    class RecordingEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            observed.append(self)

    def actions(batch, hidden, masks):
        native = native_actions(batch, hidden, masks)
        scores = native.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = native.credit_values["cpu_support"][0, 0].tolist()
        env, = observed
        choices = []
        for proposal, mask, q, allowed in zip(native.proposals[0][0], masks[0][0], scores, support, strict=True):
            ids = env.current_observations[mask.uav_id].private_queues.cpu_by_source.head_task_id
            chosen, event = selector(proposal, mask, q, allowed, config.environment.slot_duration_s, ids, table)
            choices.append(chosen)
            if isinstance(event, dict):
                events.append({"slot": env.slot, **event})
        return replace(native, proposals=((tuple(choices),),))

    new = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", RecordingEnvironment),
          patch.object(runner.agent, "actions", new=actions),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Evaluation cannot optimize"))):
        for scene, old in zip(SCENES, old_edf, strict=True):
            observed.clear()
            events.clear()
            row = screen["run_episode"](runner, config, NEW_EDF, "B", scene, contract)
            row["evaluation_run_id"] += "__edf_guided_training_20261128"
            env, = observed
            row["tasks"] = [task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())]
            row["cpu_queue_changes"] = list(events)
            outcomes = Counter(task["outcome"] for task in row["tasks"])
            if (row["external_trace_sha256"] != old["external_trace_sha256"]
                    or any(outcomes[tag] != row["metrics"][metric] for tag, metric in (
                        ("done", "completed"), ("expired", "expired"), ("truncated", "truncated")))):
                raise ValueError("Task outcomes or exogenous trace did not verify")
            new.append(row)
            print(f"Scene {scene}: new {row['metrics']['completed']}, old EDF {old['metrics']['completed']}", flush=True)
    if (runner.agent.training or state_digest(runner.agent.state_dict()) != actor
            or digest(checkpoint) != plan["new_checkpoint_sha256"]):
        raise ValueError("Frozen actor or checkpoint changed")
    per_scene, comparisons, pooled = compare(SCENES, screen, dict(zip(ARMS, (old_native, old_edf, new), strict=True)))
    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in new)
    summary = {"status": "PASS", "training_updates": 0, "exploration": False, "training_seed": 42, "training_steps": 40_000,
               "new_frozen_episodes": len(new), "reused_frozen_episodes": len(old_native) + len(old_edf),
               "protocol_sha256": digest(output("protocol.json")), "new_actor_digest": actor,
               "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
               "by_scene_sha256": hashlib.sha256(per_scene.encode()).hexdigest(),
               "pooled": pooled, "contrasts": comparisons}
    atomic_write_text_group(zip(targets, (raw, per_scene, json.dumps(summary, indent=2, allow_nan=False) + "\n"), strict=True),
                            group_name="B seed42 EDF training frozen validation")
    print("Verified the three paired policies in all twenty B development scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    inputs = registered_inputs()
    if args.register:
        training.write_once(output("protocol.json"), inputs[0])
        print("Registered three arms and the fixed B development scenes", flush=True)
    else:
        if read(output("protocol.json")) != inputs[0]:
            raise ValueError("Frozen validation differs from the preregistered inputs")
        run(*inputs)
