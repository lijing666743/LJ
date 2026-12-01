"""Evaluate the EDF-guided seed42 checkpoint with native actions only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

import b_shared_edf_training_validation as guided


training, frozen = guided.training, guided.frozen
read, jsonl, digest = guided.read, guided.jsonl, guided.digest
PREFIX = "b_shared_edf_native_validation_seed42_20261128"
NEW_NATIVE = "new_native"
ARMS = (*guided.ARMS, NEW_NATIVE)


def output(name):
    return guided.LOGS / f"{PREFIX}_{name}"


def registered_inputs():
    previous, checkpoint, trained, original, old_edf = guided.registered_inputs()
    previous_protocol = guided.output("protocol.json")
    previous_summary = guided.output("summary.json")
    previous_raw = guided.output("new_episodes.jsonl")
    receipt = read(previous_summary)
    if (read(previous_protocol) != previous or receipt["status"] != "PASS"
            or (receipt["training_seed"], receipt["training_steps"], receipt["training_updates"],
                receipt["exploration"]) != (42, 40_000, 0, False)
            or receipt["protocol_sha256"] != digest(previous_protocol)
            or receipt["raw_sha256"] != digest(previous_raw)
            or receipt["by_scene_sha256"] != digest(guided.output("by_scene.csv"))):
        raise ValueError("The previous new-weight EDF evaluation differs from its receipt")
    new_edf = jsonl(previous_raw)
    if tuple(row["evaluation_seed"] for row in new_edf) != guided.SCENES:
        raise ValueError("The previous new-weight evaluation had a different set of scenes")
    plan = {
        "scope": "B development, same final new weights with native action selection",
        "evaluation_seeds": list(guided.SCENES), "training_seed": 42, "training_steps": 40_000,
        "training_updates": 0, "exploration": False, "new_native_external_edf": False,
        "checkpoint_sha256_by_arm": {
            guided.NATIVE: previous["old_checkpoint_sha256"], guided.OLD_EDF: previous["old_checkpoint_sha256"],
            guided.NEW_EDF: previous["new_checkpoint_sha256"], NEW_NATIVE: previous["new_checkpoint_sha256"],
        },
        "new_actor_digest": receipt["new_actor_digest"],
        "environment_contract_sha256": previous["environment_contract_sha256"],
        "previous_protocol_sha256": digest(previous_protocol), "previous_summary_sha256": digest(previous_summary),
        "training_receipt_sha256": previous["train_receipt_sha256"],
        "reference_raw_sha256": {guided.NATIVE: previous["old_native_raw_sha256"],
                                 guided.OLD_EDF: previous["old_edf_raw_sha256"],
                                 guided.NEW_EDF: receipt["raw_sha256"]},
        "source_sha256": digest(Path(__file__)),
        "contrasts": ["new native minus old native", "new native minus new EDF", "new native minus old EDF"],
    }
    references = {guided.NATIVE: original, guided.OLD_EDF: old_edf, guided.NEW_EDF: new_edf}
    return plan, checkpoint, trained, references


def compare(screen, arms):
    paired = frozen.matched.baseline.matched.PAIRED
    reference_names = tuple(name for name in ARMS if name != NEW_NATIVE)
    delay_pairs = {name: [] for name in reference_names}
    rows = []
    for records in zip(*(arms[name] for name in ARMS), strict=True):
        by_arm = dict(zip(ARMS, records, strict=True))
        new = by_arm[NEW_NATIVE]
        for name in reference_names:
            reference = by_arm[name]
            if any(new[key] != reference[key] for key in ("condition", "evaluation_seed", "episode_horizon",
                   "environment_contract_sha256", "external_trace_sha256", "arrival_trace_sha256")):
                raise ValueError("The comparison used a different scenario or exterior trace")
            if new["metrics"]["generated"] != reference["metrics"]["generated"]:
                raise ValueError("The number of generated tasks is inconsistent")
            common = []
            for a, b in zip(reference["tasks"], new["tasks"], strict=True):
                if any(a[field] != b[field] for field in frozen.TASK_FIELDS):
                    raise ValueError("Task identities differ between the policies")
                if a["outcome"] == b["outcome"] == "done":
                    common.append(b["completion_slot"] - a["completion_slot"])
            delay_pairs[name].append((len(common), sum(common) * 20))
        row = {"evaluation_seed": new["evaluation_seed"], "generated": new["metrics"]["generated"],
               "external_trace_sha256": new["external_trace_sha256"]}
        for name, record in by_arm.items():
            row.update({f"{name}_{metric}": record["metrics"][metric] for metric in frozen.matched.baseline.METRICS})
        rows.append(row)

    indexes = np.random.default_rng(paired.BOOTSTRAP_SEED).integers(
        len(rows), size=(paired.BOOTSTRAP_SAMPLES, len(rows)))
    generated = np.array([row["generated"] for row in rows])
    contrasts = {}
    for name, delay in delay_pairs.items():
        delta = np.array([row[f"{NEW_NATIVE}_completed"] - row[f"{name}_completed"] for row in rows])
        common, sum_delay = np.array(delay).T
        sampled_common = common[indexes].sum(axis=1)
        paired_delay = sum_delay[indexes].sum(axis=1)[sampled_common > 0] / sampled_common[sampled_common > 0]
        contrasts[f"{NEW_NATIVE}_minus_{name}"] = {
            "completed_delta": int(delta.sum()), "delta_pp": float(100 * delta.sum() / generated.sum()),
            "interval_95_pp": np.quantile(100 * delta[indexes].sum(axis=1) / generated[indexes].sum(axis=1),
                                         [0.025, 0.975]).tolist(),
            "paired_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "common_completed": int(common.sum()),
            "common_delay_delta_ms": float(sum_delay.sum() / common.sum()) if common.sum() else None,
            "common_delay_interval_95_ms": np.quantile(paired_delay, [0.025, 0.975]).tolist()
            if len(paired_delay) else None,
        }
    return paired.csv_text(rows), contrasts, {name: screen["summarize"](records) for name, records in arms.items()}


def run(plan, checkpoint, trained, references):
    training.activate_runtime()
    import torch
    from src.artifacts import atomic_write_text_group, require_artifact_targets_absent
    from src.evaluation import qmix_runner
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    outputs = tuple(output(name) for name in ("episodes.jsonl", "by_scene.csv", "summary.json"))
    require_artifact_targets_absent(outputs, group_name=PREFIX)
    torch.set_num_threads(1)
    source = training.load_config()
    expected_checkpoint = plan["checkpoint_sha256_by_arm"][NEW_NATIVE]
    if (any(trained[key] != value for key, value in training.identity(source).items())
            or digest(checkpoint) != expected_checkpoint
            or not Path(qmix_runner.__file__).resolve().is_relative_to(training.RUNTIME)):
        raise ValueError("The final checkpoint or frozen runtime changed after registration")
    screen = runpy.run_path(str(frozen.SCREEN))
    config = screen["target_config"](source, "B", guided.SCENES)
    contract = screen["identity"](screen["environment_contract"](config))
    if (contract != plan["environment_contract_sha256"] or config.environment.slot_duration_s != 0.02
            or config.evaluation.update_network):
        raise ValueError("The evaluation differs from the registered B environment")

    print("Loading the same seed42 40k final checkpoint as the previous EDF arm", flush=True)
    runner = qmix_runner.QMIXEvaluationRunner(config, checkpoint, device="cpu", expected_training_steps=40_000)
    actor = state_digest(runner.agent.state_dict())
    if (runner.source_seed != 42 or runner.checkpoint_hash != expected_checkpoint or actor != plan["new_actor_digest"]
            or runner.agent.training or any(p.requires_grad for p in runner.agent.parameters())):
        raise ValueError("The frozen actor is not identical to the previous new-weight EDF arm")
    print("Verified checkpoint SHA-256 and identical actor state; running native actions", flush=True)

    observed = []

    class RecordingEnvironment(qmix_runner.U2UMECEnvironment):
        def __init__(self, cfg):
            super().__init__(cfg)
            observed.append(self)

    native = []
    with (patch.object(qmix_runner, "U2UMECEnvironment", RecordingEnvironment),
          patch.object(QMIXTrainer, "train", side_effect=AssertionError("Evaluation cannot train")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Evaluation cannot optimize"))):
        for scene, previous in zip(guided.SCENES, references[guided.NEW_EDF], strict=True):
            observed.clear()
            row = screen["run_episode"](runner, config, NEW_NATIVE, "B", scene, contract)
            row["evaluation_run_id"] += "__edf_training_native_actions_20261128"
            env, = observed
            row["tasks"] = [task.snapshot() for _, task in sorted(env.lifecycle.tasks.items())]
            counts = Counter(task["outcome"] for task in row["tasks"])
            if (row["external_trace_sha256"] != previous["external_trace_sha256"]
                    or any(counts[key] != row["metrics"][name] for key, name in (
                        ("done", "completed"), ("expired", "expired"), ("truncated", "truncated")))):
                raise ValueError("Exogenous trace or terminal tasks failed validation")
            native.append(row)
            print(f"Scene {scene}: native {row['metrics']['completed']}, with EDF {previous['metrics']['completed']}",
                  flush=True)
    if (state_digest(runner.agent.state_dict()) != actor or runner.agent.training
            or digest(checkpoint) != expected_checkpoint):
        raise ValueError("The frozen weights changed during evaluation")
    table, contrasts, pooled = compare(screen, {**references, NEW_NATIVE: native})
    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in native)
    summary = {"status": "PASS", "training_seed": 42, "training_steps": 40_000, "training_updates": 0, "exploration": False,
               "external_edf": False, "new_actor_digest": actor, "checkpoint_sha256": expected_checkpoint,
               "new_frozen_episodes": len(native), "reused_frozen_episodes": sum(map(len, references.values())),
               "protocol_sha256": digest(output("protocol.json")),
               "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
               "by_scene_sha256": hashlib.sha256(table.encode()).hexdigest(), "pooled": pooled, "contrasts": contrasts}
    atomic_write_text_group(zip(outputs, (raw, table, json.dumps(summary, indent=2, allow_nan=False) + "\n"), strict=True),
                            group_name=PREFIX)
    print("Verified all four policies in the same twenty B scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    inputs = registered_inputs()
    if args.register:
        training.write_once(output("protocol.json"), inputs[0])
        print("Registered the four-arm frozen comparison", flush=True)
    else:
        if read(output("protocol.json")) != inputs[0]:
            raise ValueError("The registered checkpoint or references changed")
        run(*inputs)
