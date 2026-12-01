"""Prepare and manually launch the seed42 B EDF-guided collection experiment."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
RUNTIME = LOGS / ".repro/metadata/reference/frozen_runtime/d_shared40k_20261024"
BASE = LOGS / "config_d_shared_seed42_40k_2be423cf8320.json"
PREFIX = "b_shared_edf_seed42_40k_20261127"
CONFIG = LOGS / f"{PREFIX}_config.json"
RECEIPT = LOGS / f"{PREFIX}_preflight.json"
POLICY = "local_remote_peak_margin_0_to_10_edf_collection_v1"
SELECTOR = ROOT / "src/diagnostics/b_cpu_matched_edf.py"
ABLATION = ROOT / "src/diagnostics/cpu_edf_coverage_ablation.py"
CONTRACT = {
    "policy": POLICY,
    "scope": "factual collection",
    "idle": "retain native decision",
    "exploration": "retain epsilon draws and unchanged queue frequencies; on a queue switch use the best legal frequency",
    "replay": "score and store the post-EDF proposal and preserve the executor's actual result",
    "learner": "archived off-policy targets and auxiliary losses",
    "evaluation": "apply the same simplified EDF at inference",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_once(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def config_document():
    document = read(BASE)
    document["output"] = {
        "logs_dir": "logs", "plots_dir": "plots", "dashboard_logs_dir": "logs",
        "snapshot_filename": f"{PREFIX}_config_snapshot.yaml",
        "raw_metrics_filename": f"{PREFIX}_episodes.jsonl",
        "aggregate_metrics_filename": f"{PREFIX}_aggregate_metrics.json",
    }
    return document


def activate_runtime():
    if "src" in sys.modules:
        raise RuntimeError("Run this entry as a script so it can load the inherited D-Shared runtime")
    runtime_manifest = RUNTIME / "manifest.json"
    history_dir = LOGS / "credit_evidence/20261031/independent_validation/responsibility42"
    archived = read(history_dir / "manifest.json")
    if (digest(runtime_manifest) != archived["job"]["runtime_manifest_sha256"]
            or any(digest(RUNTIME / name) != sha for name, sha in read(runtime_manifest)["files"].items())):
        raise ValueError("The seed42 frozen runtime differs from its archived manifest")
    sys.path.insert(0, str(RUNTIME))
    sys.path.insert(0, str(SELECTOR.parent))


def load_config():
    from src.config import load_run_config

    if read(CONFIG) != config_document():
        raise ValueError("The EDF configuration differs from the declared seed42 recipe")
    original, config = map(load_run_config, (BASE, CONFIG))
    old_science, new_science = original.resolved_dict(), config.resolved_dict()
    old_science.pop("output")
    new_science.pop("output")
    run = read(LOGS / "experiment_batches.json")["runs"]["d_shared_seed42"]
    if (original.config_hash != run["config_hash"] or old_science != new_science
            or config.config_hash == original.config_hash or config.seed != 42
            or config.training.qmix.c_feature_backbone_mode != "shared_single_v1"
            or (config.training.qmix.max_training_environment_steps, config.training.qmix.max_training_episodes)
            != (40_000, 80)):
        raise ValueError("Expected the matched, independently initialized B D-Shared configuration")
    return config


def flat_paths(config):
    return {
        "config_snapshot": str(LOGS / config.output.snapshot_filename),
        "raw_metrics": str(LOGS / config.output.raw_metrics_filename),
        "aggregate_metrics": str(LOGS / config.output.aggregate_metrics_filename),
        "dashboard_csv": str(LOGS / f"{PREFIX}_metrics.csv"),
        "dashboard_png": str(ROOT / "plots" / f"{PREFIX}_dashboard.png"),
        "checkpoint_directory": str(LOGS),
        "final_checkpoint": str(LOGS / f"{PREFIX}_final.pt"),
    }


def checkpoint_paths(config):
    q = config.training.qmix
    return {LOGS / f"{PREFIX}_step_{step:06d}.pt"
            for step in range(q.checkpoint_interval_steps, q.max_training_environment_steps, q.checkpoint_interval_steps)}


def install_outputs(stack, trainer_module, config):
    config_class = type(config)
    native_paths = config_class.artifact_paths
    native_write = trainer_module.atomic_write_bytes_group

    def paths(current):
        return flat_paths(current) if current is config else native_paths(current)

    def write(payloads, *, group_name):
        if group_name == "QMIX checkpoint":
            paths_and_payloads = []
            for path, data in payloads:
                if path.parent != LOGS:
                    raise ValueError("Unexpected checkpoint location")
                destination = LOGS / f"{PREFIX}_{path.name}"
                if destination not in checkpoint_paths(config) | {Path(flat_paths(config)["final_checkpoint"])}:
                    raise ValueError("Unexpected checkpoint name")
                paths_and_payloads.append((destination, data))
            payloads = paths_and_payloads
        return native_write(payloads, group_name=group_name)

    stack.enter_context(patch.object(config_class, "artifact_paths", new=paths))
    stack.enter_context(patch.object(trainer_module, "atomic_write_bytes_group", new=write))


def install_edf(stack, trainer, audit=None):
    from b_cpu_matched_edf import choose_queue, FIXED
    from cpu_edf_coverage_ablation import AllowAllEstimates

    agent = trainer.learner.online.agent
    agent_class = type(agent)
    native_actions = agent_class.actions
    encode_step = trainer.actor_adapter.encode_step
    no_table = AllowAllEstimates()
    observations_for = None

    def encode(observations, proposals=None, **kwargs):
        nonlocal observations_for
        batch = encode_step(observations, proposals, **kwargs)
        if proposals is None:
            observations_for = (batch, observations)
        return batch

    def actions(current_agent, batch, hidden, contracts, **kwargs):
        native = native_actions(current_agent, batch, hidden, contracts, **kwargs)
        # The class-level hook keeps deep-copied shadow agents bound to themselves.
        if current_agent is not agent or kwargs.get("rng") is not trainer.epsilon_rng:
            return native
        if kwargs.get("proposals") is not None or observations_for is None or observations_for[0] is not batch:
            raise ValueError("EDF collection must receive the current factual observations")
        proposals = native.proposals[0][0]
        scores = native.credit_values["cpu_atom_scores"][0, 0].tolist()
        support = native.credit_values["cpu_support"][0, 0].tolist()
        choices = []
        for current, mask, obs, q, allowed in zip(
                proposals, contracts[0][0], observations_for[1], scores, support, strict=True):
            if current.cpu_queue == mask.cpu_idle_action:
                choices.append(current)
                continue
            atoms = FIXED.best_atoms(mask, q, allowed)
            aligned = replace(current, cpu_frequency=atoms[current.cpu_queue][1])
            task_ids = obs.private_queues.cpu_by_source.head_task_id
            selected, _ = choose_queue(aligned, mask, q, allowed, trainer.config.environment.slot_duration_s,
                                       task_ids, no_table)
            choices.append(current if selected.cpu_queue == current.cpu_queue else selected)
        grid = ((tuple(choices),),)
        changed = sum(before != after for before, after in zip(proposals, choices, strict=True))
        if changed:
            evaluated = native_actions(agent, batch, hidden, contracts, proposals=grid)
            native = replace(evaluated, hidden_out=native.hidden_out, exploration_flags=native.exploration_flags)
            trainer.edf_changes += changed
        if audit is not None:
            audit.append((proposals, native.proposals[0][0], native.active.detach().cpu()))
        return native

    trainer.edf_changes = 0
    stack.enter_context(patch.object(trainer.actor_adapter, "encode_step", new=encode))
    stack.enter_context(patch.object(agent_class, "actions", new=actions))


def identity(config):
    return {"config_sha256": digest(CONFIG), "config_hash": config.config_hash, "base_sha256": digest(BASE),
            "runtime_manifest_sha256": digest(RUNTIME / "manifest.json"), "entry_sha256": digest(Path(__file__)),
            "selector_sha256": digest(SELECTOR), "ablation_sha256": digest(ABLATION), "edf_contract": CONTRACT}


def engineering(config, trainer_module):
    import torch
    from src.models.c_feature_qmix_credit import auxiliary_losses, credit_return_targets
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_recurrent import reconstruct_replay_sequences
    from src.models.qmix_replay import ReplaySequence

    if RECEIPT.exists():
        raise FileExistsError("A preflight receipt already exists")
    torch.set_num_threads(1)
    trainer = trainer_module.QMIXTrainer(config, device="cpu")
    online, target = trainer.learner.online, trainer.learner.target
    before = (state_digest(online.state_dict()), state_digest(target.state_dict()))
    audit = []
    with ExitStack() as stack:
        install_outputs(stack, trainer_module, config)
        install_edf(stack, trainer, audit=audit)
        stack.enter_context(patch.object(trainer.learner, "update", side_effect=AssertionError("Engineering only")))
        stack.enter_context(patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Engineering only")))
        trainer.train(write_checkpoints=False, stop_after_episodes=1)

        changes = 0
        changed_sequence = None
        for seq in trainer.replay.sequences:
            restored = ReplaySequence.from_state(seq.to_state())
            if restored.proposals != seq.proposals or restored.executed != seq.executed:
                raise ValueError("Replay serialization changed the collected actions")
            for offset, (saved, execution) in enumerate(zip(seq.proposals[0], seq.executed, strict=True)):
                slot = seq.first_slot + offset
                native, final, active = audit[slot]
                if saved != final or not torch.equal(seq.active[:, offset], active[:, 0]):
                    raise ValueError("Replay stored the pre-EDF action or inconsistent branch flags")
                for initial, proposal, executed in zip(native, final, execution, strict=True):
                    if initial == proposal:
                        continue
                    if initial.cpu_queue == proposal.cpu_queue or executed["cpu"]["queue_source_uav"] != proposal.cpu_queue:
                        raise ValueError("Execution did not receive EDF's selected queue")
                    if replace(initial, cpu_queue=proposal.cpu_queue, cpu_frequency=proposal.cpu_frequency) != proposal:
                        raise ValueError("EDF modified a non-CPU action")
                    changes += 1
                    changed_sequence = changed_sequence or seq
        if changed_sequence is None or changes != trainer.edf_changes:
            raise ValueError("The engineering episode did not exercise and record EDF changes")
        with torch.no_grad():
            rebuilt, _ = reconstruct_replay_sequences(online, target, (changed_sequence,), trainer.replay)
            seq, = rebuilt
            components, _ = credit_return_targets(online, target, (seq,), trainer.replay,
                                                  trainer.device, config.training.qmix.gamma)
            team, roles = components[0]
            scored = online.agent.actions(seq.actor, seq.hidden, seq.contracts, proposals=seq.proposals)
            aux, _ = auxiliary_losses(online, target, seq, scored, trainer.replay,
                                      config.training.qmix.gamma, roles, trainer.device)
            if not (torch.isfinite(team).all() and torch.isfinite(aux).all()):
                raise ValueError("The archived loss path is incompatible with EDF-collected replay")

    after = (state_digest(online.state_dict()), state_digest(target.state_dict()))
    if before != after or trainer.learner.updates or trainer.learner.optimizer.state:
        raise ValueError("The engineering acceptance mutated weights or optimizer state")
    write_once(RECEIPT, {"status": "PASS", **identity(config), "run_id": config.run_id,
                        "engineering_completed_slots": trainer.steps, "optimizer_updates": 0,
                        "replay_chunks": len(trainer.replay.sequences), "edf_changes_verified": changes,
                        "replay_and_executor_match": True, "existing_loss_forward_passed": True,
                        "output_paths": flat_paths(config)})
    print(f"Verified {changes} EDF changes in {trainer.steps} engineering slots, with zero updates", flush=True)


def formal(config, trainer_module):
    import numpy as np
    import torch
    from src.artifacts import require_artifact_targets_absent

    receipt = read(RECEIPT)
    if receipt["status"] != "PASS" or any(receipt[key] != value for key, value in identity(config).items()):
        raise ValueError("The training inputs differ from the accepted engineering run")
    actual_versions = (platform.python_version(), np.__version__, torch.__version__, torch.version.cuda)
    expected = config.reproducibility
    if actual_versions != (expected.python_version, expected.numpy_version, expected.torch_version, expected.cuda_version):
        raise ValueError("The runtime versions differ from the matched training recipe")
    if config.training.mappo.training_device != "cuda" or not torch.cuda.is_available():
        raise ValueError("The matched 40k configuration requires CUDA")
    paths = flat_paths(config)
    targets = set(checkpoint_paths(config)) | {Path(value) for key, value in paths.items() if key != "checkpoint_directory"}
    require_artifact_targets_absent(tuple(sorted(targets)), group_name=PREFIX)
    write_once(LOGS / f"{PREFIX}_started.json", {"status": "started", "run_id": config.run_id, **identity(config)})
    trainer = trainer_module.QMIXTrainer(config)
    payload = trainer.payload

    def with_edf_marker(kind):
        state = payload(kind)
        state["edf_collection"] = {**identity(config), "queue_changes": trainer.edf_changes}
        return state

    with ExitStack() as stack:
        install_outputs(stack, trainer_module, config)
        install_edf(stack, trainer)
        stack.enter_context(patch.object(trainer, "payload", new=with_edf_marker))
        trainer.train(write_checkpoints=True)
        trainer_module.write_training_artifacts(trainer)
    write_once(LOGS / f"{PREFIX}_completed.json", {"status": "PASS", "run_id": config.run_id,
               "training_steps": trainer.steps, "episodes": trainer.next_episode, "optimizer_updates": trainer.learner.updates,
               "edf_queue_changes": trainer.edf_changes, "checkpoint_sha256": digest(Path(paths["final_checkpoint"])),
               "output_paths": paths, **identity(config)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "train"))
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        raise SystemExit(f"Run this experiment from {ROOT}")
    activate_runtime()
    if args.phase == "prepare":
        write_once(CONFIG, config_document())
        print(f"Prepared {CONFIG.name} for {load_config().run_id}", flush=True)
    else:
        from src.models import qmix_trainer

        config = load_config()
        if args.phase == "smoke":
            engineering(config, qmix_trainer)
        else:
            formal(config, qmix_trainer)
