"""Prepare the B six-UAV D-Shared run and its three frozen CPU policies."""

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
import traceback
from unittest.mock import patch

import b_shared_edf_seed42 as archived


ROOT, LOGS, BASE, RUNTIME = archived.ROOT, archived.LOGS, archived.BASE, archived.RUNTIME
read, digest, write_once = archived.read, archived.digest, archived.write_once
PREFIX = "b_shared_six_uav_b_seed42_40k_20261129"
CONFIG = LOGS / f"{PREFIX}_config.json"
PROTOCOL = LOGS / f"{PREFIX}_protocol.json"
PREFLIGHT = LOGS / f"{PREFIX}_preflight.json"
SCENES = tuple(range(2026120100, 2026120130))
EXPECTED_RADIUS = 525.0


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def configuration():
    from src.config import SCENARIO_DEFAULTS

    document = read(BASE)
    env = document["environment"]
    defaults = SCENARIO_DEFAULTS["medium"]
    old_mean = math.fsum(env["arrival_probabilities"]) / env["uav_count"]
    medium = defaults["arrival_probabilities"]
    factor = old_mean / (math.fsum(medium) / len(medium))
    env.update(
        uav_count=defaults["uav_count"],
        arrival_probabilities=[round(probability * factor, 8) for probability in medium],
        profile_assignment=defaults["profile_assignment"],
        profile_perturbations=defaults["profile_perturbations"],
    )
    document["output"] = {
        "logs_dir": "logs", "plots_dir": "plots", "dashboard_logs_dir": "logs",
        "snapshot_filename": f"{PREFIX}_config_snapshot.yaml",
        "raw_metrics_filename": f"{PREFIX}_episodes.jsonl",
        "aggregate_metrics_filename": f"{PREFIX}_aggregate_metrics.json",
    }
    return document


def protocol():
    from b_shared_six_uav_eval import ARMS
    from src.env.randomness import derive_training_episode_seed

    train_seeds = {derive_training_episode_seed(42, episode) for episode in range(80)}
    if set(SCENES) & train_seeds:
        raise ValueError("Evaluation scenarios overlap the training episodes")
    files = (
        Path(__file__), Path(archived.__file__), BASE, RUNTIME / "manifest.json",
        ROOT / "src/diagnostics/b_shared_six_uav_eval.py", ROOT / "src/diagnostics/b_cpu_queue_rules.py",
        ROOT / "src/diagnostics/cpu_edf_factorial.py", ROOT / "src/diagnostics/lw_shared_cpu_wait_risk.py",
        ROOT / "src/evaluation/cfc_qmix_complexity.py", ROOT / "src/diagnostics/b_cpu_matched_edf.py",
    )
    return {
        "condition": "six-UAV B", "training_seed": 42, "training_steps": 40_000, "training_episodes": 80,
        "from_scratch": True, "training_cpu_selection": "native D-Shared actions",
        "within_queue_ordering": "existing environment EDF",
        "arrival_probabilities": configuration()["environment"]["arrival_probabilities"],
        "arrival_design": "normalize medium's relative per-UAV arrivals to the audited four-UAV B mean",
        "candidate_neighbor_radius_m": EXPECTED_RADIUS, "shadowing_correlation_distance_m": 50.0,
        "evaluation_seeds": list(SCENES), "evaluated_episodes": len(SCENES) * len(ARMS),
        "evaluation_arms": list(ARMS), "training_updates_in_evaluation": 0, "exploration_in_evaluation": False,
        "margin_only": "frozen CPU override, alternative peak compute margin 0–10 slots inclusive, EDF order",
        "both_overrides": "preserve native idle and highest-rated legal frequency of the selected queue",
        "timing": "single-thread CPU observational tensorization, action selection and optional CPU override for all six UAVs",
        "timing_warmup_slots_per_episode": 10, "bootstrap_seed": 20261129, "bootstrap_draws": 10000,
        "interval_scope": "paired scene bootstrap conditional on the single seed42 checkpoint",
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in files},
    }


def register():
    from src.artifacts import atomic_write_text_group

    def document(value):
        return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    atomic_write_text_group(((CONFIG, document(configuration())), (PROTOCOL, document(protocol()))),
                            group_name="six-UAV B registration")
    print("Registered one 40k training and 90 paired frozen evaluations", flush=True)


def inputs():
    from src.config import load_run_config

    plan = read(PROTOCOL)
    if plan != protocol() or read(CONFIG) != configuration():
        raise ValueError("Six-UAV configuration, protocol or pinned sources changed")
    original, config = map(load_run_config, (BASE, CONFIG))
    recorded = read(LOGS / "experiment_batches.json")["runs"]["d_shared_seed42"]
    if (original.config_hash != recorded["config_hash"] or config.training != original.training
            or config.action != original.action or config.reward != original.reward
            or config.reproducibility != original.reproducibility or config.seed != original.seed
            or config.scenario_id != original.scenario_id or config.mode != "rl"):
        raise ValueError("The six-UAV run must retain the source D-Shared training recipe")
    env = config.environment
    if ((env.uav_count, env.episode_horizon, env.slot_duration_s, env.shadowing_correlation_distance_m,
         env.candidate_neighbor_radius_m) != (6, 500, 0.02, 50.0, EXPECTED_RADIUS)
            or not math.isclose(math.fsum(env.arrival_probabilities), 0.36)
            or config.training.qmix.c_feature_backbone_mode != "shared_single_v1"):
        raise ValueError("The registered six-UAV B environment or shared backbone changed")
    expected_env = replace(original.environment, uav_count=env.uav_count, arrival_probabilities=env.arrival_probabilities,
                           profile_assignment=env.profile_assignment, profile_perturbations=env.profile_perturbations)
    if env != expected_env:
        raise ValueError("The scale configuration changed unrelated environment fields")
    return config, plan


def identity(config):
    return {"config_sha256": digest(CONFIG), "protocol_sha256": digest(PROTOCOL), "config_hash": config.config_hash}


def check_training_device(config):
    import numpy as np
    import torch

    versions = (platform.python_version(), np.__version__, torch.__version__, torch.version.cuda)
    repro = config.reproducibility
    if versions != (repro.python_version, repro.numpy_version, repro.torch_version, repro.cuda_version):
        raise ValueError("Python, NumPy or Torch/CUDA differ from the source configuration")
    if config.training.mappo.training_device != "cuda" or not torch.cuda.is_available():
        raise ValueError("The registered training recipe requires CUDA")


def engineering(config, plan):
    import torch
    from b_shared_six_uav_eval import evaluation_runner, publish, run_group
    from src.models import qmix_trainer
    from src.models.c_feature_qmix_credit import auxiliary_losses, credit_return_targets
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_recurrent import reconstruct_replay_sequences

    if PREFLIGHT.exists():
        raise FileExistsError("The engineering acceptance already exists")
    check_training_device(config)
    torch.set_num_threads(1)
    slots = 64
    q = replace(config.training.qmix, max_training_episodes=1, max_training_environment_steps=slots,
                checkpoint_interval_steps=slots)
    short = replace(config, environment=replace(config.environment, episode_horizon=slots),
                    training=replace(config.training, qmix=q))
    trainer = qmix_trainer.QMIXTrainer(short)
    online, target = trainer.learner.online, trainer.learner.target
    before = (state_digest(online.state_dict()), state_digest(target.state_dict()))
    with (patch.object(trainer.learner, "update", side_effect=AssertionError("Engineering cannot optimize")),
          patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Engineering cannot optimize"))):
        trainer.train(write_checkpoints=False, stop_after_episodes=1)
        with torch.no_grad():
            rebuilt, _ = reconstruct_replay_sequences(online, target, (trainer.replay.sequences[0],), trainer.replay)
            sequence, = rebuilt
            components, _ = credit_return_targets(online, target, (sequence,), trainer.replay, trainer.device, q.gamma)
            team, roles = components[0]
            scored = online.agent.actions(sequence.actor.to(trainer.device), sequence.hidden.to(trainer.device),
                                          sequence.contracts, proposals=sequence.proposals)
            prediction = online.mixer(scored.utilities, sequence.state.to(trainer.device))
            auxiliary, _ = auxiliary_losses(online, target, sequence, scored, trainer.replay, q.gamma, roles, trainer.device)
            if not all(torch.isfinite(value).all() for value in (prediction, team, auxiliary)):
                raise ValueError("The six-UAV replay and learner returned non-finite targets")
    if (before != (state_digest(online.state_dict()), state_digest(target.state_dict()))
            or trainer.learner.updates or trainer.learner.optimizer.state or trainer.steps != slots):
        raise ValueError("Engineering must leave both networks, optimizer and update count untouched")

    with NamedTemporaryFile(prefix="six_uav_engineering_", suffix=".pt", delete_on_close=False) as temp:
        temp.write(qmix_trainer.checkpoint_bytes(trainer.payload("final")))
        temp.close()
        # All persistence from this one engineering scene is confined to the temporary file.
        scene = 72610942
        screen, runner, contract = evaluation_runner(short, Path(temp.name), (scene,))
        actor = state_digest(runner.agent.state_dict())
        results = run_group(screen, runner, contract, scene, plan["timing_warmup_slots_per_episode"])
        if state_digest(runner.agent.state_dict()) != actor:
            raise ValueError("Engineering evaluation updated the frozen six-UAV network")
        with patch("src.artifacts.atomic_write_text_group") as capture:
            publish(screen, {scene: results}, plan, short, {"scope": "engineering"}, output)
            if capture.call_count != 1:
                raise ValueError("Engineering must exercise the paired summary writer exactly once")
    write_once(PREFLIGHT, {"status": "PASS", **identity(config), "run_id": config.run_id,
                          "engineering_slots": slots, "engineering_evaluation_arms": list(results),
                          "optimizer_updates": 0, "replay_chunks": len(trainer.replay.sequences),
                          "learner_forward_passed": True, "gpu": torch.cuda.get_device_name(0)})
    print("Six-UAV CUDA collection, replay/loss forward and three CPU frozen arms passed with zero updates", flush=True)


def train(config):
    from src.artifacts import require_artifact_targets_absent
    from src.models import qmix_trainer

    receipt = read(PREFLIGHT)
    expected = identity(config)
    if receipt["status"] != "PASS" or any(receipt[key] != value for key, value in expected.items()):
        raise ValueError("The six-UAV training inputs differ from preflight")
    check_training_device(config)
    with patch.object(archived, "PREFIX", PREFIX):
        paths = archived.flat_paths(config)
        artifacts = {Path(value) for key, value in paths.items() if key != "checkpoint_directory"}
        targets = set(archived.checkpoint_paths(config)) | artifacts | {output("started.json"), output("completed.json")}
        require_artifact_targets_absent(tuple(sorted(targets)), group_name=PREFIX)
        write_once(output("started.json"), {"status": "started", "run_id": config.run_id, **expected})
        trainer = qmix_trainer.QMIXTrainer(config)
        with ExitStack() as stack:
            archived.install_outputs(stack, qmix_trainer, config)
            trainer.train(write_checkpoints=True)
            qmix_trainer.write_training_artifacts(trainer)
    if (trainer.steps, trainer.next_episode) != (40_000, 80) or trainer.learner.updates <= 0:
        raise ValueError("The final run did not finish the registered training budget")
    write_once(output("completed.json"), {"status": "PASS", "run_id": config.run_id, **expected,
               "training_steps": trainer.steps, "episodes": trainer.next_episode, "optimizer_updates": trainer.learner.updates,
               "checkpoint_sha256": digest(Path(paths["final_checkpoint"])), "output_paths": paths})
    print("Six-UAV B training completed; starting the registered frozen evaluation next", flush=True)


def evaluate(config, plan):
    from b_shared_six_uav_eval import evaluate as frozen_evaluate

    info = read(output("completed.json"))
    expected = identity(config)
    checkpoint = output("final.pt")
    if (info["status"], info["training_steps"], info["episodes"]) != ("PASS", 40_000, 80) or any(
            info[key] != value for key, value in expected.items()) or digest(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Frozen evaluation requires the accepted six-UAV final checkpoint")
    frozen_evaluate(plan, config, checkpoint, {**expected, "checkpoint_sha256": info["checkpoint_sha256"]}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "preflight", "run", "evaluate"))
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error(f"Run from {ROOT}")
    archived.activate_runtime()
    if args.phase == "register":
        register()
        return
    config, plan = inputs()
    if args.phase == "preflight":
        engineering(config, plan)
        return
    if args.phase == "evaluate":
        evaluate(config, plan)
        return
    log_path = output("execution.log")
    with log_path.open("x", encoding="utf-8", buffering=1) as stream:
        print(f"Progress will be written to {log_path}", flush=True)
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                train(config)
                evaluate(config, plan)
            except Exception:
                traceback.print_exc()
                raise


if __name__ == "__main__":
    main()
