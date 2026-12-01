"""Schedule the approved serial LW seed42 CFC-QMIX training campaign."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

from .d_lr_campaign import (
    ROOT, STAGES, CampaignState, digest, parse_resume_check, publish, read_json, run_logged, utc_now, workspace_path,
)


PROFILE = ROOT / "experiments/complexity/cfc-qmix/lw-seed42-40k.json"
SCREEN_PROFILE = ROOT / "experiments/complexity/cfc-qmix/frozen-screen-v1.json"
OUTPUT_KINDS = ("logs", "plots", "dashboard_logs")
MODELS = (
    ("D-Shared", "shared", "shared_single_v1"),
    ("D", "d", "dual_private_v1"),
    ("D-Fixed", "fixed", "dual_main_to_route_fixed_v1"),
)
LAUNCH_DELAY_SECONDS = 7200
REPORT_INTERVAL_SECONDS = 3600


def load_protocol():
    from ..evaluation.cfc_qmix_complexity import CONDITIONS, SCREEN_SEEDS

    plan = read_json(PROFILE)
    actual_models = tuple((row["label"], row["key"], row["backbone"]) for row in plan["models"])
    if (plan["schema"], plan["seed"], plan["uav_count"], plan["scenario_id"],
            plan["episode_horizon"], tuple(plan["stage_steps"]), tuple(plan["evaluation_seeds"]),
            tuple(plan["evaluation_conditions"]), actual_models) != (
                "cfc_qmix_lw_training.v1", 42, 4, "remote_stress_v2", 500, STAGES, SCREEN_SEEDS,
                ("LW", "B", "L"), MODELS,
            ):
        raise ValueError("The campaign must match the authorized LW matrix")
    if {key: plan[key] for key in CONDITIONS["LW"]} != CONDITIONS["LW"]:
        raise ValueError("LW pressure values differ from the verified frozen screen")
    return plan


def output_root(batch_id, folder="logs"):
    if not re.fullmatch(r"lw-[a-z0-9][a-z0-9-]{0,29}", batch_id):
        raise ValueError("Batch ID must begin with lw- and contain only lowercase letters, digits or hyphens")
    return workspace_path(f"{folder}/complexity/cfc-qmix/{batch_id}")


def stage_configs(batch_id, plan):
    from ..config import load_run_config
    from ..models.qmix_continuation import validate_budget_extension

    stages = []
    reference = {}
    for model in plan["models"]:
        profile = workspace_path(model["profile"])
        base = load_run_config(profile)
        prior = None
        for step in STAGES:
            overrides = {
                "environment.arrival_probabilities": plan["arrival_probabilities"],
                "environment.shadowing_correlation_distance_m": float(plan["shadowing_correlation_distance_m"]),
                "training.qmix.max_training_environment_steps": step,
                "training.qmix.max_training_episodes": step // plan["episode_horizon"],
                "evaluation.evaluation_seeds": plan["evaluation_seeds"],
            }
            for folder in OUTPUT_KINDS:
                directory = output_root(batch_id, folder) / model["key"] / f"{step // 1000}k"
                overrides[f"output.{folder}_dir"] = directory.relative_to(ROOT).as_posix()
            args = ["main.py", "--config", model["profile"], "--seed", "42"]
            for field, value in overrides.items():
                setting = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
                args.extend(("--set", f"{field}={setting}"))
            config = load_run_config(profile, cli_overrides={**overrides, "seed": 42})
            settings = config.resolved_dict()
            architecture = config.training.qmix.c_feature_backbone_mode
            settings["training"]["qmix"].pop("c_feature_backbone_mode", None)
            if architecture != model["backbone"] or config.training.mappo.training_device != "cuda":
                raise ValueError("Unexpected training backbone or device")
            for folder in OUTPUT_KINDS:
                settings["output"].pop(f"{folder}_dir")
            if reference.setdefault(step, settings) != settings:
                raise ValueError("An effective scientific setting differs across the three models")
            if (base.environment.uav_count, base.environment.episode_horizon, base.scenario_id,
                    config.method_id, config.seed, config.mode, config.training.formal_rl_enabled) != (
                        4, 500, "remote_stress_v2", "c_feature_credit_qmix", 42, "rl", True,
                    ):
                raise ValueError("A base profile is outside the authorized formal RL contract")
            q = config.training.qmix
            if (q.c_feature_optimizer_mode, q.route_event_supervision_mode, q.tx_pair_supervision_mode,
                    q.responsibility_td_supervision_mode) != (
                        "legacy_route_scaled_v1", "event_q_on_v1", "paired_q_on_v1", "responsibility_td_on_v1",
                    ):
                raise ValueError("Shared supervision or optimizer contract changed")
            if prior is not None:
                validate_budget_extension(prior, config)
            stages.append((model, step, config, args))
            prior = config
    return stages


def training_inputs(plan):
    from ..models.qmix_trainer import implementation_fingerprints

    orchestrators = (
        Path(__file__), ROOT / "main.py", ROOT / "src/cli.py", ROOT / "src/models/qmix_continuation.py",
        ROOT / "src/training/qmix_handlers.py", ROOT / "src/training/d_main_to_route_campaign.py",
        ROOT / "src/training/d_lr_campaign.py", ROOT / "src/evaluation/cfc_qmix_complexity.py",
        ROOT / "src/evaluation/qmix_runner.py", ROOT / "src/evaluation/cfc_qmix_lw_report.py",
        ROOT / "src/evaluation/metrics.py", ROOT / "src/evaluation/runner.py",
        PROFILE, SCREEN_PROFILE, *(ROOT / row["profile"] for row in plan["models"]),
    )
    return {
        **implementation_fingerprints(),
        **{path.relative_to(ROOT).as_posix(): digest(path) for path in orchestrators},
    }


def stage_entry(model, steps, config, args):
    return {
        "model": model["label"], "model_key": model["key"], "target_steps": steps,
        "config_hash": config.config_hash, "run_id": config.run_id, "arguments": args,
        "checkpoint": config.artifact_paths()["final_checkpoint"],
    }


def cuda_check():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    probe = torch.arange(4, device="cuda")
    if probe.sum().item() != 6:
        raise RuntimeError("CUDA computation probe failed")
    free, total = torch.cuda.mem_get_info()
    return {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "torch": str(torch.__version__),
            "free_bytes": free, "total_bytes": total}


def gpu_idle():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20, check=True,
    )
    if any(line.strip().isdigit() for line in result.stdout.splitlines()):
        raise RuntimeError("A CUDA compute process is active; refusing concurrent LW training")


def preflight_models(stages):
    import torch
    from ..env.environment import U2UMECEnvironment
    from ..env.randomness import derive_training_episode_seed
    from ..models.qmix_trainer import QMIXTrainer, episode_config

    torch.set_num_threads(1)
    torch.manual_seed(42)
    proofs = {}
    for model, step, config, _ in stages:
        if step != STAGES[0]:
            continue
        trainer = QMIXTrainer(config)
        if trainer.steps or trainer.learner.updates or trainer.learner.optimizer.state:
            raise ValueError("Fresh QMIX construction already carries training state")
        env = U2UMECEnvironment(episode_config(config, 0))
        observations = env.reset().observations
        actor = trainer.actor_adapter.encode_step(observations, device=trainer.device, episode_start=True)
        contracts = ((tuple(obs.action_masks for obs in observations),),)
        agent = trainer.learner.online.agent
        hidden = agent.initial_hidden()
        actions = agent.actions(actor, hidden, contracts)
        if not torch.isfinite(actions.utilities).all() or not torch.isfinite(actions.hidden_out).all():
            raise ValueError("Nonfinite LW CUDA action values or recurrent state")
        actions.utilities.sum().backward()
        gradients = [parameter.grad for parameter in agent.parameters() if parameter.grad is not None]
        if not gradients or any(not torch.isfinite(value).all() for value in gradients):
            raise ValueError("Missing or nonfinite LW CUDA gradients")
        next_slot = env.step(actions.proposals[0][0])
        env.assert_invariants()
        if next_slot.terminated or next_slot.truncated or trainer.learner.optimizer.state:
            raise ValueError("Engineering probe changed optimizer state or did not step the environment")
        proofs[model["label"]] = {
            "status": "PASS", "engineering_slots": 1, "optimizer_updates": 0,
            "environment_seed": derive_training_episode_seed(config.seed, 0),
            "finite_gradient_tensors": len(gradients), "hidden_dimension": hidden.shape[-1],
        }
        del actions, gradients, agent, trainer, actor, hidden, env, next_slot
        torch.cuda.empty_cache()
    return proofs


def prepare(batch_id):
    batch = output_root(batch_id)
    plan = load_protocol()
    if any(output_root(batch_id, kind).exists() for kind in OUTPUT_KINDS):
        raise FileExistsError(f"Batch already exists: {batch_id}")
    stages = stage_configs(batch_id, plan)
    gpu_idle()
    cuda = cuda_check()
    disk = shutil.disk_usage(ROOT).free
    if disk < 30 * 2**30:
        raise RuntimeError("Insufficient space for three full checkpoint chains")
    models = preflight_models(stages)
    ready = datetime.now(timezone.utc)
    proof = {
        "schema": "cfc_qmix_lw_preflight.v1", "status": "PASS",
        "batch_id": batch_id, "ready_utc": ready.isoformat(),
        "not_before_utc": (ready + timedelta(seconds=LAUNCH_DELAY_SECONDS)).isoformat(),
        "cuda": cuda, "disk_free_bytes": disk, "fresh_model_probes": models,
        "source_sha256": training_inputs(plan),
        "stages": [stage_entry(*row) for row in stages],
        "planned_factual_training_steps": 120000,
        "evaluation_seeds": plan["evaluation_seeds"], "evaluation_conditions": plan["evaluation_conditions"],
    }
    batch.mkdir(parents=True, exist_ok=False)
    publish(batch / "preflight.json", proof)
    print(json.dumps({key: proof[key] for key in ("status", "ready_utc", "not_before_utc", "cuda",
                                                 "fresh_model_probes")}, indent=2), flush=True)


def hourly_records(state, destination):
    def watch():
        while not state.stop.wait(REPORT_INTERVAL_SECONDS):
            snapshot = read_json(state.path)
            accepted = snapshot["accepted_total_steps"]
            extra = (max(0, snapshot["known_completed_steps"] - snapshot["stage_start_steps"])
                     if snapshot["phase"] in {"training", "validating_checkpoint"} else 0)
            report = {"recorded_at_utc": utc_now(), "factual_progress_steps": accepted + extra, **snapshot}
            with destination.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
    thread = threading.Thread(target=watch, daemon=True, name="hourly-progress")
    thread.start()
    return thread


def wait_for_launch(proof):
    ready = datetime.fromisoformat(proof["ready_utc"])
    deadline = datetime.fromisoformat(proof["not_before_utc"])
    if deadline - ready != timedelta(seconds=LAUNCH_DELAY_SECONDS):
        raise ValueError("The registered launch delay is not two hours")
    while (remaining := (deadline - datetime.now(timezone.utc)).total_seconds()) > 0:
        time.sleep(min(remaining, 30))


def guard_sleep():
    import ctypes
    import sys

    if sys.platform == "win32":
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    return False


def release_sleep_guard():
    import ctypes

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def run_campaign(batch_id):
    import os
    from .d_main_to_route_campaign import validate_stage

    batch = output_root(batch_id)
    proof = read_json(batch / "preflight.json")
    plan = load_protocol()
    stages = stage_configs(batch_id, plan)
    if (proof["status"] != "PASS" or proof["batch_id"] != batch_id
            or proof["stages"] != [stage_entry(*row) for row in stages]
            or proof["source_sha256"] != training_inputs(plan)):
        raise ValueError("Configuration or source differs from the completed preflight")
    with (batch / "launch.claim").open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    sleep_guard = guard_sleep()
    state_path = batch / "run_state.json"
    publish(state_path, {
        "status": "scheduled", "phase": "waiting_for_start", "batch_id": batch_id,
        "supervisor_pid": os.getpid(), "active_child_pid": None,
        "ready_utc": proof["ready_utc"], "not_before_utc": proof["not_before_utc"],
        "sleep_guard_active": sleep_guard, "completed_stages": [], "known_completed_steps": 0,
        "accepted_total_steps": 0,
    })
    state = CampaignState(state_path)
    state.start()
    hourly = None
    try:
        wait_for_launch(proof)
        if proof["source_sha256"] != training_inputs(plan):
            raise ValueError("Inputs changed during the two-hour delay")
        gpu_idle()
        state.update(status="running", phase="training_preflight", launched_at_utc=utc_now())
        hourly = hourly_records(state, batch / "hourly_progress.jsonl")
        previous, completed, finals = None, [], {}
        for model, step, config, args in stages:
            if proof["source_sha256"] != training_inputs(plan):
                raise ValueError("Campaign inputs changed after launch")
            output = batch / model["key"] / f"{step // 1000}k"
            if any(workspace_path(getattr(config.output, f"{folder}_dir")).exists()
                   for folder in OUTPUT_KINDS):
                raise FileExistsError(f"Existing output for {model['label']} at {step}")
            if step == STAGES[0]:
                previous = None
            known_steps = previous["factual_steps"] if previous else 0
            state.update(phase="resume_check" if previous else "fresh_training", model=model["label"],
                         target_steps=step, stage_start_steps=known_steps,
                         known_completed_steps=known_steps, known_completed_epochs=known_steps // 500,
                         last_episode_reward=None, last_episode_completed=None, last_episode_generated=None,
                         last_loss=None, active_console=None,
                         optimizer_updates=previous["optimizer_updates"] if previous else 0)
            if previous:
                checkpoint = workspace_path(previous["checkpoint_path"])
                if digest(checkpoint) != previous["checkpoint_sha256"]:
                    raise ValueError("The preceding checkpoint changed before continuation")
                args = [*args, "--resume-from", str(checkpoint), "--extend-training-budget"]
                output_log = run_logged([*args, "--check-resume"], output / "resume_check.log", state)
                publish(output / "resume_check.json", parse_resume_check(
                    output_log, source_steps=known_steps, source_updates=previous["optimizer_updates"],
                    target_steps=step,
                ))
            state.update(phase="training", launch_arguments=args)
            result = run_logged(args, output / "train.log", state, config=config)
            if "status=completed" not in result:
                raise RuntimeError(f"Missing successful training completion marker: {output}")
            state.update(phase="validating_checkpoint")
            final = workspace_path(config.artifact_paths()["final_checkpoint"])
            receipt = validate_stage(config, final, step, previous)
            previous = {"model": model["label"], "initialization": "fresh" if step == STAGES[0] else "full_state",
                        "training_arguments": args, **receipt}
            receipt_path = output / "validation.json"
            publish(receipt_path, previous)
            completed.append(str(receipt_path))
            if step == STAGES[-1]:
                finals[model["label"]] = previous
            state.update(phase="stage_accepted", accepted_total_steps=len(completed) * STAGES[0],
                         completed_stages=completed)
            print(f"{model['label']} {step}: PASS", flush=True)
        publish(batch / "final_checkpoints.json", finals)
        state.update(phase="frozen_evaluation", active_child_pid=None)
        from ..evaluation.cfc_qmix_lw_report import finish_campaign
        finish_campaign(batch_id, plan, finals, state)
        state.update(status="completed", phase="completed")
    except BaseException as exc:
        state.update(status="failed", phase="failed", error=str(exc))
        raise
    finally:
        state.close()
        if hourly is not None:
            hourly.join(timeout=2)
        if sleep_guard:
            release_sleep_guard()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.batch_id)
    else:
        run_campaign(args.batch_id)


if __name__ == "__main__":
    main()
