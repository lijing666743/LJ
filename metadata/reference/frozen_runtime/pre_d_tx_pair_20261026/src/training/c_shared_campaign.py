"""Authorized seed42 C-Shared staged training/evaluation supervisor.

Uses one immutable40k scientific configuration. Intermediate stages pause on
real PERIODIC_RESUME checkpoints and preserve the pending PPO rollout.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from itertools import zip_longest
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
STAGES = (8000, 16000, 24000, 32000, 40000)
PROGRESS = re.compile(
    r"CA-GAT-MAPPO progress: episode=(\d+)/(\d+), collected_transitions=(\d+)/(\d+), "
    r"ppo_updates=(\d+), episode_reward=([^,]+), completion_count=([^,]+), "
    r"expiration_count=([^,]+), actor_loss=([^,]+), critic_loss=([^,]+)"
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def workspace_path(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT) or any(
        part.lower() in {".agents", "knowledge", ".git"}
        for part in path.relative_to(ROOT).parts
    ):
        raise ValueError("campaign path must remain in unprotected workspace")
    return path


def publish(path, data):
    path = workspace_path(path)
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != raw:
            raise FileExistsError("existing campaign evidence differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw)


def source_fingerprints():
    paths = [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def validate_campaign_config(config):
    m = config.training.mappo
    if (
        config.mode != "rl" or config.method_id != "ca_gat_mappo"
        or config.seed != 42 or m.c_feature_backbone_mode != "shared_single_v1"
        or m.training_device != "cuda" or m.max_environment_transitions != 40000
        or m.max_training_episodes != 80 or config.environment.episode_horizon != 500
        or m.rollout_length_slots != 256 or m.checkpoint_interval_steps != 4000
        or tuple(config.evaluation.evaluation_seeds) != (1042, 1043, 1044, 1045, 1046)
        or config.evaluation.update_network
    ):
        raise ValueError("campaign must match authorized C shared seed42 CUDA40k protocol")
    for value in (config.output.logs_dir, config.output.plots_dir, config.output.dashboard_logs_dir):
        path = workspace_path(value)
        if "ablations/c_shared_backbone/seed42/40k" not in path.as_posix():
            raise ValueError("campaign output is not the isolated C shared seed42 path")


def check_preflight(config, config_path, audit):
    validate_campaign_config(config)
    proof = read_json(audit / "01_preflight.json")
    if (
        proof.get("status") != "PASS" or proof.get("config_hash") != config.config_hash
        or proof.get("config_file_sha256") != digest(config_path)
        or proof.get("implementation_source_sha256") != source_fingerprints()
    ):
        raise ValueError("C shared engineering/preflight/source identity is not PASS")
    for name in ("engineering_validation", "cuda_validation", "default_regression"):
        if proof.get(name) != "PASS":
            raise ValueError("missing actual validation gate: " + name)
    from ..frozen_d_shared_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    return proof


def finite_tensors(value, path="checkpoint"):
    import torch
    count = 0
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("nonfinite checkpoint tensor: " + path)
        return 1
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite checkpoint scalar: " + path)
    if isinstance(value, dict):
        for key, item in value.items():
            count += finite_tensors(item, path + "." + str(key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            count += finite_tensors(item, path + "." + str(index))
    return count


def validate_training_csv(path, *, episodes, updates, update_epochs, raw_path=None, config=None):
    """The dashboard contains episode, PPO-epoch and passive telemetry rows."""
    encoded = {"branch_activity_matrix", "agent_value_mean", "agent_td_residual_mean",
        "agent_advantage_mean", "agent_return_mean", "route_category_agent_advantage_mean", "per_head_critic_loss"}
    counts = {"total_rows": 0, "episode_rows": 0, "ppo_epoch_rows": 0}
    raw_stream = Path(raw_path).open(encoding="utf-8") if raw_path else None
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            csv_rows = csv.DictReader(stream)
            pairs = zip_longest(csv_rows, (json.loads(line) for line in raw_stream if line.strip())) if raw_stream else ((row, None) for row in csv_rows)
            for row, raw in pairs:
                if row is None or (raw_stream is not None and raw is None):
                    raise ValueError("final JSONL/CSV row count differs")
                counts["total_rows"] += 1
                if raw is not None:
                    if set(row) != set(raw):
                        raise ValueError("final JSONL/CSV fields differ")
                    for key, value in raw.items():
                        if isinstance(value, (dict, list)):
                            parsed = json.loads(row[key]) if key in encoded else ast.literal_eval(row[key])
                            equal = json.loads(json.dumps(parsed, ensure_ascii=False)) == value
                        else:
                            equal = row[key] == ("" if value is None else str(value))
                        if not equal:
                            raise ValueError("final JSONL/CSV value differs: " + key)
                if config is not None and (row["run_id"] != config.run_id or row["config_hash"] != config.config_hash or int(row["seed"]) != config.seed):
                    raise ValueError("final training row identity differs")
                if row["record_type"] == "episode":
                    if int(row["episode_index"]) != counts["episode_rows"]:
                        raise ValueError("final CSV episode order differs")
                    counts["episode_rows"] += 1
                elif row["record_type"] == "ppo_epoch":
                    index = counts["ppo_epoch_rows"]
                    if (int(row["update_index"]), int(row["ppo_epoch_index"])) != divmod(index, update_epochs):
                        raise ValueError("final CSV PPO-epoch order differs")
                    if any(not math.isfinite(float(row[key])) for key in ("loss", "actor_loss", "critic_loss")):
                        raise ValueError("nonfinite final CSV PPO loss")
                    counts["ppo_epoch_rows"] += 1
    finally:
        if raw_stream is not None:
            raw_stream.close()
    if counts["episode_rows"] != episodes or counts["ppo_epoch_rows"] != updates * update_epochs:
        raise ValueError("final CSV episode/PPO-epoch coverage differs")
    return {**counts, "json_csv_exact": raw_path is not None}


def validate_training_stage(config, step, *, previous_checkpoint=None):
    from ..config import CHECKPOINT_KIND_FINAL_COMPLETED, CHECKPOINT_KIND_PERIODIC_RESUME
    from ..env.randomness import derive_training_episode_seed
    from ..models.ca_gat_mappo_checkpoint import load_checkpoint_payload
    m = config.training.mappo
    final = step == m.max_environment_transitions
    checkpoint = Path(config.artifact_paths()["checkpoint_directory"]) / (
        "final.pt" if final else f"step_{step}.pt"
    )
    data = load_checkpoint_payload(checkpoint)
    state = data["training_state"]
    expected_updates = step // m.rollout_length_slots
    expected = {
        "collected_environment_transitions": step,
        "completed_episodes": step // config.environment.episode_horizon,
        "ppo_update_count": expected_updates,
        "optimized_transitions": expected_updates * m.rollout_length_slots,
        "active_rollout_length": 0 if final else step % m.rollout_length_slots,
        "unused_final_tail_transitions": step % m.rollout_length_slots if final else 0,
        "training_complete": final,
    }
    if data["config_hash"] != config.config_hash:
        raise ValueError("training checkpoint config identity differs")
    kind = CHECKPOINT_KIND_FINAL_COMPLETED if final else CHECKPOINT_KIND_PERIODIC_RESUME
    if data["checkpoint_kind"] != kind or any(state[k] != v for k, v in expected.items()):
        raise ValueError("checkpoint factual/PPO/pending-tail accounting differs")
    diagnostics = data["diagnostics_state"]
    history, updates = diagnostics["episode_history"], diagnostics["ppo_update_history"]
    if len(history) != expected["completed_episodes"] or len(updates) != expected_updates:
        raise ValueError("persisted episode/update history length differs")
    for index, episode in enumerate(history):
        if (
            episode["episode_index"] != index or not episode["completed_boundary"]
            or episode["environment_seed"] != derive_training_episode_seed(config.seed, index)
        ):
            raise ValueError("training episode seed/boundary sequence differs")
    actor = data["model_state"]["actor"]
    private = ("route_self_encoder.", "route_public_encoder.", "route_graph_encoder.", "route_gru.")
    if any(name.startswith(private) for name in actor):
        raise ValueError("shared actor retained a private Route encoder")
    for name in ("actor_adam", "critic_adam"):
        if not data["optimizer_state"][name]["state"]:
            raise ValueError("actual Adam state is empty")
    tensor_count = finite_tensors({
        "model": data["model_state"], "optimizer": data["optimizer_state"],
        "pending": data["active_rollout_state"],
    })
    for transition in data["active_rollout_state"]["ordered_transitions"]:
        if transition["hidden_in"].shape[-1] != m.gru_hidden_dimension:
            raise ValueError("persisted rollout did not use a single recurrent lane")
    previous_exact = None
    artifact_summary = None
    if previous_checkpoint is not None:
        parent = load_checkpoint_payload(previous_checkpoint)
        old = parent["diagnostics_state"]
        if history[:len(old["episode_history"])] != old["episode_history"]:
            raise ValueError("resumed episode history changed")
        if updates[:len(old["ppo_update_history"])] != old["ppo_update_history"]:
            raise ValueError("resumed PPO history changed")
        previous_exact = True
    if not final:
        if Path(config.artifact_paths()["final_checkpoint"]).exists():
            raise ValueError("paused stage unexpectedly wrote final checkpoint")
        pause = read_json(checkpoint.parent.parent / f"periodic_pause_{step}.json")
        if pause["training_state"] != state or pause["final_artifacts_written"]:
            raise ValueError("periodic pause receipt differs from actual checkpoint")
    else:
        for key in ("config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png"):
            path = config.artifact_paths().get(key)
            if path is None or not Path(path).is_file():
                raise ValueError("final training artifact missing: " + key)
        aggregate = read_json(config.artifact_paths()["aggregate_metrics"])
        if not all(aggregate["checks"].values()):
            raise ValueError("final training aggregate checks failed")
        if (aggregate["run_id"] != config.run_id or aggregate["seed"] != config.seed
                or aggregate["method_id"] != config.method_id):
            raise ValueError("final training aggregate identity differs")
        for name, expected_value in {
            "total_environment_transitions": step,
            "optimized_transitions": expected["optimized_transitions"],
            "unused_final_tail_transitions": expected["unused_final_tail_transitions"],
            "completed_episode_count": expected["completed_episodes"],
            "ppo_update_count": expected_updates,
        }.items():
            if aggregate["training"][name] != expected_value:
                raise ValueError("final aggregate/checkpoint counter differs: " + name)
        artifact_summary = validate_training_csv(config.artifact_paths()["dashboard_csv"],
            episodes=expected["completed_episodes"], updates=expected_updates,
            update_epochs=m.update_epochs, raw_path=config.artifact_paths()["raw_metrics"], config=config)
        from PIL import Image
        with Image.open(config.artifact_paths()["dashboard_png"]) as image:
            image.load()
            if image.width < 100 or image.height < 100:
                raise ValueError("final dashboard is not a usable image")
    return {
        "schema": "c_shared_training_stage_validation.v1", "status": "PASS",
        "config_hash": config.config_hash, "training_steps": step, "checkpoint_kind": kind,
        "source_checkpoint": str(checkpoint.resolve()), "source_checkpoint_sha256": digest(checkpoint),
        "training_state": state, "finite_tensor_count": tensor_count,
        "episode_history_count": len(history), "ppo_update_history_count": len(updates),
        "previous_history_exact": previous_exact, "shared_recurrent_dimension": m.gru_hidden_dimension,
        "final_artifact_validation": artifact_summary,
        "claim_boundary": "Actual single-seed development training; no architecture superiority claim",
    }


class CampaignState:
    def __init__(self, path):
        self.path = workspace_path(path)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def update(self, **changes):
        with self.lock:
            data = read_json(self.path)
            data.update(changes)
            data["last_observed_at_utc"] = utc_now()
            temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)

    def start(self):
        def beat():
            while not self.stop.wait(45):
                self.update()
        self.thread = threading.Thread(target=beat, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)


def record_completed_docs(config, audit):
    marker = f"<!-- c-shared-seed42-40k-complete:{config.config_hash} -->"
    date = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    relative = (audit / "stage_040000/comparison.json").relative_to(ROOT).as_posix()
    for target, prefix in ((ROOT / "README.md", ""), (ROOT / "docs/results/CURRENT_EXPERIMENT_STATUS.md", "../../")):
        content = target.read_text(encoding="utf-8")
        if marker in content:
            continue
        first, separator, rest = content.partition("\n")
        note = (f"{marker}\n{date}，C-Shared seed42累计40k训练、分阶段完整恢复、十检查点200条冻结评估及原C同预算比较已完成验收。"
                f"固定40k为主报告点，本轮不自动增加seed或预算；[实际比较]({prefix}{relative})。以下启动/运行说明按历史时点阅读。\n\n")
        target.write_text(first + separator + "\n" + note + rest, encoding="utf-8")


def run_logged(arguments, log, state, *, training=False):
    log = workspace_path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", "-B", "-X", "utf8", *arguments],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", bufsize=1,
        )
        state.update(active_child_pid=process.pid, active_console=str(log))
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
                match = PROGRESS.search(line) if training else None
                if match:
                    values = match.groups()
                    state.update(
                        known_completed_epochs=int(values[0]), known_completed_steps=int(values[2]),
                        optimizer_updates=int(values[4]), last_episode_reward=float(values[5]),
                        last_episode_completed=float(values[6]), last_actor_loss=values[8],
                        last_critic_loss=values[9],
                    )
            result = process.wait()
        finally:
            if process.poll() is None:
                # Supervisor errors must not leave an untracked training child.
                process.terminate()
                process.wait(timeout=30)
            state.update(active_child_pid=None)
    if result != 0:
        raise RuntimeError(f"stage command exited with code{result}; see {log}")
    return log.read_text(encoding="utf-8")


def run_campaign(config_path, audit_directory):
    from ..config import load_run_config
    from ..evaluation.c_shared_progress import CSharedProgressRunner, load_reference
    config_path, audit = workspace_path(config_path), workspace_path(audit_directory)
    config = load_run_config(config_path)
    check_preflight(config, config_path, audit)
    reference = load_reference(audit / "original_C_reference.json")
    if sorted(int(step) for step in reference["points"]) != list(range(4000, 40001, 4000)):
        raise ValueError("original C reference does not cover all ten points")
    lock_path = audit / "campaign.lock"
    descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.close(descriptor)
    state = CampaignState(audit / "run_state.json")
    previous = None
    previous_hash = None
    started_here = False
    try:
        existing = read_json(state.path)
        if existing["status"] != "implementing" or existing.get("development_training_started"):
            raise ValueError("campaign has already started; inspect instead of restarting")
        if any(Path(value).exists() for value in config.artifact_paths().values()):
            raise FileExistsError("production training outputs already exist")
        state.update(
            status="running", phase="CUDA_training", campaign_pid=os.getpid(),
            config_path=str(config_path), config_hash=config.config_hash,
            development_training_started=True, started_training_at_utc=utc_now(),
            console_directory=str(audit / "console"),
        )
        started_here = True
        state.start()
        for step in STAGES:
            check_preflight(config, config_path, audit)
            stage = audit / f"stage_{step:06d}"
            stage.mkdir(parents=True, exist_ok=False)
            if previous is not None:
                if digest(previous) != previous_hash:
                    raise ValueError("previous stage checkpoint changed")
                state.update(phase="CUDA_resume_validation", current_stage_target=step)
                output = run_logged(
                    ["main.py", "--config", str(config_path), "--resume-from", str(previous), "--check-resume"],
                    stage / "resume_console.log", state,
                )
                proof = json.loads(output[output.index("{"):])
                if (
                    proof["status"] != "resume_check_passed"
                    or proof["environment_steps_executed"] != 0
                    or proof["optimizer_updates_executed"] != 0
                    or proof["restored_state"]["collected_environment_transitions"] != step - 8000
                ):
                    raise ValueError("actual CUDA full-state restoration check differs")
                publish(stage / "resume_validation.json", proof)
            command = ["main.py", "--config", str(config_path)]
            if previous is not None:
                command += ["--resume-from", str(previous)]
            if step < 40000:
                command += ["--pause-at-step", str(step)]
            state.update(phase="CUDA_training", current_stage_target=step)
            output = run_logged(command, stage / "training_console.log", state, training=True)
            marker = "status=paused" if step < 40000 else "status=completed"
            if marker not in output or "status=failed" in output:
                raise ValueError("training did not produce its expected successful stage marker")
            state.update(phase="training_validation")
            proof = validate_training_stage(config, step, previous_checkpoint=previous)
            publish(stage / "training_validation.json", proof)
            if previous is not None and digest(previous) != previous_hash:
                raise ValueError("old periodic checkpoint changed during continuation")
            state.update(
                known_completed_steps=step, known_completed_epochs=step // 500,
                optimizer_updates=proof["training_state"]["ppo_update_count"],
                pending_rollout=proof["training_state"]["active_rollout_length"],
                training_validation="PASS", phase="CPU_frozen_evaluation",
            )
            run_logged(
                ["-m", "src.evaluation.c_shared_progress", "--config", str(config_path),
                 "--audit-directory", str(audit), "--until-step", str(step), "--reuse-completed"],
                stage / "evaluation_console.log", state,
            )
            evaluation = read_json(stage / "evaluation_validation.json")
            comparison = read_json(stage / "comparison.json")
            if evaluation["status"] != "PASS" or comparison["status"] != "PASS":
                raise ValueError("stage evaluation/comparison validation failed")
            if evaluation["episode_count"] != (step // 4000) * 20 or evaluation["network_updates"] != 0:
                raise ValueError("stage frozen evaluation coverage differs")
            previous = Path(proof["source_checkpoint"])
            previous_hash = proof["source_checkpoint_sha256"]
            state.update(
                phase="stage_completed", last_validated_evaluation_step=step,
                evaluation_validation="PASS", evaluation_episode_count=evaluation["episode_count"],
                comparison_path=str(stage / "comparison.json"),
            )
            print(json.dumps({"stage_completed": step, "evaluation_validation": "PASS", "comparison": comparison["rows"][-4:]}, ensure_ascii=False), flush=True)
        record_completed_docs(config, audit)
        state.update(
            status="completed", phase="completed", ended_at_utc=utc_now(),
            factual_steps=40000, final_training_validation="PASS",
            final_evaluation_validation="PASS", no_more_training_authorized=True,
        )
        print("C-Shared seed42 authorized40k campaign completed; no extra training started", flush=True)
    except BaseException as exc:
        if started_here:
            state.update(
                status="failed", failed_phase=read_json(state.path).get("phase"),
                phase="failed", error=str(exc), ended_at_utc=utc_now(),
                recovery="Artifacts retained; no automatic restart or scientific changes",
            )
        raise
    finally:
        state.close()
        lock_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--audit-directory", required=True)
    args = parser.parse_args(argv)
    try:
        run_campaign(args.config, args.audit_directory)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
