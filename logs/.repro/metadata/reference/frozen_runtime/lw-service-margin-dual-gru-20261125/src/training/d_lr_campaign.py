"""Single-owner seed42 D Route-encoder LR campaign, bounded at 40000 steps.

The five configurations differ only in whole-episode caps and output roots.
Each completed stage is checked and frozen-evaluated before its exact QMIX
full-state continuation. Failed/previously started campaigns never auto-retry.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
STAGES = (8000, 16000, 24000, 32000, 40000)
PROFILE_DIRECTORY = "experiments/ablations/d-route-encoder-lr/configs"
REFERENCE_NAME = "original_D_DShared_reference.json"
PROGRESS = re.compile(r"epoch=(\d+)/(\d+) steps=(\d+) lr=([^ ]+) eps=([^ ]+) loss=([^ ]+) reward=([^ ]+) done=(\d+)/(\d+)")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def workspace_path(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT) or any(part.lower() in {".agents", "knowledge", ".git"}
            for part in path.relative_to(ROOT).parts):
        raise ValueError("campaign path must remain in unprotected workspace")
    return path


def publish(path, value):
    path = workspace_path(path)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError("existing campaign evidence differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def source_fingerprints():
    paths = [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)}


def validate_campaign_config(config, step):
    q, m = config.training.qmix, config.training.mappo
    if (step not in STAGES or config.mode != "rl" or config.method_id != "c_feature_credit_qmix"
            or config.seed != 42 or q.c_feature_backbone_mode != "dual_private_v1"
            or q.c_feature_optimizer_mode != "route_encoder_base_v1"
            or m.training_device != "cuda" or q.max_training_environment_steps != step
            or q.max_training_episodes != step // 500 or config.environment.episode_horizon != 500
            or q.checkpoint_interval_steps != 4000 or q.recurrent_sequence_length_slots != 32
            or q.sequence_batch_size != 32 or q.learning_rate != 0.0003
            or m.route_head_lr_scale != 0.1 or not m.route_private_backbone
            or tuple(config.evaluation.evaluation_seeds) != (1042, 1043, 1044, 1045, 1046)
            or config.evaluation.update_network):
        raise ValueError("campaign must match authorized dual-path D LR seed42 CUDA8k-to40k protocol")
    for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
        expected = workspace_path(f"{prefix}/ablations/d_route_encoder_lr/seed42/{step // 1000}k")
        if workspace_path(getattr(config.output, key)) != expected:
            raise ValueError("campaign output is not the isolated D LR stage path")


def load_campaign_configs(directory):
    from ..config import load_run_config
    from ..models.qmix_continuation import validate_budget_extension
    directory = workspace_path(directory)
    result, previous = {}, None
    for step in STAGES:
        path = directory / f"d-lr-seed42-{step // 1000}k.json"
        config = load_run_config(path)
        validate_campaign_config(config, step)
        if previous is not None:
            validate_budget_extension(previous, config)
        result[step] = (path, config)
        previous = config
    return result


def check_preflight(configurations, audit):
    proof = read_json(Path(audit) / "01_preflight.json")
    if (proof.get("schema") != "d_route_encoder_lr_campaign_preflight.v1"
            or proof.get("status") != "PASS"
            or proof.get("implementation_source_sha256") != source_fingerprints()):
        raise ValueError("D LR preflight/source identity is not PASS")
    for field in ("engineering_validation", "cuda_validation", "default_regression"):
        if proof.get(field) != "PASS":
            raise ValueError("missing actual engineering gate: " + field)
    expected = {}
    for step, (path, config) in configurations.items():
        validate_campaign_config(config, step)
        expected[str(step)] = {"path": path.relative_to(ROOT).as_posix(),
                               "config_hash": config.config_hash, "file_sha256": digest(path)}
    if proof.get("configurations") != expected:
        raise ValueError("D LR immutable five-stage configuration identity differs")
    reference = Path(audit) / REFERENCE_NAME
    if proof.get("reference_sha256") != digest(reference):
        raise ValueError("original D/D-Shared reference identity differs")
    from ..frozen_pre_d_lr_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    return proof


def finite_tensors(value, path="checkpoint"):
    import torch
    if torch.is_tensor(value):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("nonfinite checkpoint tensor: " + path)
        return 1
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite checkpoint scalar: " + path)
    if isinstance(value, dict):
        return sum(finite_tensors(item, path + "." + str(key)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return sum(finite_tensors(item, path + "." + str(index)) for index, item in enumerate(value))
    return 0


def expected_updates(config, step):
    q = config.training.qmix
    chunks = (step // config.environment.episode_horizon) * math.ceil(config.environment.episode_horizon / q.recurrent_sequence_length_slots)
    return max(0, chunks - q.sequence_batch_size + 1)


def validate_history(data, config, step, previous=None):
    from ..env.randomness import derive_training_episode_seed
    horizon, q = config.environment.episode_horizon, config.training.qmix
    episodes, updates = data["episodes"], data["updates"]
    count = step // horizon
    if len(episodes) != count or len(updates) != expected_updates(config, step):
        raise ValueError("checkpoint episode/update history count differs")
    for index, row in enumerate(episodes):
        if (row["episode"] != index or row["epoch"] != index + 1 or row["seed"] != config.seed
                or row["environment_steps"] != (index + 1) * horizon
                or row["environment_seed"] != derive_training_episode_seed(config.seed, index)
                or row["c_feature_backbone_mode"] != "dual_private_v1"):
            raise ValueError("real episode history seed/boundary/structure differs")
    for index, row in enumerate(updates):
        if (row["update"] != index + 1 or not 0 < row["environment_steps"] <= step
                or row["target_updated"] != ((index + 1) % q.target_update_interval_updates == 0)):
            raise ValueError("real update history identity differs")
    if previous is not None:
        if (json_digest(episodes[:previous["episodes"]]) != previous["episode_history_sha256"]
                or json_digest(updates[:previous["optimizer_updates"]]) != previous["update_history_sha256"]):
            raise ValueError("resumed historical episode/update prefix changed")
    finite_tensors({"episodes": episodes, "updates": updates})
    return {"episodes": count, "optimizer_updates": len(updates),
            "episode_history_sha256": json_digest(episodes), "update_history_sha256": json_digest(updates),
            "previous_history_exact": None if previous is None else True}


def validate_optimizer(data, config):
    """Cross-check actual saved IDs, named tensors, rates and Adam moments."""
    from ..models.qmix_replay import ROUTE_ENCODER_PREFIXES, ROUTE_HEAD_PREFIX, optimizer_contract
    manifest = data.get("optimizer_parameter_groups")
    if data["implementation_contract"].get("optimizer_partition") != optimizer_contract(config):
        raise ValueError("saved optimizer partition contract differs")
    groups = data["optimizer"]["param_groups"]
    if not isinstance(manifest, list) or len(manifest) != 2 or len(groups) != 2:
        raise ValueError("saved optimizer groups must have exactly two audited groups")
    expected_rates = (config.training.qmix.learning_rate,
                      config.training.qmix.learning_rate * config.training.mappo.route_head_lr_scale)
    all_names, all_ids = [], []
    for index, (audit, group, rate) in enumerate(zip(manifest, groups, expected_rates)):
        names, ids = audit["parameter_names"], group["params"]
        if (audit["index"] != index or audit["lr"] != rate or group["lr"] != rate
                or len(names) != len(ids) or not names
                or any(name not in data["online"] for name in names)
                or audit["parameter_count"] != sum(data["online"][name].numel() for name in names)):
            raise ValueError("actual optimizer rate/parameter manifest differs")
        if any(name.startswith(ROUTE_HEAD_PREFIX) != (index == 1) for name in names):
            raise ValueError("Route head must be the only slow optimizer group")
        if index == 0 and not all(any(name.startswith(prefix) for name in names) for prefix in ROUTE_ENCODER_PREFIXES):
            raise ValueError("Route private encoder is absent from base learning-rate group")
        for parameter_id, name in zip(ids, names):
            state = data["optimizer"]["state"].get(parameter_id)
            if state:
                shape = data["online"][name].shape
                if (state["exp_avg"].shape != shape or state["exp_avg_sq"].shape != shape
                        or not 0 < float(state["step"]) <= data["update_count"]):
                    raise ValueError("saved Adam moment shape/step differs")
        if not any(parameter_id in data["optimizer"]["state"] for parameter_id in ids):
            raise ValueError("actual Adam group has no trained moments")
        all_names.extend(names)
        all_ids.extend(ids)
    if len(set(all_names)) != len(all_names) or len(set(all_ids)) != len(all_ids):
        raise ValueError("optimizer parameter identity is duplicated")
    if all_ids != list(range(len(all_ids))):
        raise ValueError("serialized Adam parameter IDs do not follow audited group order")
    # Model state includes buffers; only nn.Parameter names must be covered.
    import torch
    from ..models.factorized_gat_qmix import FactorizedQMIX
    with torch.random.fork_rng(devices=[]):
        model = FactorizedQMIX(config)
    required = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if set(all_names) != set(required):
        raise ValueError("optimizer omitted or invented a model parameter")
    expected_order = [[name for name in required if not name.startswith(ROUTE_HEAD_PREFIX)],
                      [name for name in required if name.startswith(ROUTE_HEAD_PREFIX)]]
    if [item["parameter_names"] for item in manifest] != expected_order:
        raise ValueError("optimizer actual named parameter order differs")
    return manifest


def validate_credit(data, config, step):
    replay = data["replay"]
    horizon, q = config.environment.episode_horizon, config.training.qmix
    chunks = (step // horizon) * math.ceil(horizon / q.recurrent_sequence_length_slots)
    if (replay["capacity"] != q.replay_capacity_sequences
            or len(replay["sequences"]) != min(chunks, q.replay_capacity_sequences)
            or replay["cursor"] != chunks % q.replay_capacity_sequences):
        raise ValueError("actual replay geometry differs")
    credit_count = 0
    for episode, records in replay["credit_records"].items():
        if len(records) != horizon:
            raise ValueError("credit history omitted real episode slots")
        for slot, record in enumerate(records):
            if (record["slot"] != slot or record["global_step"] != int(episode) * horizon + slot
                    or not math.isclose(math.fsum(record["agent_reward"]), record["team_reward"], abs_tol=1e-9)):
                raise ValueError("responsibility credit conservation/slot identity differs")
            credit_count += 1
    for sequence in replay["sequences"]:
        if sequence["hidden"].shape[-1] != 2 * q.gru_hidden_dimension:
            raise ValueError("dual-path replay did not preserve two hidden lanes")
        finite_tensors({key: sequence[key] for key in ("reward", "state", "hidden", "target_hidden")})
    costs = data["credit_collection_state"]
    samples = {name: sum(row[name] for row in data["updates"])
               for name in ("route_credit_samples", "task_value_samples", "tx_pair_samples")}
    if step >= 8000 and (costs["pair_count"] <= 0 or any(value <= 0 for value in samples.values())):
        raise ValueError("retained auxiliary credit mechanisms have no actual training samples")
    return {"credit_records": credit_count, "shadow_steps": costs["total_shadow_steps"],
            "paired_labels": costs["pair_count"], "sample_uses_in_updates_not_unique_labels": samples,
            "responsibility_conservation": True, "recurrent_dimension": 2 * q.gru_hidden_dimension}


def validate_training_csv(csv_path, raw_path, episodes):
    counts = 0
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream, Path(raw_path).open(encoding="utf-8") as raw:
        for actual, expected in zip_longest(csv.DictReader(stream), (json.loads(line) for line in raw if line.strip())):
            if actual is None or expected is None or counts >= len(episodes):
                raise ValueError("training JSONL/CSV/checkpoint row count differs")
            if expected != episodes[counts] or set(actual) != set(expected):
                raise ValueError("training JSONL/checkpoint history differs")
            if any(actual[key] != ("" if value is None else str(value)) for key, value in expected.items()):
                raise ValueError("training CSV/JSONL value differs")
            counts += 1
    if counts != len(episodes):
        raise ValueError("training JSONL/CSV/checkpoint row count differs")
    return {"dashboard_csv_rows": counts, "json_csv_checkpoint_history_match": True}


def validate_training_stage(config, step, *, previous=None, restore_verification=None):
    import torch
    from ..models.qmix_trainer import validate_checkpoint_contract, implementation_fingerprints, CHECKPOINT_SCHEMA
    paths = config.artifact_paths()
    horizon = config.environment.episode_horizon
    interval = config.training.qmix.checkpoint_interval_steps
    costs, final_data, checkpoint_proofs = {}, None, {}
    for point in (step - interval, step):
        checkpoint = Path(paths["checkpoint_directory"]) / ("final.pt" if point == step else f"step_{point:06d}.pt")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if (data["schema"] != CHECKPOINT_SCHEMA or data["kind"] != ("final" if point == step else "periodic")
                or data["config_hash"] != config.config_hash or data["steps"] != point
                or data["next_episode"] != point // horizon or data["update_count"] != expected_updates(config, point)
                or data["implementation_source_sha256"] != implementation_fingerprints()
                or data["runtime"] != {"torch": str(torch.__version__), "device": config.training.mappo.training_device}):
            raise ValueError("actual checkpoint identity/budget/runtime differs")
        validate_checkpoint_contract(data)
        if previous is not None:
            from ..models.qmix_continuation import continuation_fingerprint
            extension = data.get("budget_extension", {})
            ancestors = extension.get("ancestors", [])
            if (extension.get("schema") != "qmix_budget_extension.v1"
                    or extension.get("continuation_source_sha256") != continuation_fingerprint()
                    or extension.get("replayed_environment_steps") != 0
                    or extension.get("restored_environment_steps") != previous["factual_steps"]
                    or extension.get("restored_optimizer_updates") != previous["optimizer_updates"]
                    or not ancestors or ancestors[-1]["sha256"] != previous["source_checkpoint_sha256"]
                    or Path(ancestors[-1]["path"]).resolve() != Path(previous["source_checkpoint"]).resolve()
                    or ancestors[-1]["steps"] != previous["factual_steps"]):
                raise ValueError("completed continuation provenance differs from validated source")
            if (restore_verification is not None and extension.get("restored_state_sha256")
                    != restore_verification["full_state_sha256"]):
                raise ValueError("training restoration digest differs from actual CUDA precheck")
        history = validate_history(data, config, point, previous)
        optimizer = validate_optimizer(data, config)
        credit = validate_credit(data, config, point)
        finite = finite_tensors({"online": data["online"], "target": data["target"], "optimizer": data["optimizer"]})
        checkpoint_proofs[str(point)] = {"path": str(checkpoint.resolve()), "sha256": digest(checkpoint),
            "kind": data["kind"], "finite_tensor_count": finite, **history, **credit,
            "optimizer_parameter_groups": optimizer}
        costs[str(point)] = {"factual_steps": point, "optimizer_updates": data["update_count"],
                            "shadow_steps": credit["shadow_steps"], "paired_labels": credit["paired_labels"]}
        if point == step:
            final_data = data
    for name in ("config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png"):
        if not Path(paths[name]).is_file():
            raise ValueError("training artifact missing: " + name)
    aggregate = read_json(paths["aggregate_metrics"])
    if (aggregate["method_id"] != config.method_id or aggregate["environment_steps"] != step
            or aggregate["optimizer_updates"] != final_data["update_count"]
            or aggregate["episodes"] != final_data["episodes"] or aggregate["updates"] != final_data["updates"]
            or aggregate["c_feature_backbone_mode"] != "dual_private_v1"
            or aggregate.get("c_feature_optimizer_mode") != config.training.qmix.c_feature_optimizer_mode
            or aggregate.get("optimizer_partition") != final_data["implementation_contract"]["optimizer_partition"]
            or aggregate.get("optimizer_parameter_groups") != final_data["optimizer_parameter_groups"]):
        raise ValueError("training aggregate differs from actual final checkpoint")
    snapshot = read_json(paths["config_snapshot"])
    if snapshot != config.snapshot_dict():
        raise ValueError("training config snapshot differs")
    rows = validate_training_csv(paths["dashboard_csv"], paths["raw_metrics"], final_data["episodes"])
    from PIL import Image
    with Image.open(paths["dashboard_png"]) as image:
        image.load()
        dimensions = [image.width, image.height]
        if min(dimensions) < 100:
            raise ValueError("training Dashboard is not a usable decoded PNG")
    final = checkpoint_proofs[str(step)]
    return {"schema": "d_route_encoder_lr_training_stage_validation.v1", "status": "PASS",
        "config_hash": config.config_hash, "seed": 42, "factual_steps": step,
        **{key: final[key] for key in ("episodes", "optimizer_updates", "episode_history_sha256", "update_history_sha256")},
        "source_checkpoint": final["path"], "source_checkpoint_sha256": final["sha256"],
        "previous_history_exact": final["previous_history_exact"], "checkpoints": checkpoint_proofs,
        "cost_by_checkpoint": costs, **rows, "dashboard_dimensions": dimensions,
        "files_sha256": {str(Path(paths[name]).resolve()): digest(paths[name]) for name in
                           ("config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png")},
        "claim_boundary": "Single-seed LR control; not an architecture superiority or convergence conclusion"}


class CampaignState:
    def __init__(self, path):
        self.path = workspace_path(path)
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread = None

    def update(self, **changes):
        with self.lock:
            value = read_json(self.path)
            value.update(changes)
            value["last_observed_at_utc"] = utc_now()
            temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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


def parse_resume_check(output, *, source_steps, source_updates, target_steps):
    match = re.search(r"QMIX resume_check_passed: (\{[^\n]+\})", output)
    if not match:
        raise ValueError("actual CUDA resume check has no success verification")
    proof = json.loads(match.group(1))
    expected = {"source_steps": source_steps, "source_optimizer_updates": source_updates,
                "target_steps": target_steps, "environment_steps_executed": 0,
                "optimizer_updates_executed": 0, "replayed_environment_steps": 0}
    if any(proof.get(key) != value for key, value in expected.items()) or not re.fullmatch(r"[0-9a-f]{64}", proof.get("full_state_sha256", "")):
        raise ValueError("actual CUDA restoration did not preserve full state without replay/updates")
    return {"status": "PASS", **proof}


def run_logged(arguments, log, state, *, config=None):
    log = workspace_path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", *arguments],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", bufsize=1)
        state.update(active_child_pid=process.pid, active_console=str(log))
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
                match = PROGRESS.search(line) if config is not None else None
                if match:
                    epoch, _, step, rate, epsilon, loss, reward, done, generated = match.groups()
                    state.update(known_completed_epochs=int(epoch), known_completed_steps=int(step),
                        optimizer_updates=expected_updates(config, int(step)), last_learning_rate=float(rate),
                        last_epsilon=float(epsilon), last_loss=None if loss == "None" else float(loss),
                        last_episode_reward=float(reward), last_episode_completed=int(done),
                        last_episode_generated=int(generated), progress_source="actual_training_console")
            code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
            state.update(active_child_pid=None)
    if code != 0:
        raise RuntimeError(f"stage command exited with code {code}; see {log}")
    return log.read_text(encoding="utf-8")


def record_completed_docs(config, audit):
    marker = f"<!-- d-lr-seed42-40k-complete:{config.config_hash} -->"
    date = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    relative = (audit / "stage_040000/04_comparison.json").relative_to(ROOT).as_posix()
    for path, prefix in ((ROOT / "README.md", ""), (ROOT / "docs/results/CURRENT_EXPERIMENT_STATUS.md", "../../")):
        content = path.read_text(encoding="utf-8")
        if marker in content:
            continue
        first, separator, rest = content.partition("\n")
        note = (f"\n{marker}\n{date}，D双路径Route编码器学习率匹配对照seed42累计40k训练、完整状态分段恢复、"
                f"十检查点200条冻结开发评估及D/D-Shared同预算比较已完成验收。固定40k主报告，"
                f"本轮不增加seed或预算；[验收比较]({prefix}{relative})。以下启动说明按历史时点阅读。\n\n")
        path.write_text(first + separator + note + rest, encoding="utf-8")


def run_campaign(config_directory, audit_directory):
    configurations = load_campaign_configs(config_directory)
    audit = workspace_path(audit_directory)
    check_preflight(configurations, audit)
    lock = audit / "campaign.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.close(descriptor)
    state, started_here, previous = CampaignState(audit / "run_state.json"), False, None
    try:
        initial = read_json(state.path)
        if initial.get("status") not in ("implementing", "ready") or initial.get("development_training_started"):
            raise ValueError("campaign has already started; inspect instead of restarting")
        for _, config in configurations.values():
            if any(Path(value).exists() for value in config.artifact_paths().values()):
                raise FileExistsError("production outputs already exist; refusing duplicate campaign")
        state.update(status="running", phase="CUDA_training", campaign_pid=os.getpid(),
                     development_training_started=True, started_training_at_utc=utc_now(),
                     seed=42, target_steps=40000, current_stage_target=8000,
                     known_completed_steps=0, known_completed_epochs=0, optimizer_updates=0)
        started_here = True
        state.start()
        for step, (path, config) in configurations.items():
            check_preflight(configurations, audit)
            stage = audit / f"stage_{step:06d}"
            stage.mkdir(parents=True, exist_ok=False)
            console = ROOT / f"logs/ablations/d_route_encoder_lr/seed42/{step // 1000}k_console"
            state.update(current_stage_target=step, config_path=str(path), config_hash=config.config_hash)
            command = ["main.py", "--config", str(path)]
            restored = None
            if previous is not None:
                old = Path(previous["source_checkpoint"])
                if digest(old) != previous["source_checkpoint_sha256"]:
                    raise ValueError("previous final checkpoint changed")
                command += ["--resume-from", str(old), "--extend-training-budget"]
                state.update(phase="CUDA_resume_validation")
                output = run_logged([*command, "--check-resume"], console / "resume_console.log", state)
                restored = parse_resume_check(output, source_steps=step - 8000,
                    source_updates=previous["optimizer_updates"], target_steps=step)
                publish(stage / "01_resume_validation.json", restored)
            state.update(phase="CUDA_training")
            output = run_logged(command, console / "training_console.log", state, config=config)
            if "status=completed" not in output or "status=failed" in output:
                raise ValueError("training did not emit its successful stage completion marker")
            state.update(phase="training_validation")
            proof = validate_training_stage(config, step, previous=previous, restore_verification=restored)
            publish(stage / "02_training_validation.json", proof)
            if previous is not None and digest(previous["source_checkpoint"]) != previous["source_checkpoint_sha256"]:
                raise ValueError("previous completed checkpoint changed during continuation")
            state.update(known_completed_steps=step, known_completed_epochs=step // 500,
                         optimizer_updates=proof["optimizer_updates"], training_validation="PASS",
                         phase="CPU_frozen_evaluation")
            run_logged(["-m", "src.evaluation.d_lr_progress", "--config", str(path),
                        "--audit-directory", str(audit), "--until-step", str(step)],
                       console / "evaluation_console.log", state)
            evaluation = read_json(stage / "03_evaluation_validation.json")
            comparison = read_json(stage / "04_comparison.json")
            if (evaluation.get("status") != "PASS" or comparison.get("status") != "PASS"
                    or evaluation.get("network_updates") != 0
                    or evaluation.get("total_records") != step // 4000 * 20
                    or evaluation.get("new_records") != 40
                    or not Path(comparison["comparison_csv"]).is_file()):
                raise ValueError("frozen evaluation/comparison did not pass actual coverage checks")
            previous = proof
            state.update(phase="stage_completed", last_validated_evaluation_step=step,
                         evaluation_validation="PASS", evaluation_episode_count=evaluation["total_records"],
                         comparison_path=str(stage / "04_comparison.json"), comparison_csv=comparison["comparison_csv"])
            print(json.dumps({"stage_completed": step, "evaluation_validation": "PASS",
                              "comparison": comparison.get("rows", [])[-6:]}, ensure_ascii=False), flush=True)
        record_completed_docs(configurations[40000][1], audit)
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps=40000,
                     final_training_validation="PASS", final_evaluation_validation="PASS",
                     no_more_training_authorized=True)
        print("D Route encoder LR seed42 authorized 40k campaign completed; no extra training started", flush=True)
    except BaseException as exc:
        if started_here:
            state.update(status="failed", failed_phase=read_json(state.path).get("phase"), phase="failed",
                         error=str(exc), ended_at_utc=utc_now(), recovery="Artifacts retained; no automatic restart")
        raise
    finally:
        state.close()
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs-directory", default=PROFILE_DIRECTORY)
    parser.add_argument("--audit-directory", required=True)
    args = parser.parse_args(argv)
    try:
        run_campaign(args.configs_directory, args.audit_directory)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
