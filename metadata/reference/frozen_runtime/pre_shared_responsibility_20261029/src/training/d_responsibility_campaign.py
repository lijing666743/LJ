"""Single-owner D−Responsibility seed42 campaign, at most 40000 real steps.

The sole arm starts from zero-step initialization. Within that arm,
completed whole-episode checkpoints extend 8k at a time, preserving all state.
This supervisor never restarts a failed arm or changes scientific settings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path

from .d_lr_campaign import (ROOT, STAGES, read_json, digest, json_digest, workspace_path,
    publish, source_fingerprints, finite_tensors, expected_updates, validate_training_csv,
    CampaignState, parse_resume_check, run_logged, utc_now)
from ..evaluation.d_responsibility_progress import VARIANTS, RESPONSIBILITY_MODE, REFERENCE_NAME, validate_responsibility_config

PROFILE_DIRECTORY = "experiments/ablations/d-responsibility/configs"
TEMPLATES = {"d-responsibility-off": "experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-{budget}k.json"}


def validate_campaign_config(config, variant, step):
    validate_responsibility_config(config, variant)
    q, m = config.training.qmix, config.training.mappo
    if (step not in STAGES or q.max_training_environment_steps != step or q.max_training_episodes != step // 500
            or m.training_device != "cuda" or q.recurrent_sequence_length_slots != 32
            or q.sequence_batch_size != 32 or q.learning_rate != 0.0003
            or m.route_head_lr_scale != 0.1 or not m.route_private_backbone):
        raise ValueError("Responsibility campaign must match authorized original-optimizer seed42 CUDA40k protocol")
    for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
        expected = workspace_path(f"{prefix}/ablations/d_responsibility/seed42/{variant}/{step // 1000}k")
        if workspace_path(getattr(config.output, key)) != expected:
            raise ValueError("Responsibility campaign output is not isolated by arm and stage")


def load_campaign_configs(directory):
    from ..config import load_run_config
    from ..models.qmix_continuation import validate_budget_extension
    directory = workspace_path(directory)
    result = {}
    for variant in VARIANTS:
        result[variant], previous = {}, None
        for step in STAGES:
            path = directory / f"{variant}-seed42-{step // 1000}k.json"
            original = read_json(ROOT / TEMPLATES[variant].format(budget=step // 1000))
            current = read_json(path)
            if current["training"]["qmix"].pop("responsibility_td_supervision_mode", None) != RESPONSIBILITY_MODE:
                raise ValueError("Responsibility profile must explicitly disable only responsibility TD Q supervision")
            current["output"] = original["output"]
            if current != original:
                raise ValueError("Responsibility profile changed scientific settings beyond its one intervention")
            config = load_run_config(path)
            validate_campaign_config(config, variant, step)
            if previous is not None:
                validate_budget_extension(previous, config)
            result[variant][step] = (path, config)
            previous = config
    return result


def check_preflight(configurations, audit):
    proof = read_json(Path(audit) / "01_preflight.json")
    if (proof.get("schema") != "d_responsibility_campaign_preflight.v1" or proof.get("status") != "PASS"
            or proof.get("implementation_source_sha256") != source_fingerprints()):
        raise ValueError("Responsibility preflight/source identity is not PASS")
    for field in ("engineering_validation", "cuda_validation", "default_regression", "telemetry_neutrality", "pipeline_validation"):
        if proof.get(field) != "PASS":
            raise ValueError("missing actual event engineering gate: " + field)
    evidence = proof.get("evidence_sha256", {})
    if not evidence:
        raise ValueError("Responsibility preflight has no actual engineering evidence")
    for relative, expected_digest in evidence.items():
        if digest(workspace_path(relative)) != expected_digest:
            raise ValueError("Responsibility preflight evidence changed: " + relative)
    authorization = read_json(Path(audit) / "authorization.json")
    if (proof.get("authorization_sha256") != digest(Path(audit) / "authorization.json")
            or authorization.get("new_development_real_steps_authorized") != 40000
            or authorization.get("seed") != 42 or authorization.get("stages") != list(STAGES)
            or authorization.get("additional_seeds_authorized") is not False
            or authorization.get("additional_experiments_authorized") is not False):
        raise ValueError("Responsibility single-arm authorization differs")
    handoff = read_json(Path(audit) / "handoff_state.json")
    predecessor = workspace_path(authorization["predecessor_audit"])
    old = read_json(predecessor / "run_state.json")
    if (not handoff.get("predecessor_completed_and_final_report_delivered")
            or old.get("status") != "completed" or old.get("factual_steps_total") != 40000
            or old.get("active_child_pid") is not None or (predecessor / "campaign.lock").exists()):
        raise ValueError("Responsibility predecessor completion/report gate differs")
    expected = {}
    for variant, stages in configurations.items():
        expected[variant] = {}
        for step, (path, config) in stages.items():
            validate_campaign_config(config, variant, step)
            expected[variant][str(step)] = {"path": path.relative_to(ROOT).as_posix(),
                "config_hash": config.config_hash, "file_sha256": digest(path)}
    if proof.get("configurations") != expected:
        raise ValueError("Responsibility five-stage immutable configuration identity differs")
    if proof.get("reference_sha256") != digest(Path(audit) / REFERENCE_NAME):
        raise ValueError("Responsibility original full D reference changed")
    from ..frozen_pre_d_responsibility_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    return proof


def validate_history(data, config, step, previous=None):
    from ..env.randomness import derive_training_episode_seed
    horizon, q = config.environment.episode_horizon, config.training.qmix
    episodes, updates = data["episodes"], data["updates"]
    if len(episodes) != step // horizon or len(updates) != expected_updates(config, step):
        raise ValueError("Responsibility checkpoint episode/update history count differs")
    for index, row in enumerate(episodes):
        if (row["episode"] != index or row["epoch"] != index + 1 or row["seed"] != 42
                or row["environment_steps"] != (index + 1) * horizon
                or row["environment_seed"] != derive_training_episode_seed(42, index)
                or row["c_feature_backbone_mode"] != q.c_feature_backbone_mode
                or row.get("responsibility_td_supervision_mode") != RESPONSIBILITY_MODE):
            raise ValueError("Responsibility actual episode seed/boundary/structure/mode differs")
    for index, row in enumerate(updates):
        if (row["update"] != index + 1 or not 0 < row["environment_steps"] <= step
                or row["target_updated"] != ((index + 1) % q.target_update_interval_updates == 0)):
            raise ValueError("Responsibility actual update history identity differs")
        if (row.get("responsibility_supervision_coefficient") != 0
                or row.get("responsibility_optimized_loss") != 0 or row.get("responsibility_applied_samples") != 0):
            raise ValueError("Responsibility-off update applied responsibility TD supervision or lacks actual zero audit")
    if previous is not None and (json_digest(episodes[:previous["episodes"]]) != previous["episode_history_sha256"]
            or json_digest(updates[:previous["optimizer_updates"]]) != previous["update_history_sha256"]):
        raise ValueError("Responsibility resumed history prefix changed")
    finite_tensors({"episodes": episodes, "updates": updates})
    return {"episodes": len(episodes), "optimizer_updates": len(updates),
        "episode_history_sha256": json_digest(episodes), "update_history_sha256": json_digest(updates),
        "previous_history_exact": None if previous is None else True,
        "responsibility_applied_samples": sum(row["responsibility_applied_samples"] for row in updates),
        "responsibility_optimized_loss_exactly_zero": True}


def validate_optimizer(data, config):
    import torch
    from ..models.qmix_replay import QMIXLearner, optimizer_parameter_groups
    with torch.random.fork_rng(devices=[]):
        learner = QMIXLearner(config, device="cpu")
    required = optimizer_parameter_groups(learner)
    if (data.get("optimizer_parameter_groups") != required
            or data["optimizer"]["param_groups"] != learner.optimizer.state_dict()["param_groups"]):
        raise ValueError("Responsibility actual optimizer rates/order/membership differ from original arm")
    states = data["optimizer"]["state"]
    for manifest, group in zip(required, data["optimizer"]["param_groups"]):
        if not any(index in states for index in group["params"]):
            raise ValueError("Responsibility Adam group has no trained moments")
        for name, index in zip(manifest["parameter_names"], group["params"]):
            state = states.get(index)
            if state and (state["exp_avg"].shape != data["online"][name].shape
                    or state["exp_avg_sq"].shape != data["online"][name].shape
                    or not 0 < float(state["step"]) <= data["update_count"]):
                raise ValueError("Responsibility Adam moment shape/step differs")
    return required


def validate_credit(data, config, step):
    q, replay = config.training.qmix, data["replay"]
    horizon = config.environment.episode_horizon
    chunks = (step // horizon) * math.ceil(horizon / q.recurrent_sequence_length_slots)
    if (replay["capacity"] != q.replay_capacity_sequences or replay["cursor"] != chunks % q.replay_capacity_sequences
            or len(replay["sequences"]) != min(chunks, q.replay_capacity_sequences)):
        raise ValueError("Responsibility replay geometry differs")
    records_count = 0
    for episode, records in replay["credit_records"].items():
        if len(records) != horizon:
            raise ValueError("Responsibility retained task-credit records omit actual slots")
        for slot, record in enumerate(records):
            if (record["slot"] != slot or record["global_step"] != int(episode) * horizon + slot
                    or not math.isclose(math.fsum(record["agent_reward"]), record["team_reward"], abs_tol=1e-9)):
                raise ValueError("Responsibility responsibility conservation/slot identity differs")
            records_count += 1
    dimension = q.gru_hidden_dimension * (2 if q.c_feature_backbone_mode == "dual_private_v1" else 1)
    for sequence in replay["sequences"]:
        if sequence["hidden"].shape[-1] != dimension:
            raise ValueError("Responsibility replay recurrent structure differs")
        finite_tensors({key: sequence[key] for key in ("reward", "state", "hidden", "target_hidden")})
    samples = {name: sum(row[name] for row in data["updates"])
               for name in ("route_credit_samples", "task_value_samples", "tx_pair_samples", "responsibility_label_samples")}
    costs = data["credit_collection_state"]
    if step >= 8000 and (costs["pair_count"] <= 0 or any(value <= 0 for value in samples.values())):
        raise ValueError("Responsibility intervention lost Route labels, TV training or collected TX pairs")
    return {"credit_records": records_count, "responsibility_conservation": True,
        "recurrent_dimension": dimension, "shadow_steps": costs["total_shadow_steps"], "paired_labels": costs["pair_count"],
        "sample_uses_in_updates_not_unique_labels": samples,
        "optimized_responsibility_samples": sum(row["responsibility_applied_samples"] for row in data["updates"])}


def validate_training_stage(config, step, *, previous=None, restore_verification=None):
    import torch
    from ..models.qmix_trainer import CHECKPOINT_SCHEMA, implementation_fingerprints, validate_checkpoint_contract
    from ..models.qmix_continuation import continuation_fingerprint
    paths, q = config.artifact_paths(), config.training.qmix
    proofs, costs, final_data = {}, {}, None
    for point in (step - q.checkpoint_interval_steps, step):
        checkpoint = Path(paths["checkpoint_directory"]) / ("final.pt" if point == step else f"step_{point:06d}.pt")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if (data["schema"] != CHECKPOINT_SCHEMA or data["kind"] != ("final" if point == step else "periodic")
                or data["config_hash"] != config.config_hash or data["steps"] != point
                or data["next_episode"] != point // config.environment.episode_horizon
                or data["update_count"] != expected_updates(config, point)
                or data["implementation_source_sha256"] != implementation_fingerprints()
                or data["runtime"] != {"torch": str(torch.__version__), "device": config.training.mappo.training_device}
                or data["config_snapshot"]["training"]["qmix"].get("responsibility_td_supervision_mode") != RESPONSIBILITY_MODE):
            raise ValueError("Responsibility actual checkpoint source/budget/mode/runtime differs")
        validate_checkpoint_contract(data)
        if previous is not None:
            extension = data.get("budget_extension", {})
            ancestors = extension.get("ancestors", [])
            if (extension.get("schema") != "qmix_budget_extension.v1"
                    or extension.get("continuation_source_sha256") != continuation_fingerprint()
                    or extension.get("replayed_environment_steps") != 0
                    or extension.get("restored_environment_steps") != previous["factual_steps"]
                    or extension.get("restored_optimizer_updates") != previous["optimizer_updates"]
                    or not ancestors or ancestors[-1]["sha256"] != previous["source_checkpoint_sha256"]
                    or Path(ancestors[-1]["path"]).resolve() != Path(previous["source_checkpoint"]).resolve()):
                raise ValueError("Responsibility continuation source provenance differs")
            if restore_verification is not None and extension.get("restored_state_sha256") != restore_verification["full_state_sha256"]:
                raise ValueError("Responsibility training restoration differs from actual CUDA precheck")
        history = validate_history(data, config, point, previous)
        optimizer, credit = validate_optimizer(data, config), validate_credit(data, config, point)
        finite = finite_tensors({"online": data["online"], "target": data["target"], "optimizer": data["optimizer"]})
        proofs[str(point)] = {"path": str(checkpoint.resolve()), "sha256": digest(checkpoint),
            "finite_tensor_count": finite, "optimizer_parameter_groups": optimizer, **history, **credit}
        costs[str(point)] = {"factual_steps": point, "optimizer_updates": data["update_count"],
            "shadow_steps": credit["shadow_steps"], "paired_labels": credit["paired_labels"]}
        if point == step:
            final_data = data
    aggregate = read_json(paths["aggregate_metrics"])
    if (aggregate["method_id"] != config.method_id or aggregate["environment_steps"] != step
            or aggregate["optimizer_updates"] != final_data["update_count"] or aggregate["episodes"] != final_data["episodes"]
            or aggregate["updates"] != final_data["updates"] or aggregate["c_feature_backbone_mode"] != q.c_feature_backbone_mode
            or aggregate.get("responsibility_td_supervision_mode") != RESPONSIBILITY_MODE
            or aggregate.get("optimizer_parameter_groups") != final_data["optimizer_parameter_groups"]):
        raise ValueError("Responsibility aggregate differs from actual checkpoint")
    if read_json(paths["config_snapshot"]) != config.snapshot_dict():
        raise ValueError("Responsibility training config snapshot differs")
    rows = validate_training_csv(paths["dashboard_csv"], paths["raw_metrics"], final_data["episodes"])
    from PIL import Image
    with Image.open(paths["dashboard_png"]) as image:
        image.load()
        dimensions = [image.width, image.height]
        if min(dimensions) < 100:
            raise ValueError("Responsibility Dashboard PNG is not usable")
    final = proofs[str(step)]
    return {"schema": "d_responsibility_training_stage.v1", "status": "PASS", "seed": 42,
        "config_hash": config.config_hash, "factual_steps": step, "responsibility_mode": RESPONSIBILITY_MODE,
        "backbone_mode": q.c_feature_backbone_mode,
        **{key: final[key] for key in ("episodes", "optimizer_updates", "episode_history_sha256", "update_history_sha256")},
        "source_checkpoint": final["path"], "source_checkpoint_sha256": final["sha256"],
        "previous_history_exact": final["previous_history_exact"], "checkpoints": proofs,
        "cost_by_checkpoint": costs, **rows, "dashboard_dimensions": dimensions,
        "files_sha256": {str(Path(paths[name]).resolve()): digest(paths[name]) for name in
            ("config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png")},
        "claim_boundary": "Responsibility TD auxiliary supervision only; original team TD, Route, TX supervision and shadow retained; single training seed"}


def record_completed_docs(config, audit):
    marker = f"<!-- d-responsibility-seed42-complete:{config.config_hash} -->"
    path = ROOT / "README.md"
    content = path.read_text(encoding="utf-8")
    if marker in content:
        return
    date = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    relative = (audit / "d-responsibility-off/stage_040000/04_comparison.json").relative_to(ROOT).as_posix()
    first, separator, rest = content.partition("\n")
    note = (f"\n{marker}\n{date}，D−Responsibility seed42从零40k已完成训练、完整状态分段恢复、"
        f"200条冻结评估及原D同预算比较验收。仅关闭责任TD辅助监督，环境责任归因、TX成对监督及shadow采集与Route监督保留；"
        f"固定40k主报告，本轮预算结束，不增加seed或续训。见[验收比较]({relative})。\n\n")
    path.write_text(first + separator + note + rest, encoding="utf-8")


def run_campaign(config_directory, audit_directory):
    configurations = load_campaign_configs(config_directory)
    audit = workspace_path(audit_directory)
    check_preflight(configurations, audit)
    lock = audit / "campaign.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.close(descriptor)
    state, started_here, completed_arms = CampaignState(audit / "run_state.json"), False, 0
    try:
        initial = read_json(state.path)
        if initial.get("status") not in ("ready", "implementing") or initial.get("development_training_started"):
            raise ValueError("Responsibility campaign has already started; inspect instead of duplicate restart")
        for stages in configurations.values():
            for _, config in stages.values():
                if any(Path(path).exists() for path in config.artifact_paths().values()):
                    raise FileExistsError("Responsibility production outputs already exist")
        state.update(status="running", phase="CUDA_training", campaign_pid=os.getpid(),
            development_training_started=True, started_training_at_utc=utc_now(), seed=42,
            target_steps_per_variant=40000, total_authorized_real_steps=40000, completed_variant_steps=0,
            current_variant="d-responsibility-off", current_stage_target=8000,
            known_completed_steps=0, known_completed_epochs=0, optimizer_updates=0)
        started_here = True
        state.start()
        for variant, stages in configurations.items():
            previous = None
            state.update(current_variant=variant, known_completed_steps=0, known_completed_epochs=0,
                optimizer_updates=0, completed_variant_steps=completed_arms * 40000,
                arm_initialization="from_zero_not_old_on_checkpoint")
            for step, (path, config) in stages.items():
                check_preflight(configurations, audit)
                stage = audit / variant / f"stage_{step:06d}"
                stage.mkdir(parents=True, exist_ok=False)
                console = ROOT / f"logs/ablations/d_responsibility/seed42/{variant}/{step // 1000}k_console"
                state.update(current_stage_target=step, config_path=str(path), config_hash=config.config_hash)
                command, restored = ["main.py", "--config", str(path)], None
                if previous is not None:
                    old = Path(previous["source_checkpoint"])
                    if digest(old) != previous["source_checkpoint_sha256"]:
                        raise ValueError("Responsibility previous final checkpoint changed")
                    command += ["--resume-from", str(old), "--extend-training-budget"]
                    state.update(phase="CUDA_resume_validation")
                    output = run_logged([*command, "--check-resume"], console / "resume_console.log", state)
                    restored = parse_resume_check(output, source_steps=step - 8000,
                        source_updates=previous["optimizer_updates"], target_steps=step)
                    publish(stage / "01_resume_validation.json", restored)
                state.update(phase="CUDA_training")
                output = run_logged(command, console / "training_console.log", state, config=config)
                if "status=completed" not in output or "status=failed" in output:
                    raise ValueError("Responsibility training did not complete successfully")
                state.update(phase="training_validation")
                proof = validate_training_stage(config, step, previous=previous, restore_verification=restored)
                publish(stage / "02_training_validation.json", proof)
                if previous is not None and digest(previous["source_checkpoint"]) != previous["source_checkpoint_sha256"]:
                    raise ValueError("Responsibility previous final changed during continuation")
                state.update(known_completed_steps=step, known_completed_epochs=step // 500,
                    optimizer_updates=proof["optimizer_updates"], training_validation="PASS", phase="CPU_frozen_evaluation")
                run_logged(["-m", "src.evaluation.d_responsibility_progress", "--config", str(path),
                    "--variant", variant, "--audit-directory", str(audit), "--until-step", str(step)],
                    console / "evaluation_console.log", state)
                evaluation = read_json(stage / "03_evaluation_validation.json")
                comparison = read_json(stage / "04_comparison.json")
                if (evaluation.get("status") != "PASS" or comparison.get("status") != "PASS"
                        or evaluation.get("network_updates") != 0 or evaluation.get("new_records") != 40
                        or evaluation.get("total_records") != step // 4000 * 20
                        or not Path(comparison["comparison_csv"]).is_file()):
                    raise ValueError("Responsibility actual frozen evaluation/comparison did not pass")
                previous = proof
                state.update(phase="stage_completed", last_validated_evaluation_variant=variant,
                    last_validated_evaluation_step=step, evaluation_validation="PASS",
                    comparison_path=str(stage / "04_comparison.json"), comparison_csv=comparison["comparison_csv"])
                print(json.dumps({"variant": variant, "stage_completed": step,
                    "comparison": comparison.get("rows", [])[-2:]}, ensure_ascii=False), flush=True)
            completed_arms += 1
            state.update(completed_variant_steps=completed_arms * 40000)
        record_completed_docs(configurations["d-responsibility-off"][40000][1], audit)
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps_total=40000,
            completed_variant_steps=40000, final_training_validation="PASS", final_evaluation_validation="PASS",
            no_more_training_authorized=True)
        print("D-Responsibility seed42 40k completed; 40000-step authorization exhausted", flush=True)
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
