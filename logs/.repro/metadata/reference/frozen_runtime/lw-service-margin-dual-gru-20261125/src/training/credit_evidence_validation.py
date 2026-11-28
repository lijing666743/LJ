"""Validate actual seed43 histories and complete state without seed42 assumptions."""
from __future__ import annotations

import math
from pathlib import Path

from .d_lr_campaign import (digest, read_json, json_digest, finite_tensors,
                            expected_updates, validate_training_csv)

# These unit flags are accumulated with real-transition floating point weights.
# Production500-slot episodes contain a short20-slot tail, so their sum can
# differ from1 by a few ULPs. Counts and loss equality remain separately audited.
UNIFORM_FLAG_ABS_TOLERANCE = 1e-12


def validate_optimizer(data, config):
    import torch
    from ..models.qmix_replay import QMIXLearner, optimizer_parameter_groups
    with torch.random.fork_rng(devices=[]):
        learner = QMIXLearner(config, device="cpu")
    expected = optimizer_parameter_groups(learner)
    saved_manifest = data.get("optimizer_parameter_groups")
    if saved_manifest is None and config.training.qmix.responsibility_td_supervision_mode != "responsibility_td_on_v1":
        raise ValueError("Treatment checkpoint omits its named optimizer audit")
    if saved_manifest is not None and saved_manifest != expected:
        raise ValueError("Named optimizer audit differs")
    if data["optimizer"]["param_groups"] != learner.optimizer.state_dict()["param_groups"]:
        raise ValueError("Actual optimizer rates/order/options differ")
    states = data["optimizer"]["state"]
    for manifest, group in zip(expected, data["optimizer"]["param_groups"]):
        if not any(index in states for index in group["params"]):
            raise ValueError("Adam group has no trained moments")
        for name, index in zip(manifest["parameter_names"], group["params"]):
            state = states.get(index)
            if state and (state["exp_avg"].shape != data["online"][name].shape
                    or state["exp_avg_sq"].shape != data["online"][name].shape
                    or not 0 < float(state["step"]) <= data["update_count"]):
                raise ValueError("Actual Adam moment shapes/clock differ")
    return {"actual_membership_from_saved_parameter_ids": expected,
            "original_named_manifest_present": saved_manifest is not None,
            "legacy_missing_named_manifest_not_fabricated": saved_manifest is None}


def validate_history(data, config, step, previous=None):
    from ..env.randomness import derive_training_episode_seed
    q, horizon = config.training.qmix, config.environment.episode_horizon
    episodes, updates = data["episodes"], data["updates"]
    if len(episodes) != step // horizon or len(updates) != expected_updates(config, step):
        raise ValueError("Actual step/episode/update accounting differs")
    for i, row in enumerate(episodes):
        if (row["episode"] != i or row["epoch"] != i + 1 or row["seed"] != config.seed
                or row["environment_steps"] != (i + 1) * horizon
                or row["environment_seed"] != derive_training_episode_seed(config.seed, i)
                or row["c_feature_backbone_mode"] != "shared_single_v1"
                or row.get("responsibility_td_supervision_mode", "responsibility_td_on_v1") != q.responsibility_td_supervision_mode):
            raise ValueError("Actual episode seed/structure/mode differs")
    for i, row in enumerate(updates):
        if (row["update"] != i + 1 or not 0 < row["environment_steps"] <= step
                or row["target_updated"] != ((i + 1) % q.target_update_interval_updates == 0)):
            raise ValueError("Actual update clock differs")
        if q.responsibility_td_supervision_mode == "uniform_td_on_v1":
            if (not math.isclose(row.get("uniform_auxiliary_label_indicator", math.nan), 1., rel_tol=0., abs_tol=UNIFORM_FLAG_ABS_TOLERANCE)
                    or not math.isclose(row.get("responsibility_supervision_coefficient", math.nan), 1., rel_tol=0., abs_tol=UNIFORM_FLAG_ABS_TOLERANCE)
                    or row.get("responsibility_applied_samples", 0) <= 0
                    or row["responsibility_applied_samples"] != row["responsibility_label_samples"]
                    or not math.isclose(row["responsibility_optimized_loss"], row["responsibility_loss"], abs_tol=1e-8)):
                raise ValueError(f"Uniform targets/optimization were not actually applied at update {i + 1}")
        elif q.responsibility_td_supervision_mode == "responsibility_td_off_v1":
            # OFF preserves raw individual targets and their labels, but none
            # may contribute to the actual optimized auxiliary objective.
            if (any(key not in row or row[key] != 0 for key in (
                    "responsibility_optimized_loss", "responsibility_supervision_coefficient",
                    "responsibility_applied_samples"))
                    or row.get("responsibility_label_samples", 0) <= 0
                    or row.get("responsibility_loss", -1) < 0
                    or row.get("uniform_auxiliary_label_indicator", 0) != 0):
                raise ValueError(f"OFF individual targets/zero optimization differ at update {i + 1}")
        elif q.responsibility_td_supervision_mode != "responsibility_td_on_v1":
            raise ValueError("Unregistered treatment")
    if previous is not None and (json_digest(episodes[:previous["episodes"]]) != previous["episode_history_sha256"]
            or json_digest(updates[:previous["optimizer_updates"]]) != previous["update_history_sha256"]):
        raise ValueError("Restored history prefix differs")
    finite_tensors({"episodes": episodes, "updates": updates})
    return {"episodes": len(episodes), "optimizer_updates": len(updates),
            "episode_history_sha256": json_digest(episodes), "update_history_sha256": json_digest(updates)}


def validate_credit(data, config, step):
    q, replay = config.training.qmix, data["replay"]
    horizon = config.environment.episode_horizon
    chunks = (step // horizon) * math.ceil(horizon / q.recurrent_sequence_length_slots)
    if (replay["capacity"] != q.replay_capacity_sequences or replay["cursor"] != chunks % q.replay_capacity_sequences
            or len(replay["sequences"]) != min(chunks, q.replay_capacity_sequences)):
        raise ValueError("Replay geometry differs")
    for episode, records in replay["credit_records"].items():
        if len(records) != horizon:
            raise ValueError("Credit records omit slots")
        for slot, record in enumerate(records):
            if (record["slot"] != slot or record["global_step"] != int(episode) * horizon + slot
                    or not math.isclose(math.fsum(record["agent_reward"]), record["team_reward"], abs_tol=1e-9)):
                raise ValueError("Original environment responsibility conservation differs")
    for sequence in replay["sequences"]:
        if sequence["hidden"].shape[-1] != q.gru_hidden_dimension:
            raise ValueError("Shared replay hidden dimension differs")
        finite_tensors({key: sequence[key] for key in ("reward", "state", "hidden", "target_hidden")})
    samples = {key: sum(r[key] for r in data["updates"]) for key in
               ("route_credit_samples", "task_value_samples", "tx_pair_samples")}
    # Original ON intentionally predates the newer passive sample-count fields.
    # Preserve its exact logging behavior rather than inventing missing telemetry.
    samples["responsibility_label_samples"] = (sum(r["responsibility_label_samples"] for r in data["updates"])
        if all("responsibility_label_samples" in r for r in data["updates"]) else None)
    credit = data["credit_collection_state"]
    if step >= 8000 and (credit["pair_count"] <= 0 or any(value is not None and value <= 0 for value in samples.values())
                        or not any(r["responsibility_loss"] > 0 for r in data["updates"])):
        raise ValueError("Retained Route/value/TX/individual target signals missing")
    return {"shadow_steps": credit["total_shadow_steps"], "paired_labels": credit["pair_count"],
            "sample_uses_in_updates_not_unique_labels": samples, "responsibility_conservation": True}


def validate_training(config, step, *, previous=None, restore_verification=None):
    import torch
    from ..models.qmix_trainer import load_checkpoint
    from ..models.qmix_continuation import continuation_fingerprint
    paths, proofs = config.artifact_paths(), {}
    final = None
    for point in (step - config.training.qmix.checkpoint_interval_steps, step):
        path = Path(paths["checkpoint_directory"]) / ("final.pt" if point == step else f"step_{point:06d}.pt")
        data = load_checkpoint(path)
        if (data["steps"] != point or data["config_hash"] != config.config_hash
                or data["kind"] != ("final" if point == step else "periodic")
                or data["next_episode"] != point // config.environment.episode_horizon
                or data["update_count"] != expected_updates(config, point)
                or data["runtime"] != {"torch": str(torch.__version__), "device": config.training.mappo.training_device}):
            raise ValueError("Actual checkpoint budget/config/runtime differs")
        history = validate_history(data, config, point, previous)
        optimizer, credit = validate_optimizer(data, config), validate_credit(data, config, point)
        finite_tensors({"online": data["online"], "target": data["target"], "optimizer": data["optimizer"]})
        if previous is not None:
            extension = data["budget_extension"]
            if (extension["continuation_source_sha256"] != continuation_fingerprint()
                    or extension["replayed_environment_steps"] != 0
                    or extension["restored_environment_steps"] != previous["factual_steps"]
                    or extension["restored_optimizer_updates"] != previous["optimizer_updates"]
                    or extension["ancestors"][-1]["sha256"] != previous["source_checkpoint_sha256"]
                    or extension["restored_state_sha256"] != restore_verification["full_state_sha256"]):
                raise ValueError("Complete restored state provenance differs")
        proofs[str(point)] = {"path": str(path.resolve()), "sha256": digest(path), **history, **credit,
                              "optimizer_parameter_groups": optimizer}
        if point == step:
            final = data
    aggregate = read_json(paths["aggregate_metrics"])
    if (aggregate["environment_steps"] != step or aggregate["optimizer_updates"] != final["update_count"]
            or aggregate["episodes"] != final["episodes"] or aggregate["updates"] != final["updates"]
            or read_json(paths["config_snapshot"]) != config.snapshot_dict()):
        raise ValueError("Saved aggregate or config differs from actual training")
    rows = validate_training_csv(paths["dashboard_csv"], paths["raw_metrics"], final["episodes"])
    from PIL import Image
    with Image.open(paths["dashboard_png"]) as image:
        image.load()
        if min(image.size) < 100:
            raise ValueError("Training diagnostic dashboard unusable")
    last = proofs[str(step)]
    return {"schema": "credit_evidence_training.v1", "status": "PASS", "seed": config.seed,
            "config_hash": config.config_hash, "factual_steps": step, "episodes": last["episodes"],
            "optimizer_updates": last["optimizer_updates"], "source_checkpoint": last["path"],
            "source_checkpoint_sha256": last["sha256"], "episode_history_sha256": last["episode_history_sha256"],
            "update_history_sha256": last["update_history_sha256"], "checkpoints": proofs, **rows,
            "initialization": "from_zero" if previous is None else "engineering_full_state_extension",
            "source_and_config_strict": True, "old_on_missing_telemetry_not_fabricated": True}
