"""Actual uniform-TD history, optimizer, replay, checkpoint and artifact checks."""
import math
from pathlib import Path
from .d_lr_campaign import digest,read_json,json_digest,finite_tensors,expected_updates,validate_training_csv
from .d_responsibility_campaign import validate_optimizer,validate_credit
RESPONSIBILITY_MODE="uniform_td_on_v1"

def validate_history(data,config,step,previous=None):
    from ..env.randomness import derive_training_episode_seed
    horizon=config.environment.episode_horizon
    episodes,updates=data["episodes"],data["updates"]
    if len(episodes)!=step//horizon or len(updates)!=expected_updates(config,step):raise ValueError("uniform history count differs")
    for i,row in enumerate(episodes):
        if (row["episode"]!=i or row["epoch"]!=i+1 or row["seed"]!=42 or row["environment_steps"]!=(i+1)*horizon or row["environment_seed"]!=derive_training_episode_seed(42,i) or row["c_feature_backbone_mode"]!="shared_single_v1" or row.get("responsibility_td_supervision_mode")!=RESPONSIBILITY_MODE):raise ValueError("uniform episode identity differs")
    for i,row in enumerate(updates):
        if row["update"]!=i+1 or not 0<row["environment_steps"]<=step or row["target_updated"]!=((i+1)%config.training.qmix.target_update_interval_updates==0):raise ValueError("uniform update clock differs")
        if (not math.isclose(row.get("responsibility_supervision_coefficient",-1),1.,abs_tol=1e-8) or not math.isclose(row.get("uniform_auxiliary_label_indicator",-1),1.,abs_tol=1e-8) or row.get("responsibility_applied_samples",0)<=0 or row["responsibility_applied_samples"]!=row["responsibility_label_samples"] or not math.isclose(row["responsibility_optimized_loss"],row["responsibility_loss"],abs_tol=1e-8)):raise ValueError("uniform auxiliary optimization or labels not applied")
    if previous is not None and (json_digest(episodes[:previous["episodes"]])!=previous["episode_history_sha256"] or json_digest(updates[:previous["optimizer_updates"]])!=previous["update_history_sha256"]):raise ValueError("uniform restored history prefix changed")
    finite_tensors({"episodes":episodes,"updates":updates})
    return {"episodes":len(episodes),"optimizer_updates":len(updates),"episode_history_sha256":json_digest(episodes),"update_history_sha256":json_digest(updates),"previous_history_exact":None if previous is None else True,"responsibility_applied_samples":sum(r["responsibility_applied_samples"] for r in updates),"uniform_labels_and_coefficient_verified":True}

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
