"""Run the authorized seed42 fixed/gated training chains in order."""

from collections import Counter
from pathlib import Path
import math
import os

from .d_lr_campaign import (
    CampaignState, ROOT, STAGES, digest, expected_updates, finite_tensors, json_digest,
    parse_resume_check, publish, run_logged,
)


CAMPAIGN = ROOT / "logs/ablations/d-main-to-route/campaign_20261118"
PROFILES = Path("experiments/ablations/d-main-to-route")
OUTPUT_KINDS = ("logs", "plots", "dashboard_logs")
VARIANTS = ("fixed", "gated")


def phase_configs():
    from ..config import load_run_config
    from ..models.qmix_continuation import validate_budget_extension

    phases = []
    for variant in VARIANTS:
        profile = PROFILES / f"d-main-to-route-{variant}-seed42-40k.json"
        prior = None
        for step in STAGES:
            stem = f"ablations/d-main-to-route/{variant}/seed42/{step // 1000}k"
            overrides = {
                "training.qmix.max_training_environment_steps": step,
                "training.qmix.max_training_episodes": step // 500,
                **{f"output.{folder}_dir": f"{folder}/{stem}" for folder in OUTPUT_KINDS},
            }
            config = load_run_config(ROOT / profile, cli_overrides=overrides)
            reference = load_run_config(ROOT / f"experiments/strong-baselines/configs/c-feature-credit-qmix-seed42-{step // 1000}k.json")
            candidate = config.resolved_dict()
            baseline = reference.resolved_dict()
            if candidate["training"]["qmix"].pop("c_feature_backbone_mode") != f"dual_main_to_route_{variant}_v1":
                raise ValueError("training architecture differs from the authorized variant")
            for folder in OUTPUT_KINDS:
                key = f"{folder}_dir"
                target = ROOT / candidate["output"][key]
                if target.resolve() != target or target.exists():
                    raise FileExistsError(f"expected a fresh isolated training stage: {target}")
                candidate["output"][key] = baseline["output"][key]
            if candidate != baseline or config.seed != 42 or config.training.mappo.training_device != "cuda":
                raise ValueError("training configuration differs from the verified seed42 protocol")
            if prior is not None:
                validate_budget_extension(prior, config)
            args = ["main.py", "--config", str(profile)]
            for key, value in overrides.items():
                args.extend(("--set", f"{key}={value}"))
            phases.append((variant, step, config, args))
            prior = config
    return phases


def replay_metrics(data, first_episode):
    """Derive expiry and action/service counts from saved factual training data."""
    outcomes = Counter()
    routes = Counter()
    tx_proposed = tx_accepted = cpu_active = 0
    replay = data["replay"]
    for episode in range(first_episode, data["next_episode"]):
        for slot in replay["credit_records"][episode]:
            outcomes.update(task["outcome"] for task in slot["terminals"])
            routes.update(str(choice["route"]) for choice in slot["decisions"])
    for sequence in replay["sequences"]:
        if sequence["episode"] < first_episode:
            continue
        for proposals, executed in zip(sequence["proposals"][0], sequence["executed"], strict=True):
            tx_proposed += sum(action["tx_select"] != "idle" for action in proposals)
            tx_accepted += sum(action["communication"]["accepted"] for action in executed)
            cpu_active += sum(action["cpu"]["active"] for action in executed)
    rows = data["episodes"][first_episode:]
    generated = sum(row["generated"] for row in rows)
    completed = sum(row["completed"] for row in rows)
    if outcomes["done"] != completed or sum(outcomes.values()) != generated:
        raise ValueError("factual terminal counts disagree with episode history")
    return {
        "episodes": len(rows), "generated": generated, "completed": completed,
        "expired": outcomes["expired"], "truncated": outcomes["truncated"],
        "completion_rate": completed / generated if generated else None,
        "expiration_rate": outcomes["expired"] / generated if generated else None,
        "mean_episode_return": math.fsum(row["reward"] for row in rows) / len(rows),
        "total_energy_j": math.fsum(row["total_energy_j"] for row in rows),
        "route_active_actions": dict(routes), "tx_proposed": tx_proposed, "tx_accepted": tx_accepted,
        "cpu_active": cpu_active,
    }


def gate_metrics(data, config):
    """Measure checkpoint gate outputs on saved observations. No environment calls."""
    import torch
    from ..models.ca_gat_mappo import ActorTensorBatch
    from ..models.factorized_gat_qmix import build_qmix_agent

    model = build_qmix_agent(config).eval().requires_grad_(False)
    model.load_state_dict({k.removeprefix("agent."): v for k, v in data["online"].items()
                           if k.startswith("agent.")}, strict=True)
    gate = model.route_cross_residual.gate
    upper = data["implementation_contract"]["architecture"]["cross_residual"]["maximum_weight"]
    groups = {"fixed_observations": range(min(4, data["next_episode"])),
              "recent_observations": range(max(0, data["next_episode"] - 4), data["next_episode"])}
    result = {}
    with torch.inference_mode():
        for name, episodes in groups.items():
            values = []
            for seq in data["replay"]["sequences"]:
                if seq["episode"] not in episodes:
                    continue
                batch = ActorTensorBatch(**seq["actor"])
                main = model.backbone._spatial_features(batch)[0]
                route = model.backbone._spatial_features(batch, private=True)[0]
                values.append((upper * gate(torch.cat((route, main), dim=-1)).sigmoid()).flatten())
            observed = torch.cat(values).double()
            if not torch.isfinite(observed).all():
                raise ValueError("nonfinite gate output")
            result[name] = {
                "episodes": list(episodes), "samples": observed.numel(),
                "mean": float(observed.mean()), "std": float(observed.std(unbiased=False)),
                "min": float(observed.min()), "max": float(observed.max()),
                "near_zero_fraction": float((observed <= upper * 0.05).double().mean()),
                "near_upper_fraction": float((observed >= upper * 0.95).double().mean()),
            }
    return result


def validate_stage(config, checkpoint, step, previous):
    import torch
    from ..models.qmix_continuation import load_continuation_checkpoint

    torch.set_num_threads(1)
    data = load_continuation_checkpoint(checkpoint)
    episodes = data["episodes"]
    updates = data["updates"]
    horizon = config.environment.episode_horizon
    start_steps = previous["factual_steps"] if previous else 0
    first_episode = start_steps // horizon
    if (data["kind"] != "final" or data["config_hash"] != config.config_hash
            or data["steps"] != step or data["next_episode"] != step // horizon
            or len(episodes) != step // horizon
            or data["update_count"] != expected_updates(config, step) or len(updates) != data["update_count"]
            or not data["optimizer"]["state"] or not data["runtime"]["device"].startswith("cuda")):
        raise ValueError("final checkpoint has unexpected identity or incomplete training state")
    if previous and (
        json_digest(episodes[:first_episode]) != previous["episode_history_sha256"]
        or json_digest(updates[:previous["optimizer_updates"]]) != previous["update_history_sha256"]
    ):
        raise ValueError("restored histories differ from the preceding stage")
    if any(not Path(config.artifact_paths()[key]).is_file() for key in
           ("config_snapshot", "raw_metrics", "aggregate_metrics", "dashboard_csv", "dashboard_png")):
        raise FileNotFoundError("training did not publish its complete artifact set")
    finite_tensors({key: data[key] for key in ("online", "target", "optimizer", "episodes", "updates")})
    latest_updates = updates[expected_updates(config, start_steps):]
    gradient_norms = [row["gradient_norm"] for row in latest_updates]
    receipt = {
        "status": "PASS", "factual_steps": step, "seed": config.seed, "run_id": config.run_id,
        "config_hash": config.config_hash, "checkpoint_path": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "optimizer_updates": len(updates), "episode_history_sha256": json_digest(episodes),
        "update_history_sha256": json_digest(updates), "last_episode": episodes[-1],
        "new_stage": replay_metrics(data, first_episode),
        "gradient_norm": {"max": max(gradient_norms), "mean": math.fsum(gradient_norms) / len(gradient_norms),
                          "clipped_updates": sum(value > 10.0 for value in gradient_norms),
                          "updates": len(gradient_norms)},
        "shadow": data["credit_collection_state"],
    }
    if config.training.qmix.c_feature_backbone_mode == "dual_main_to_route_gated_v1":
        receipt["gates"] = gate_metrics(data, config)
    return receipt


def main():
    from ..models.qmix_trainer import implementation_fingerprints

    phases = phase_configs()
    fingerprints = implementation_fingerprints()
    profile_hashes = {variant: digest(ROOT / PROFILES / f"d-main-to-route-{variant}-seed42-40k.json")
                      for variant in VARIANTS}
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    with (CAMPAIGN / "launch.claim").open("x", encoding="ascii") as claim:
        claim.write(str(os.getpid()))
    publish(CAMPAIGN / "plan.json", {
        "seed": 42, "profile_sha256": profile_hashes, "scientific_source_sha256": fingerprints,
        "stages": [{"variant": variant, "target": step, "arguments": args,
                    "config_hash": config.config_hash, "run_id": config.run_id}
                   for variant, step, config, args in phases],
    })
    state_path = CAMPAIGN / "run_state.json"
    publish(state_path, {"status": "running", "supervisor_pid": os.getpid(), "active_child_pid": None,
                         "completed_stages": []})
    state = CampaignState(state_path)
    state.start()
    previous = None
    completed = []
    try:
        for variant, step, config, args in phases:
            if (implementation_fingerprints() != fingerprints or
                    digest(ROOT / args[2]) != profile_hashes[variant]):
                raise ValueError("training sources or profile changed after launch")
            directory = CAMPAIGN / variant / f"{step // 1000}k"
            if step == STAGES[0]:
                previous = None
            state.update(variant=variant, target_steps=step, phase="resume_check" if previous else "training",
                         known_completed_steps=previous["factual_steps"] if previous else 0)
            if previous:
                args = [*args, "--resume-from", previous["checkpoint_path"], "--extend-training-budget"]
                output = run_logged([*args, "--check-resume"], directory / "resume_check.log", state)
                publish(directory / "resume_check.json", parse_resume_check(
                    output, source_steps=previous["factual_steps"], source_updates=previous["optimizer_updates"],
                    target_steps=step,
                ))
            state.update(phase="training")
            result = run_logged(args, directory / "train.log", state, config=config)
            if "status=completed" not in result:
                raise RuntimeError("missing successful training completion marker")
            state.update(phase="stage_validation")
            checkpoint = ROOT / config.artifact_paths()["final_checkpoint"]
            previous = validate_stage(config, checkpoint, step, previous)
            receipt_path = directory / "validation.json"
            publish(receipt_path, previous)
            completed.append(str(receipt_path))
            state.update(completed_stages=completed, phase="stage_accepted")
            print(f"{variant} {step}: PASS", flush=True)
        state.update(status="completed", phase="completed")
    except BaseException as exc:
        state.update(status="failed", phase="failed", error=str(exc))
        raise
    finally:
        state.close()


if __name__ == "__main__":
    main()
