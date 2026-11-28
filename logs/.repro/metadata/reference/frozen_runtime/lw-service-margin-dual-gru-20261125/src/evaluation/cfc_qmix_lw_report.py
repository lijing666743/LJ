"""Evaluate the completed LW campaign and render its factual training curves."""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
import json
import math
import statistics
from unittest.mock import patch

from . import cfc_qmix_complexity as screen
from ..training.cfc_qmix_lw_campaign import load_protocol, output_root, stage_configs
from ..training.d_lr_campaign import digest, publish, read_json, workspace_path


def evaluation_target(source, condition, seeds):
    env = source.environment
    if (env.uav_count, env.episode_horizon, env.arrival_probabilities,
            env.shadowing_correlation_distance_m) != (4, 500, tuple(screen.HIGH_ARRIVALS), 10):
        raise ValueError("A final checkpoint is not from the registered LW scenario")
    if condition not in {"LW", "L", "B"}:
        raise ValueError(f"No approved LW evaluation condition: {condition}")
    allowed = {
        "arrival_probabilities": (screen.BASE_ARRIVALS if condition == "B" else tuple(screen.HIGH_ARRIVALS)),
        "shadowing_correlation_distance_m": 10.0 if condition == "LW" else 50.0,
    }
    target = screen.evaluation_config(replace(source, environment=replace(env, **allowed)), seeds)
    target.validate()
    return target


def frozen_rows(batch, protocol, finals, state):
    import torch
    from ..config import load_run_config
    from ..models.qmix_continuation import state_digest
    from ..models.qmix_trainer import QMIXTrainer
    from .qmix_runner import QMIXEvaluationRunner

    torch.set_num_threads(1)
    seeds = tuple(protocol["evaluation_seeds"])
    output = batch / "evaluation"
    output.mkdir(exist_ok=False)
    rows = []
    for model in protocol["models"]:
        label = model["label"]
        if state is not None:
            state.update(model=label, evaluation_episodes=len(rows))
        proof = finals[label]
        checkpoint = workspace_path(proof["checkpoint_path"])
        if digest(checkpoint) != proof["checkpoint_sha256"]:
            raise ValueError(f"Final checkpoint changed for {label}")
        source = load_run_config(checkpoint.parents[1] / "config_snapshot.yaml")
        baseline = evaluation_target(source, "LW", seeds)
        if (source.config_hash, source.seed, source.training.qmix.c_feature_backbone_mode,
                source.training.qmix.max_training_environment_steps) != (
                    proof["config_hash"], 42, model["backbone"], 40000,
                ):
            raise ValueError(f"Wrong training source for {label}")
        runner = QMIXEvaluationRunner(baseline, checkpoint, device="cpu", expected_training_steps=40000)
        initial_digest = state_digest(runner.agent.state_dict())
        if runner.checkpoint_hash != proof["checkpoint_sha256"] or any(
            parameter.requires_grad or parameter.dtype != torch.float32 or parameter.device.type != "cpu"
            for parameter in runner.agent.parameters()
        ):
            raise ValueError(f"Actor is outside the frozen CPU contract for {label}")
        raw = output / f"{model['key']}.jsonl"
        with (
            raw.open("x", encoding="utf-8", newline="\n") as stream,
            patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen evaluation cannot optimize")),
            patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen evaluation cannot train")),
        ):
            for condition in protocol["evaluation_conditions"]:
                target = evaluation_target(source, condition, seeds)
                contract_hash = screen.identity(screen.environment_contract(target))
                for seed in seeds:
                    row = screen.run_episode(runner, target, label, condition, seed, contract_hash)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"evaluation {label} {condition} {seed}: "
                          f"{row['metrics']['completed']}/{row['metrics']['generated']}", flush=True)
                    if state is not None:
                        state.update(evaluation_episodes=len(rows), evaluation_condition=condition,
                                     evaluation_scene=seed)
        if (runner.agent.training or state_digest(runner.agent.state_dict()) != initial_digest
                or digest(checkpoint) != proof["checkpoint_sha256"]):
            raise ValueError(f"Frozen source or parameters changed for {label}")
        publish(output / f"{model['key']}_validation.json", {
            "status": "PASS", "model": label, "episodes": len(seeds) * len(protocol["evaluation_conditions"]),
            "source_config_hash": source.config_hash, "checkpoint_sha256": runner.checkpoint_hash,
            "actor_sha256": initial_digest, "episodes_sha256": digest(raw),
            "training_steps": 0, "network_updates": 0, "exploration": False,
        })
        del runner
    return rows


def training_tables(protocol, finals):
    episodes, updates, stability = [], [], []
    for model in protocol["models"]:
        label = model["label"]
        final = finals[label]
        aggregate_path = workspace_path(final["checkpoint_path"]).parents[1] / "aggregate_metrics.json"
        aggregate = read_json(aggregate_path)
        if (aggregate["environment_steps"], aggregate["optimizer_updates"], len(aggregate["episodes"])) != (
            40000, 1249, 80,
        ):
            raise ValueError(f"Incomplete factual diagnostics for {label}")
        for row in aggregate["episodes"]:
            episodes.append({
                "model": label, "steps": row["environment_steps"], "reward": row["reward"],
                "generated": row["generated"], "completed": row["completed"],
                "loss": row["loss"], "total_energy_j": row["total_energy_j"],
            })
        norms = []
        for row in aggregate["updates"]:
            norms.append(row["gradient_norm"])
            updates.append({"model": label, "steps": row["environment_steps"], "gradient_norm": norms[-1]})
        latest = aggregate["episodes"][-10:]
        stability.append({
            "model": label, "optimizer_updates": len(norms), "mean_gradient_norm": statistics.fmean(norms),
            "gradient_norm_p95": statistics.quantiles(norms, n=100, method="inclusive")[94],
            "gradient_norm_max": max(norms), "gradient_clip_rate": sum(value > 10.0 for value in norms) / len(norms),
            "mean_return_last_10": statistics.fmean(row["reward"] for row in latest),
            "pooled_completion_last_10": sum(row["completed"] for row in latest) / sum(row["generated"] for row in latest),
            "shadow_steps": final["shadow"]["total_shadow_steps"], "tx_pair_labels": final["shadow"]["pair_count"],
            "source_aggregate_sha256": digest(aggregate_path),
        })
    return episodes, updates, stability


def plot_curves(episodes, updates, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    styles = {"D-Shared": ("#138576", "-"), "D": ("#3462AB", "--"), "D-Fixed": ("#AA512F", "-.")}
    for model, (color, linestyle) in styles.items():
        rows = [row for row in episodes if row["model"] == model]
        xs = [row["steps"] / 1000 for row in rows]
        trailing = [rows[max(0, i - 4):i + 1] for i in range(len(rows))]
        axes[0, 0].plot(xs, [statistics.fmean(r["reward"] for r in group) for group in trailing],
                        label=model, color=color, linestyle=linestyle)
        axes[0, 1].plot(xs, [100 * sum(r["completed"] for r in group) / sum(r["generated"] for r in group)
                             for group in trailing], color=color, linestyle=linestyle)
        loss = [statistics.fmean(real) if (real := [r["loss"] for r in group if r["loss"] is not None])
                else math.nan for group in trailing]
        axes[1, 0].plot(xs, loss, color=color, linestyle=linestyle)
        own_updates = [row for row in updates if row["model"] == model]
        norms = [row["gradient_norm"] for row in own_updates]
        axes[1, 1].plot([row["steps"] / 1000 for row in own_updates],
                        [statistics.fmean(norms[max(0, i - 79):i + 1]) for i in range(len(norms))],
                        color=color, linestyle=linestyle)
    for axis, label in zip(axes.flat, ("Episode return", "On-time completion (%)",
                                       "Training loss (half-MSE objective)", "Gradient norm before clipping")):
        axis.set(xlabel="Factual environment steps (thousands)", ylabel=label, xlim=(0, 40))
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    axes[1, 1].axhline(10, color="0.35", linewidth=0.9, linestyle=":")
    fig.suptitle("4 UAV · LW training · seed 42")
    destination.parent.mkdir(parents=True, exist_ok=True)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=180)
    plt.close(fig)
    with Image.open(io.BytesIO(png.getvalue())) as decoded:
        decoded.load()
        if decoded.size != (1800, 1260):
            raise ValueError("Unexpected learning curve dimensions")
    with destination.open("xb") as stream:
        stream.write(png.getvalue())


def finish_campaign(batch_id, protocol, finals, state=None):
    batch = output_root(batch_id)
    dashboard = output_root(batch_id, "dashboard_logs") / "comparison"
    figure = output_root(batch_id, "plots") / "comparison/learning_curves.png"
    if dashboard.exists() or figure.exists() or (batch / "comparison.json").exists():
        raise FileExistsError("Comparison output already exists")
    episodes, updates, stability = training_tables(protocol, finals)
    rows = frozen_rows(batch, protocol, finals, state)
    seeds = protocol["evaluation_seeds"]
    conditions = protocol["evaluation_conditions"]
    by_key, pairs = screen.validate_pairing(rows, conditions, seeds)
    summary = [
        {"condition": condition, "model": model["label"],
         **screen.summarize([by_key[condition, model["label"], seed] for seed in seeds])}
        for condition in conditions for model in protocol["models"]
    ]
    gaps = []
    for condition in conditions:
        lookup = {row["model"]: row["completion_ratio"] for row in summary if row["condition"] == condition}
        for model in ("D", "D-Fixed"):
            gaps.append({"condition": condition, "model": model,
                         "vs_d_shared_pp": 100 * (lookup[model] - lookup["D-Shared"])})
    dashboard.mkdir(parents=True, exist_ok=False)
    data = {
        dashboard / "evaluation_summary.csv": summary,
        dashboard / "paired_scenarios.csv": pairs,
        dashboard / "training_episodes.csv": episodes,
        dashboard / "training_updates.csv": updates,
        dashboard / "training_stability.csv": stability,
        dashboard / "completion_gaps.csv": gaps,
    }
    for path, values in data.items():
        screen.write_csv(path, values)
    plot_curves(episodes, updates, figure)
    publish(batch / "comparison.json", {
        "status": "PASS", "factual_training_steps": 120000, "training_seed": 42,
        "evaluation_episodes": len(rows), "paired_conditions": len(pairs), "evaluation_updates": 0,
        "evaluation_seeds": seeds, "evaluation_conditions": conditions,
        "summary": summary, "completion_gaps": gaps, "training_stability": stability,
        "learning_curve_windows": {"episode_return_completion_loss": 5, "gradient_norm_updates": 80},
        "learning_curve": str(figure), "artifacts_sha256": {str(path): digest(path) for path in (*data, figure)},
    })
    print(f"PASS: 120000 training steps, {len(rows)} paired frozen episodes; {batch / 'comparison.json'}", flush=True)


def manual_finals(batch_id, protocol):
    from ..training.d_main_to_route_campaign import validate_stage

    previous = {}
    for model, step, config, _ in stage_configs(batch_id, protocol):
        label = model["label"]
        checkpoint = workspace_path(config.artifact_paths()["final_checkpoint"])
        previous[label] = validate_stage(config, checkpoint, step, previous.get(label))
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    batch = output_root(args.batch_id)
    state_path = batch / "run_state.json"
    if state_path.exists() and read_json(state_path)["status"] in {"scheduled", "running"}:
        raise RuntimeError("The scheduled campaign still owns this batch")
    plan = load_protocol()
    receipts = batch / "final_checkpoints.json"
    finals = read_json(receipts) if receipts.exists() else manual_finals(args.batch_id, plan)
    finish_campaign(args.batch_id, plan, finals)


if __name__ == "__main__":
    main()
