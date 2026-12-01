"""Train ordinary D-Shared in six-UAV LW and evaluate four frozen CPU policies."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import traceback
from unittest.mock import patch

import b_shared_six_uav as source


ROOT, LOGS = source.ROOT, source.LOGS
PREFIX = "lw_shared_six_uav_seed42_40k_20261130"
SCENES = tuple(range(2026120140, 2026120170))
ORIGINAL, DIRECT, MARGIN, LLF = ARMS = ("original", "direct_edf", "margin_only", "llf")
PAIRS = ((DIRECT, ORIGINAL), (MARGIN, ORIGINAL), (LLF, ORIGINAL),
         (MARGIN, DIRECT), (MARGIN, LLF), (DIRECT, LLF))


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def configuration():
    document = source.read(source.CONFIG)
    environment = document["environment"]
    environment["arrival_probabilities"] = [round(p * 1.5, 8) for p in environment["arrival_probabilities"]]
    environment["shadowing_correlation_distance_m"] = 10.0
    for key in ("snapshot_filename", "raw_metrics_filename", "aggregate_metrics_filename"):
        document["output"][key] = document["output"][key].replace(source.PREFIX, PREFIX, 1)
    return document


def protocol():
    from src.env.randomness import derive_training_episode_seed

    prior = source.read(source.PROTOCOL)
    train_seeds = {derive_training_episode_seed(prior["training_seed"], episode)
                   for episode in range(prior["training_episodes"])}
    if set(SCENES) & (train_seeds | set(prior["evaluation_seeds"])):
        raise ValueError("Six-UAV LW evaluation scenes overlap training or prior B evaluation")
    files = (Path(__file__), source.CONFIG, source.PROTOCOL)
    return {
        **{key: prior[key] for key in ("training_seed", "training_steps", "training_episodes", "from_scratch",
                                     "training_cpu_selection", "within_queue_ordering", "candidate_neighbor_radius_m",
                                     "training_updates_in_evaluation", "exploration_in_evaluation", "margin_only",
                                     "timing", "timing_warmup_slots_per_episode", "bootstrap_draws", "interval_scope")},
        "condition": "six-UAV LW matched training and evaluation",
        "arrival_probabilities": configuration()["environment"]["arrival_probabilities"],
        "arrival_design": "six-UAV B arrival probabilities multiplied by 1.5",
        "shadowing_correlation_distance_m": 10.0,
        "evaluation_seeds": list(SCENES), "evaluation_arms": list(ARMS),
        "evaluated_episodes": len(SCENES) * len(ARMS),
        "evaluation_cpu_scope": "preserve native idle and the selected queue's highest-scored legal frequency",
        "llf": "rank all legal queue heads by slack at the actor's legal frequency, then deadline, task ID and source",
        "primary_contrasts": [f"{MARGIN}_minus_{arm}" for arm in (ORIGINAL, DIRECT, LLF)],
        "bootstrap_seed": 20261130,
        "source_sha256": {**prior["source_sha256"],
                          **{path.relative_to(ROOT).as_posix(): source.digest(path) for path in files}},
    }


def register():
    from src.artifacts import atomic_write_text_group

    source.inputs()
    files = ((output("config.json"), configuration()), (output("protocol.json"), protocol()))
    atomic_write_text_group(
        [(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n") for path, value in files],
        group_name="six-UAV LW registration")
    print("Registered six-UAV LW seed42 from scratch and 120 frozen evaluations", flush=True)


def inputs():
    from src.config import load_run_config

    baseline, _ = source.inputs()
    path = output("config.json")
    plan = source.read(output("protocol.json"))
    if source.read(path) != configuration() or plan != protocol():
        raise ValueError("The six-UAV LW configuration, protocol or source changed after registration")
    config = load_run_config(path)
    expected_env = replace(baseline.environment, arrival_probabilities=tuple(plan["arrival_probabilities"]),
                           shadowing_correlation_distance_m=10.0)
    if (config.environment != expected_env or config.seed != 42 or config.training != baseline.training
            or config.action != baseline.action or config.reward != baseline.reward
            or config.reproducibility != baseline.reproducibility or config.mode != "rl"
            or config.scenario_id != baseline.scenario_id or config.method_id != baseline.method_id
            or tuple(plan["arrival_probabilities"]) != (0.054, 0.072, 0.09, 0.108, 0.09, 0.126)):
        raise ValueError("LW must change only traffic and shadowing relative to the six-UAV B recipe")
    return config, plan


def publish(screen, records, plan, base, identity, write_path):
    import numpy as np
    import b_shared_six_uav_eval as frozen
    from src.artifacts import atomic_write_text_group

    rows = []
    period_ms = base.environment.slot_duration_s * 1000
    for scene, group in records.items():
        row = {"evaluation_seed": scene, "external_trace_sha256": group[ORIGINAL]["external_trace_sha256"]}
        for arm, episode in group.items():
            row.update({f"{arm}_{key}": episode["metrics"][key] for key in frozen.METRICS})
            row[f"{arm}_queue_changes"] = sum(episode["queue_changes"].values())
        for after, before in PAIRS:
            label = f"{after}_minus_{before}"
            delays = [period_ms * (a["completion_slot"] - b["completion_slot"])
                      for a, b in zip(group[after]["tasks"], group[before]["tasks"], strict=True)
                      if a["outcome"] == b["outcome"] == "done"]
            row[f"{label}_common_n"] = len(delays)
            row[f"{label}_common_ms_sum"] = sum(delays)
        rows.append(row)

    def column(key):
        return np.array([row[key] for row in rows])

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    generated = column(f"{ORIGINAL}_generated")
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(
        len(rows), size=(plan["bootstrap_draws"], len(rows)))
    contrasts = {}
    for after, before in PAIRS:
        label = f"{after}_minus_{before}"
        delta = column(f"{after}_completed") - column(f"{before}_completed")
        common = column(f"{label}_common_n")
        delay = column(f"{label}_common_ms_sum")
        sampled_common = common[draws].sum(axis=1)
        valid = sampled_common > 0
        contrasts[label] = {
            "completed_delta": int(delta.sum()),
            "delta_pp": float(100 * delta.sum() / generated.sum()),
            "paired_scene_interval_95_pp": interval(100 * delta[draws].sum(axis=1) / generated[draws].sum(axis=1)),
            "paired_scene_win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "common_completed": int(common.sum()),
            "common_delay_delta_ms": float(delay.sum() / common.sum()) if common.sum() else None,
            "common_delay_interval_95_ms": interval(delay[draws].sum(axis=1)[valid] / sampled_common[valid])
            if valid.any() else None,
        }
    pooled = {}
    for arm in ARMS:
        episodes = [group[arm] for group in records.values()]
        times = np.array([time for row in episodes for time in row["decision_times_ns"]]) / 1e6
        pooled[arm] = {**screen["summarize"](episodes),
                       "tx_energy_j": math.fsum(row["metrics"]["tx_energy_j"] for row in episodes),
                       "cpu_energy_j": math.fsum(row["metrics"]["cpu_energy_j"] for row in episodes),
                       "queue_changes": int(column(f"{arm}_queue_changes").sum()),
                       "decision_time_p50_ms": float(np.quantile(times, 0.5)),
                       "decision_time_p95_ms": float(np.quantile(times, 0.95)), "timed_decisions": int(times.size)}
    csv_text = frozen.broad.matched.PAIRED.csv_text(rows)
    report = {**identity, "status": "PASS", "condition": plan["condition"], "training_seed": base.seed,
              "training_updates": 0, "exploration": False, "evaluated_episodes": len(records) * len(ARMS),
              "pooled": pooled, "contrasts": contrasts,
              "by_scene_csv_sha256": hashlib.sha256(csv_text.encode()).hexdigest()}
    atomic_write_text_group(((write_path("evaluation_by_scene.csv"), csv_text),
                             (write_path("evaluation_summary.json"), json.dumps(report, indent=2, allow_nan=False) + "\n")),
                            group_name="six-UAV LW frozen CPU scheduling evaluation")
    print(f"Six-UAV LW: {report['evaluated_episodes']} frozen episodes verified", flush=True)


@contextmanager
def lw_scope():
    import b_shared_six_uav_eval as frozen

    original_select = frozen.select
    original_group = frozen.run_group

    def select(arm, proposal, mask, scores, support, delta_t, heads):
        if arm == LLF:
            return frozen.broad.choose_queue("llf", proposal, mask, scores, support, delta_t, heads)
        return original_select(arm, proposal, mask, scores, support, delta_t, heads)

    def run_group(*args, **kwargs):
        records = original_group(*args, **kwargs)
        for row in records.values():
            row["evaluation_run_id"] = row["evaluation_run_id"].replace("__six_uav_b__", "__six_uav_lw__")
        return records

    def log(*values, **kwargs):
        corrected = (value.replace("Six-UAV B", "Six-UAV LW").replace("three CPU frozen arms", "four CPU frozen arms")
                     if isinstance(value, str) else value for value in values)
        print(*corrected, **kwargs)

    with (patch.multiple(source, PREFIX=PREFIX, CONFIG=output("config.json"), PROTOCOL=output("protocol.json"),
                         PREFLIGHT=output("preflight.json")),
          patch.multiple(frozen, ARMS=ARMS, select=select, run_group=run_group, publish=publish),
          patch.object(source, "print", new=log, create=True),
          patch.object(frozen, "print", new=log, create=True)):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "preflight", "run", "evaluate"))
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error(f"Run from {ROOT}")
    source.archived.activate_runtime()
    if args.phase == "register":
        register()
        return
    config, plan = inputs()
    with lw_scope():
        if args.phase == "preflight":
            source.engineering(config, plan)
        elif args.phase == "evaluate":
            source.evaluate(config, plan)
        else:
            log_path = output("execution.log")
            with log_path.open("x", encoding="utf-8", buffering=1) as stream:
                print(f"Progress will be written to {log_path}", flush=True)
                with redirect_stdout(stream), redirect_stderr(stream):
                    try:
                        source.train(config)
                        source.evaluate(config, plan)
                    except Exception:
                        traceback.print_exc()
                        raise


if __name__ == "__main__":
    main()
