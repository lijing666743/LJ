"""Frozen B/LW comparison of the four approved seed42 40k checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from b_dual_gru_campaign import csv_text, digest


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
PREFIX = "b_lw_dual_gru_cross_20261127"
SEEDS = list(range(2026112000, 2026112010))
CONDITIONS = ("B", "LW")
RUN_KEYS = {
    ("B", "shared"): "d_shared_seed42",
    ("B", "dual_gru"): "b_dual_gru_seed42",
    ("LW", "shared"): "lw_d_shared_seed42",
    ("LW", "dual_gru"): "lw_dual_gru_seed42",
}
MODES = {"shared": "shared_single_v1", "dual_gru": "shared_graph_dual_gru_v1"}
LW_CAMPAIGN = LOGS / "lw_dual_gru_campaign_20261125"
BOOTSTRAP_SEED = 20261119
BOOTSTRAP_SAMPLES = 10_000


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]


def out(suffix):
    return LOGS / f"{PREFIX}_{suffix}"


def archived_results(runs):
    """Verify the four complete archive cells before selecting work."""
    old_root = LOGS / "complexity/cfc-qmix/complexity-v1-02/screen/D-Shared"
    receipt = old_root / "validation.json"
    screen_proof = read(LOGS / "complexity_frozen_validation.json")
    if screen_proof["status"] != "PASS" or screen_proof["screen_seeds"] != SEEDS:
        raise ValueError("Unregistered historical complexity screen")
    if digest(receipt) != screen_proof["worker_receipts"]["D-Shared"]:
        raise ValueError("Historical B D-Shared receipt changed")
    proof = read(receipt)
    register = {
        ("B", "shared"): (proof, old_root / "episodes.jsonl", proof["episodes_sha256"]),
    }
    lw_proof = read(LW_CAMPAIGN / "round2_comparison.json")
    if lw_proof["status"] != "PASS" or lw_proof["scene_seeds"] != SEEDS:
        raise ValueError("Unregistered historical LW campaign")
    for label in MODES:
        proof = lw_proof["proofs"][label]
        register["LW", label] = proof, Path(proof["raw"]), proof["raw_sha256"]

    cells, sources = {}, []
    for key, (proof, raw, checksum) in register.items():
        run = runs[key]
        if (proof["status"] != "PASS" or proof["network_updates"] != 0 or proof["exploration"]
                or proof["checkpoint_sha256"] != run["checkpoint_sha256"]
                or proof["source_config_hash"] != run["config_hash"] or digest(raw) != checksum):
            raise ValueError(f"Historical source or frozen protocol differs for {key}")
        rows = lines(raw)
        for condition in CONDITIONS if key[0] == "B" else ("LW",):
            selected = [row for row in rows if row["condition"] == condition]
            if [row["evaluation_seed"] for row in selected] != SEEDS:
                raise ValueError(f"Historical scene list differs for {key} in {condition}")
            cells[*key, condition] = selected
        sources.append({"training_condition": key[0], "model": key[1],
                        "raw": raw.relative_to(ROOT).as_posix(), "raw_sha256": checksum})
    return cells, sources


def pairing_checks(rows, expected, condition, screen):
    for row, ref in zip(rows, expected, strict=True):
        metrics = screen.record_metrics(row)
        if (row["condition"] != condition or row["episode_horizon"] != 500
                or row["evaluation_seed"] != ref["evaluation_seed"]
                or row["external_trace_sha256"] != ref["external_trace_sha256"]
                or row["arrival_trace_sha256"] != ref["arrival_trace_sha256"]
                or metrics["generated"] != ref["metrics"]["generated"]):
            raise ValueError(f"External trajectory or arrival mismatch in {condition} {ref['evaluation_seed']}")


def worker(runner, key, condition, target, reference):
    import torch
    from src.evaluation import cfc_qmix_complexity as screen
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    if (runner.agent.training or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                                    for p in runner.agent.parameters())):
        raise ValueError("Evaluation actor must be frozen CPU float32")
    before = state_digest(runner.agent.state_dict())
    contract = screen.identity(screen.environment_contract(target))
    rows = []
    with (
        patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen worker cannot train")),
        patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen worker cannot optimize")),
    ):
        for ref in reference:
            seed = ref["evaluation_seed"]
            row = screen.run_episode(runner, target, key[1], condition, seed, contract)
            pairing_checks([row], [ref], condition, screen)
            rows.append(row)
            metrics = row["metrics"]
            print(f"{key[0]} trained {key[1]} on {condition} {seed}: "
                  f"{metrics['completed']}/{metrics['generated']}", flush=True)
    if runner.agent.training or state_digest(runner.agent.state_dict()) != before:
        raise ValueError("Actor weights changed during frozen evaluation")
    return rows, before


def lw_shared_worker(runs, cells):
    """Use the same source runtime as the archived LW D-Shared evaluation."""
    sys.path.insert(0, str(ROOT))
    import torch
    from src.artifacts import atomic_write_text
    from src.config import load_run_config
    from src.evaluation.cfc_qmix_complexity import environment_contract
    from src.evaluation.cfc_qmix_lw_report import evaluation_target
    from src.evaluation.qmix_runner import QMIXEvaluationRunner, evaluation_fingerprints
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import implementation_fingerprints

    key = "LW", "shared"
    run = runs[key]
    checkpoint = ROOT / run["checkpoint"]
    previous = read(LW_CAMPAIGN / "round2_comparison.json")["proofs"]["shared"]
    registered = read(LW_CAMPAIGN / "shared_evaluation_input.json")
    if Path(registered["runtime"]).resolve() != ROOT:
        raise ValueError("LW D-Shared historical source runtime differs")
    source = load_run_config(ROOT / run["snapshot"])
    if source.config_hash != run["config_hash"] or source.seed != 42:
        raise ValueError("LW D-Shared source snapshot differs")
    code_before = {**implementation_fingerprints(), **evaluation_fingerprints()}
    torch.set_num_threads(1)
    runner = QMIXEvaluationRunner(evaluation_target(source, "LW", SEEDS), checkpoint,
                                  device="cpu", expected_training_steps=40_000)
    if (runner.checkpoint_hash != run["checkpoint_sha256"]
            or state_digest(runner.agent.state_dict()) != previous["actor_sha256"]):
        raise ValueError("LW D-Shared frozen actor differs")
    target = evaluation_target(source, "B", SEEDS)
    baseline = load_run_config(ROOT / runs["B", "shared"]["snapshot"])
    if environment_contract(target) != environment_contract(baseline):
        raise ValueError("LW D-Shared crossing differs from the B condition")
    rows, actor = worker(runner, key, "B", target, cells["B", "shared", "B"])
    if digest(checkpoint) != runner.checkpoint_hash or any(digest(ROOT / p) != sha for p, sha in code_before.items()):
        raise ValueError("LW D-Shared source changed during evaluation")
    result = {"status": "PASS", "actor_sha256": actor, "network_updates": 0,
              "checkpoint_sha256": runner.checkpoint_hash, "runtime": ".", "source_sha256": code_before,
              "rows": rows}
    atomic_write_text(out("lw_shared_on_b.json"), json.dumps(result, indent=2, allow_nan=False) + "\n")


def publish(cells, archived, sources, runs, code_files):
    import numpy as np
    from src.artifacts import atomic_write_text_group
    from src.evaluation import cfc_qmix_complexity as screen

    models, scenes, totals = [], [], {}
    for key, rows in cells.items():
        train, label, condition = key
        identity = {"training_condition": train, "model": label, "evaluation_condition": condition}
        models.append({**identity, **screen.summarize(rows), "origin": "archive" if key in archived else "new"})
        scenes.extend({**identity, "scene_seed": row["evaluation_seed"],
                       "external_trace_sha256": row["external_trace_sha256"],
                       "arrival_trace_sha256": row["arrival_trace_sha256"], **screen.record_metrics(row)}
                      for row in rows)
        totals[key] = np.array([(row["metrics"]["completed"], row["metrics"]["generated"]) for row in rows])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(SEEDS), size=(BOOTSTRAP_SAMPLES, len(SEEDS)))
    gaps, points, samples = [], {}, {}

    def interval(values):
        lo, hi = np.quantile(values, (0.025, 0.975))
        return {"ci95_low_pp": float(lo), "ci95_high_pp": float(hi)}

    for train in CONDITIONS:
        for condition in CONDITIONS:
            dual, shared = (totals[train, label, condition] for label in ("dual_gru", "shared"))
            delta = dual[:, 0] - shared[:, 0]
            generated = shared[:, 1]
            key = train, condition
            points[key] = float(100 * delta.sum() / generated.sum())
            samples[key] = 100 * delta[draws].sum(axis=1) / generated[draws].sum(axis=1)
            gaps.append({"training_condition": train, "evaluation_condition": condition,
                         "completed_difference": int(delta.sum()), "dual_minus_shared_pp": points[key],
                         **interval(samples[key]), "wins": int((delta > 0).sum()),
                         "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum())})

    effects = []
    for factor, fixed in (("evaluation", "training"), ("training", "evaluation")):
        for condition in CONDITIONS:
            a, b = ((condition, "B"), (condition, "LW")) if fixed == "training" else (("B", condition), ("LW", condition))
            effects.append({"changed_condition": factor, "fixed_condition": condition,
                            "change_in_dual_minus_shared_pp": points[b] - points[a],
                            **interval(samples[b] - samples[a])})
    artifacts = {
        "model_summary.csv": csv_text(models), "scenes.csv": csv_text(scenes),
        "structure_gaps.csv": csv_text(gaps), "condition_effects.csv": csv_text(effects),
    }
    proof = {
        "status": "PASS", "seeds": SEEDS, "training_seed": 42, "training_steps_per_checkpoint": 40_000,
        "new_frozen_episodes": len(scenes) - len(archived) * len(SEEDS),
        "reused_frozen_episodes": len(archived) * len(SEEDS), "network_updates": 0,
        "device": "cpu", "exploration": False, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "scope": "One training seed and ten paired development scenarios",
        "models": models, "gaps": gaps, "condition_effects": effects, "sources": sources,
        "checkpoint_sha256": {RUN_KEYS[key]: run["checkpoint_sha256"] for key, run in runs.items()},
        "source_sha256": code_files,
        "files_sha256": {out(name).name: hashlib.sha256(value.encode()).hexdigest()
                         for name, value in artifacts.items()},
    }
    artifacts["validation.json"] = json.dumps(proof, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    atomic_write_text_group(((out(name), value) for name, value in artifacts.items()),
                            group_name="B/LW frozen cross comparison")
    print(f"PASS: {proof['new_frozen_episodes']} new + {proof['reused_frozen_episodes']} reused episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--lw-shared-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    recorded = read(LOGS / "experiment_batches.json")["runs"]
    runs = {key: recorded[name] for key, name in RUN_KEYS.items()}
    cells, sources = archived_results(runs)
    if args.lw_shared_worker:
        lw_shared_worker(runs, cells)
        return
    archived = set(cells)
    runtime = ROOT / runs["LW", "dual_gru"]["frozen_runtime"]
    runtime_hashes = read(LOGS / "lw_shared_graph_dual_gru_seed42_40k_20261125_preflight.json")["runtime_source_hashes"]
    if any(digest(runtime / path) != value for path, value in runtime_hashes.items()):
        raise ValueError("Pinned model-runtime source changed")
    sys.path.insert(0, str(runtime))
    import torch
    from src.artifacts import atomic_write_text, require_artifact_targets_absent
    from src.config import load_run_config
    from src.evaluation import cfc_qmix_complexity as screen
    from src.evaluation.cfc_qmix_lw_report import evaluation_target
    from src.evaluation.qmix_runner import QMIXEvaluationRunner, evaluation_fingerprints
    from src.models.qmix_continuation import state_digest

    if not Path(sys.modules[QMIXEvaluationRunner.__module__].__file__).resolve().is_relative_to(runtime):
        raise RuntimeError("Scientific imports escaped the pinned runtime")
    torch.set_num_threads(1)
    code_files = {**runtime_hashes, **evaluation_fingerprints()}
    expected = {condition: cells["B", "shared", condition] for condition in CONDITIONS}
    for key, rows in cells.items():
        pairing_checks(rows, expected[key[2]], key[2], screen)
    targets = {}
    for key, run in runs.items():
        source = load_run_config(ROOT / run["snapshot"])
        if (source.config_hash != run["config_hash"] or source.seed != 42
                or source.training.qmix.c_feature_backbone_mode != MODES[key[1]]
                or run["steps"] != 40_000
                or digest(ROOT / run["checkpoint"]) != run["checkpoint_sha256"]):
            raise ValueError(f"Wrong registered 40k weight or snapshot for {key}")
        make = screen.target_config if key[0] == "B" else evaluation_target
        targets[key] = {condition: make(source, condition, SEEDS) for condition in CONDITIONS}
        for condition in CONDITIONS:
            contract = screen.environment_contract(targets[key][condition])
            baseline = screen.environment_contract(targets["B", "shared"][condition])
            if contract != baseline:
                raise ValueError(f"Effective {condition} evaluation contract differs for {key}")
    missing = [(key, condition) for key in runs for condition in CONDITIONS if (*key, condition) not in cells]
    if len(missing) != 4:
        raise ValueError("Unexpected crossing scope")
    for name in ("validation.json", "model_summary.csv", "scenes.csv", "structure_gaps.csv", "condition_effects.csv"):
        require_artifact_targets_absent((out(name),), group_name="Cross comparison summary")
    if args.check_only:
        print(f"PASS: 4 verified checkpoints, 40 reusable episodes, missing cells: {missing}")
        return

    actor_proofs = read(LW_CAMPAIGN / "round2_comparison.json")["proofs"]
    b_proof = read(LOGS / "b_shared_graph_dual_gru_seed42_40k_20261126_evaluation_validation.json")
    b_dual = runs["B", "dual_gru"]
    if (b_proof["status"], b_proof["checkpoint_sha256"], b_proof["source_run_id"]) != (
            "PASS", b_dual["checkpoint_sha256"], b_dual["run_id"]):
        raise ValueError("Historical B dual-GRU actor proof differs")
    active_key, runner = None, None
    for key, condition in missing:
        run = runs[key]
        expected_actor = b_proof["actor_sha256"] if key[0] == "B" else actor_proofs[key[1]]["actor_sha256"]
        cell_file = out(f"{key[0].lower()}_{key[1]}_on_{condition.lower()}.json")
        if key == ("LW", "shared") and not cell_file.exists():
            subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()),
                            "--lw-shared-worker"], cwd=ROOT, check=True)
        if cell_file.exists():
            saved = read(cell_file)
            if (saved["status"] != "PASS" or saved["network_updates"] != 0
                    or saved["checkpoint_sha256"] != run["checkpoint_sha256"]
                    or saved["actor_sha256"] != expected_actor):
                raise ValueError(f"Existing cell differs from its frozen source: {cell_file}")
            rows = saved["rows"]
        else:
            if key != active_key:
                checkpoint = ROOT / run["checkpoint"]
                runner = QMIXEvaluationRunner(targets[key][key[0]], checkpoint, device="cpu", expected_training_steps=40_000)
                if runner.checkpoint_hash != run["checkpoint_sha256"] or state_digest(runner.agent.state_dict()) != expected_actor:
                    raise ValueError(f"Checkpoint actor differs from previous frozen proof for {key}")
                active_key = key
            rows, actor = worker(runner, key, condition, targets[key][condition], expected[condition])
            saved = {"status": "PASS", "actor_sha256": actor, "network_updates": 0,
                     "checkpoint_sha256": run["checkpoint_sha256"], "rows": rows}
            atomic_write_text(cell_file, json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        pairing_checks(rows, expected[condition], condition, screen)
        cells[*key, condition] = rows
        sources.append({"training_condition": key[0], "model": key[1], "evaluation_condition": condition,
                        "raw": cell_file.relative_to(ROOT).as_posix(), "raw_sha256": digest(cell_file),
                        "runtime": saved.get("runtime", runtime.relative_to(ROOT).as_posix())})
    if any(digest(ROOT / run["checkpoint"]) != run["checkpoint_sha256"] for run in runs.values()):
        raise ValueError("Checkpoint bytes changed during evaluation")
    if any(digest(runtime / path) != value for path, value in code_files.items()):
        raise ValueError("Scientific source changed during evaluation")
    publish(cells, archived, sources, runs, code_files)


if __name__ == "__main__":
    main()
