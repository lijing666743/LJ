"""Standalone worker imports only the checkpoint's pinned scientific runtime."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def execute(job_path):
    if "src" in sys.modules:
        raise RuntimeError("Worker requires a fresh process with no preimported src")
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    runtime, output = Path(job["runtime"]).resolve(), Path(job["output"]).resolve()
    if not runtime.is_relative_to(root / "metadata/reference/frozen_runtime") or not output.is_relative_to(root):
        raise ValueError("Worker paths escape authorized workspace")
    if job["method_suite"] != ["c_feature_credit_qmix"] or sha(__file__) != job["worker_sha256"]:
        raise ValueError("Worker source or selected suite changed")
    manifest_path = runtime / "manifest.json"
    if sha(manifest_path) != job["runtime_manifest_sha256"]:
        raise ValueError("Runtime manifest differs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        source = (runtime / relative).resolve()
        if not source.is_relative_to(runtime) or sha(source) != expected:
            raise ValueError("Frozen runtime changed: " + relative)
    checkpoint = Path(job["checkpoint"])
    if sha(checkpoint) != job["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity differs")
    if output.exists():
        raise FileExistsError("Worker output exists; supervisor may verify cache, never replay partial output")
    sys.path.insert(0, str(runtime))
    import torch
    from src.config import _construct_run_config
    from src.models.qmix_trainer import load_checkpoint, QMIXTrainer
    from src.evaluation.qmix_runner import QMIXEvaluationRunner
    from src.models.qmix_continuation import state_digest
    import src.config, src.models.qmix_trainer, src.evaluation.qmix_runner
    actual = {m.__name__: str(Path(m.__file__).resolve()) for m in (src.config, src.models.qmix_trainer, src.evaluation.qmix_runner)}
    if any(not Path(path).is_relative_to(runtime) for path in actual.values()):
        raise ValueError("Scientific imports did not come from pinned snapshot")
    torch.set_num_threads(1)
    data = load_checkpoint(checkpoint)  # strict schema, source and contract checks remain intact
    source = _construct_run_config({k: v for k, v in data["config_snapshot"].items() if k != "_metadata"})
    if data["kind"] != "final" or data["steps"] != job["expected_steps"] or source.environment.episode_horizon != job["horizon"]:
        raise ValueError("Only the specified budget-end model is permitted")
    source_hash, source_seed = data["config_hash"], source.seed
    del data
    evaluation = replace(source, mode="evaluation", launch_profile=None,
        evaluation=replace(source.evaluation, evaluation_seeds=tuple(job["scenes"]), update_network=False),
        training=replace(source.training, formal_rl_enabled=False),
        output=replace(source.output, logs_dir=str(output)))
    runner = QMIXEvaluationRunner(evaluation, checkpoint, device="cpu", expected_training_steps=job["expected_steps"])
    before = state_digest(runner.agent.state_dict())
    output.mkdir(parents=True, exist_ok=False)
    records, records_path = [], output / "episodes.jsonl"
    with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("Frozen worker cannot optimize")), \
         patch.object(QMIXTrainer, "train", side_effect=AssertionError("Frozen worker cannot train")), \
         records_path.open("x", encoding="utf-8", newline="\n") as stream:
        for seed in job["scenes"]:
            episode = runner.episode(source.method_id, seed)
            record = episode.artifact_record(runner.run_id)
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(json.dumps({"label": job["label"], "scene": seed, "completed": record["metrics"]["completed"], "generated": record["metrics"]["generated"], "completed_evaluation_episodes": len(records)}), flush=True)
    if runner.agent.training or state_digest(runner.agent.state_dict()) != before or sha(checkpoint) != job["checkpoint_sha256"]:
        raise ValueError("Frozen weights/checkpoint changed")
    # Summary implementation is kept local to avoid any mixed-package imports.
    import math
    rows = [r["metrics"] for r in records]
    counts = {k: sum(r[k] for r in rows) for k in ("generated", "completed", "expired", "truncated")}
    done, generated = counts["completed"], counts["generated"]
    energy = math.fsum(r["total_energy_j"] for r in rows)
    summary = {**counts, "completion_ratio": done / generated if generated else None,
        "total_energy_j": energy, "energy_per_completed_task_j": energy / done if done else None,
        "completed_task_weighted_e2e_delay_s": math.fsum((r["completed_task_e2e_delay_s"] or 0) * r["completed"] for r in rows) / done if done else None}
    save(output / "manifest.json", {"schema": "credit_frozen_evaluation.v1", "job": job,
        "actual_imports": actual, "source_training_config_hash": source_hash, "training_seed": source_seed,
        "evaluation_config_hash": evaluation.config_hash, "actual_executed_episodes": len(records),
        "network_updates": 0, "training_calls": 0, "exploration": False,
        "agent_state_sha256_before_and_after": before, "telemetry": "No new behavior telemetry claimed"})
    save(output / "validation.json", {"status": "PASS", "job_sha256": sha(job_path),
        "checkpoint_sha256": job["checkpoint_sha256"], "summary": summary,
        "actual_executed_episodes": len(records), "network_updates": 0, "training_calls": 0,
        "artifacts_sha256": {str(p): sha(p) for p in (records_path, output / "manifest.json")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    execute(parser.parse_args().job)
