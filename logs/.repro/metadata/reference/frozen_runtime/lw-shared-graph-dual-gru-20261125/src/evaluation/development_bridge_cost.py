"""Measure CPU joint decisions on one common archived QMIX observation trace."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
MODEL_AUDIT = ROOT / "metadata/audits/model_backup/20261102_MODEL_BACKUP_MANIFEST.json"
MODEL_AUDIT_SHA = "ca3fc5dc912d67b103244b6ca87199b4af292273be831dc979044de12b24e015"
MODELS = {
    "D42": ("D", 42, "cd40k_20261023"),
    "Shared42": ("D-Shared", 42, "d_shared40k_20261024"),
    "Shared43": ("D-Shared", 43, "credit_evidence_20261031"),
    "D43": ("D", 43, "cd40k_20261023"),
}
RUNTIME_SHA = {
    "cd40k_20261023": "fb88406a143f4ffda8ea751b7ea4c470b7adf0bb5ff2107a0cce14cba715463a",
    "d_shared40k_20261024": "09c8cb589ef74730e7bb5e53f1e28636df2f36986d4a3e7fe7466a6b986491a8",
    "credit_evidence_20261031": "8ac157bea13ea4b2afe9e6124ed39385afd4f2c46b85925fb8b88003f5729b37",
}
HORIZON = 500
SAMPLE_SLOTS = tuple(range(4, HORIZON, 8))
WARMUP = 48
ROUNDS = 8


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def under(base, path):
    target = (base / path).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside {base}: {target}")
    return target


def pinned_runtime(name):
    if "src" in sys.modules:
        raise RuntimeError("Benchmark needs a fresh process for each frozen runtime")
    runtime = under(ROOT / "metadata/reference/frozen_runtime", name)
    manifest = runtime / "manifest.json"
    if sha(manifest) != RUNTIME_SHA[name]:
        raise ValueError(f"Unexpected frozen runtime manifest: {name}")
    for relative, expected in read_json(manifest)["files"].items():
        if sha(under(runtime, relative)) != expected:
            raise ValueError(f"Frozen runtime member changed: {relative}")
    sys.path.insert(0, str(runtime))
    return runtime


def strict_checkpoint(label):
    variant, seed, runtime_name = MODELS[label]
    if sha(MODEL_AUDIT) != MODEL_AUDIT_SHA:
        raise ValueError("Model audit manifest differs from the registered audit")
    entries = [row for row in read_json(MODEL_AUDIT)["models"]
               if (row["variant"], row["training_seed"]) == (variant, seed)]
    if len(entries) != 1:
        raise ValueError(f"Expected exactly one audited model for {label}")
    entry = entries[0]
    path = under(ROOT, entry["relative_path"])
    if sha(path) != entry["sha256"]:
        raise ValueError(f"Model SHA256 differs from audit: {label}")
    runtime = pinned_runtime(runtime_name)

    import torch
    from src.config import _construct_run_config
    from src.models import qmix_trainer

    if not Path(qmix_trainer.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Checkpoint loader is outside the frozen runtime")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = qmix_trainer.load_checkpoint(path)
    config = _construct_run_config({key: value for key, value in data["config_snapshot"].items()
                                    if key != "_metadata"})
    config.validate()
    backbone = getattr(config.training.qmix, "c_feature_backbone_mode", "dual_private_v1")
    expected_backbone = "dual_private_v1" if variant == "D" else "shared_single_v1"
    if (data["kind"], data["steps"], data["next_episode"], data["update_count"]) != ("final", 40000, 80, 1249):
        raise ValueError("Checkpoint is outside the registered completed run")
    if (config.seed, config.config_hash, data["config_hash"], config.method_id,
        config.environment.episode_horizon, config.environment.uav_count, backbone) != (
            seed, entry["config_hash"], entry["config_hash"], "c_feature_credit_qmix", HORIZON, 4, expected_backbone):
        raise ValueError(f"Checkpoint configuration or backbone differs from registration: {label}")
    provenance = data["config_snapshot"]["_metadata"]
    if (provenance["run_id"], provenance["git_commit"], provenance["config_hash"]) != (
            entry["run_id"], entry["source_git_commit"], entry["config_hash"]):
        raise ValueError(f"Checkpoint run_id or source commit differs from audit: {label}")
    return entry, path, runtime_name, config, data


def input_domain(config):
    resolved = config.resolved_dict()
    fields = ("scenario_id", "environment", "action", "reproducibility")
    return json.dumps({key: resolved[key] for key in fields}, sort_keys=True, allow_nan=False)


def extract_inputs(output):
    entry, path, runtime, config, data = strict_checkpoint("Shared42")
    import torch
    from src.models.qmix_replay import ReplaySequence

    episode_index = data["next_episode"] - 1
    chunks = sorted((row for row in data["replay"]["sequences"] if row["episode"] == episode_index),
                    key=lambda row: row["first_slot"])
    covered = 0
    for row in chunks:
        seq = ReplaySequence.from_state(row)
        if seq.first_slot != covered or bool(seq.actor.episode_starts[:, 0].all()) != (covered == 0):
            raise ValueError("Archived episode is not a contiguous recurrent trace")
        covered += seq.length
        if bool(seq.bootstrap[0, -1]) != (covered < HORIZON):
            raise ValueError("Archived replay terminal boundary differs from the declared horizon")
    if covered != HORIZON:
        raise ValueError("Final archived episode does not contain 500 actual observations")

    bank = output / "observations.pt"
    with bank.open("xb") as stream:
        torch.save([{"first_slot": chunk["first_slot"], "actor": chunk["actor"],
                     "contracts": chunk["contracts"]} for chunk in chunks], stream)
    if sha(path) != entry["sha256"]:
        raise ValueError("Input source checkpoint changed during extraction")
    write_json(output / "observations.json", {
        "sha256": sha(bank), "source": entry["relative_path"], "source_sha256": entry["sha256"],
        "runtime": runtime, "runtime_manifest_sha256": RUNTIME_SHA[runtime],
        "source_config_hash": config.config_hash, "input_domain": input_domain(config),
        "training_episode_index": episode_index,
        "recorded_environment_seed": data["episodes"][-1]["environment_seed"],
        "recorded_slots": covered, "timed_slots": SAMPLE_SLOTS,
        "source_kind": "archived_training_replay_actor_features_and_action_masks",
        "new_environment_episodes": 0,
    })


def rss_bytes():
    """Return current process RSS, including Python, libraries, and allocator."""
    if os.name != "nt":
        return None
    import ctypes as c
    from ctypes import wintypes as win

    class Counters(c.Structure):
        _fields_ = [("cb", win.DWORD), ("page_fault_count", win.DWORD)] + [
            (name, c.c_size_t) for name in ("peak_working_set", "working_set", "quota_peak_paged",
                                           "quota_paged", "quota_peak_nonpaged", "quota_nonpaged",
                                           "pagefile", "peak_pagefile")]

    current = c.WinDLL("kernel32").GetCurrentProcess
    current.argtypes, current.restype = [], win.HANDLE
    get_info = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_info.argtypes = [win.HANDLE, c.POINTER(Counters), win.DWORD]
    get_info.restype = win.BOOL
    info = Counters()
    info.cb = c.sizeof(info)
    if not get_info(current(), c.byref(info), info.cb):
        raise c.WinError(c.get_last_error())
    return info.working_set


def slice_step(batch, offset):
    cut = slice(offset, offset + 1)
    return replace(batch, self_features=batch.self_features[:, cut],
                   neighbor_public_features=batch.neighbor_public_features[:, cut],
                   edge_features=batch.edge_features[:, cut], neighbor_mask=batch.neighbor_mask[:, cut],
                   action_masks={key: value[:, cut] for key, value in batch.action_masks.items()},
                   action_indices={key: value[:, cut] for key, value in batch.action_indices.items()},
                   episode_starts=batch.episode_starts[:, cut])


def parameter_geometry(model):
    report = {}
    for name in ("agent", "mixer", "route_task_value"):
        params = list(getattr(model, name).parameters())
        report[name] = {"parameters": sum(p.numel() for p in params),
                        "parameter_bytes": sum(p.numel() * p.element_size() for p in params)}
    if sum(value["parameters"] for value in report.values()) != sum(p.numel() for p in model.parameters()):
        raise ValueError("Parameter partitions do not cover the complete training model")
    return report


def measure(output, label):
    entry, path, runtime, config, data = strict_checkpoint(label)
    import torch
    from src.env.observation import ActionMasks
    from src.models.ca_gat_mappo import ActorTensorBatch
    from src.models.factorized_gat_qmix import FactorizedQMIX
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_trainer import QMIXTrainer

    bank = output / "observations.pt"
    bank_manifest = read_json(output / "observations.json")
    if sha(bank) != bank_manifest["sha256"] or input_domain(config) != bank_manifest["input_domain"]:
        raise ValueError("Common input bank integrity or observation contract differs")
    model = FactorizedQMIX(config).cpu().eval().requires_grad_(False)
    model.load_state_dict(data["target"], strict=True)
    model.load_state_dict(data["online"], strict=True)
    counts = parameter_geometry(model)
    agent = model.agent
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in agent.parameters()):
        raise ValueError("Benchmark requires CPU float32 policy parameters")
    last_episode = data["episodes"][-1]
    historical = {key: last_episode[key] for key in ("environment_steps", "optimizer_updates", "shadow_steps", "paired_labels")}
    historical["training_checkpoint_runtime"] = data["runtime"]
    del data, model
    gc.collect()
    checkpoint_released_rss = rss_bytes()

    rows = torch.load(bank, map_location="cpu", weights_only=True)
    inputs, covered = [], 0
    before = state_digest(agent.state_dict())
    with torch.inference_mode(), patch.object(torch.optim.Adam, "step", side_effect=AssertionError("CPU cost only")), \
         patch.object(QMIXTrainer, "train", side_effect=AssertionError("CPU cost only")):
        hidden = agent.initial_hidden()
        hidden_bytes = hidden.numel() * hidden.element_size()
        for row in rows:
            if row["first_slot"] != covered:
                raise ValueError("Common input bank is not contiguous")
            batch = ActorTensorBatch(**row["actor"])
            step_masks = row["contracts"][0]
            if len(step_masks) != batch.self_features.shape[1]:
                raise ValueError("Common bank masks are missing one or more slots")
            for offset, masks in enumerate(step_masks):
                step = slice_step(batch, offset)
                contracts = ((tuple(ActionMasks(**mask) for mask in masks),),)
                if covered in SAMPLE_SLOTS:
                    inputs.append((covered, step, hidden, contracts))
                _, hidden = agent.encode(step, hidden)
                covered += 1
        if covered != HORIZON or tuple(item[0] for item in inputs) != SAMPLE_SLOTS:
            raise ValueError("Unexpected number or location of benchmark inputs")
        for _, batch, hidden, contracts in inputs[:WARMUP]:
            agent.actions(batch, hidden, contracts)
        warmed_rss = rss_bytes()
        samples = []
        for iteration in range(ROUNDS):
            ordered = inputs if iteration % 2 == 0 else reversed(inputs)
            for slot, batch, hidden, contracts in ordered:
                start = time.perf_counter_ns()
                result = agent.actions(batch, hidden, contracts)
                duration = time.perf_counter_ns() - start
                if len(result.proposals[0][0]) != 4:
                    raise ValueError("Expected exactly four simultaneous decisions")
                samples.append((iteration + 1, slot, duration))
                del result
        final_rss = rss_bytes()

    if state_digest(agent.state_dict()) != before or agent.training or sha(path) != entry["sha256"]:
        raise ValueError("Frozen agent or checkpoint changed during benchmarking")
    sample_path = output / f"{label}.csv"
    with sample_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("round", "recorded_slot", "joint_decision_ns"))
        writer.writerows(samples)
    milliseconds = [duration / 1e6 for _, _, duration in samples]
    training_count = sum(value["parameters"] for value in counts.values())
    write_json(output / f"{label}.json", {
        "label": label, "training_seed": config.seed, "run_id": entry["run_id"],
        "config_hash": config.config_hash, "checkpoint_sha256": entry["sha256"],
        "runtime": runtime, "runtime_manifest_sha256": RUNTIME_SHA[runtime],
        "observations_sha256": bank_manifest["sha256"], "agent_state_sha256_before_and_after": before,
        "network_updates": 0, "training_calls": 0, "new_environment_episodes": 0,
        "hardware": {"cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                     "os": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
                     "intra_op_threads": torch.get_num_threads(), "inter_op_threads": torch.get_num_interop_threads()},
        "latency": {"unit": "ms per joint action of all four UAVs", "warmup_decisions": WARMUP,
                    "unique_recorded_slots": len(inputs), "rounds": ROUNDS, "samples": len(samples),
                    "p50_ms": statistics.median(milliseconds), "p95_ms": statistics.quantiles(milliseconds, n=100, method="inclusive")[94],
                    "raw_samples_sha256": sha(sample_path)},
        "timing_scope": "Frozen agent.actions with pre-tensorized inputs and reconstructed recurrent context. Includes model and legal action decoding. Excludes feature tensorization, environment, I/O, hidden reconstruction and checkpoint loading.",
        "memory": {"one_joint_recurrent_hidden_bytes": hidden_bytes,
                   "rss_after_releasing_full_checkpoint_bytes": checkpoint_released_rss,
                   "rss_after_warmup_bytes": warmed_rss, "rss_after_timing_bytes": final_rss,
                   "rss_scope": "Observed process working set. Includes runtime, cached allocations and observations. Not isolated deployment memory or peak memory."},
        "parameter_partitions_online_and_each_identical_geometry_target": counts,
        "online_training_parameters": training_count, "online_plus_target_parameters": training_count * 2,
        "historical_training_counters": historical,
    })


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for worker in ("bank", *MODELS):
        command = [sys.executable, str(Path(__file__).resolve()), "--output", str(output), "--worker", worker]
        subprocess.run(command, env=env, cwd=ROOT, check=True)
        print(f"Completed CPU cost worker {worker}", flush=True)
    reports = [read_json(output / f"{label}.json") for label in MODELS]
    if any(row["hardware"] != reports[0]["hardware"] for row in reports):
        raise ValueError("Benchmark processes did not use the same runtime hardware or software")
    write_json(output / "comparison.json", {
        "status": "PASS", "new_environment_episodes": 0, "training_calls": 0, "network_updates": 0,
        "benchmark_source_sha256": sha(Path(__file__)),
        "scope": "Same CPU and observation trace. Compare separate frozen checkpoint runtimes and their selected agent implementations.",
        "report_hashes": {label: sha(output / f"{label}.json") for label in MODELS}, "models": reports,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", choices=("bank", *MODELS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output_path = under(ROOT / "logs", Path(args.output).resolve())
    if args.worker == "bank":
        extract_inputs(output_path)
    elif args.worker:
        measure(output_path, args.worker)
    else:
        run(output_path)
