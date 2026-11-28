"""Locked first wave: independent scenes followed by a matched seed43 pair."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .d_lr_campaign import ROOT, digest, publish, read_json, utc_now

AUDIT = ROOT / "metadata/audits/credit_evidence/20261031"
PROFILES = ROOT / "experiments/credit_evidence/20261031"
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/credit_evidence_20261031"
SCENES = tuple(range(2026103100, 2026103120))
MODES = {"responsibility": "responsibility_td_on_v1", "uniform": "uniform_td_on_v1"}
BASE = ROOT / "experiments/ablations/shared-uniform-credit/configs/shared-uniform-credit-seed42-40k.json"
WORKER = ROOT / "src/evaluation/credit_evidence_worker.py"


def verify_snapshot(directory, manifest_sha256):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT / "metadata/reference/frozen_runtime"):
        raise ValueError("Runtime must be a pinned workspace snapshot")
    if digest(directory / "manifest.json") != manifest_sha256:
        raise ValueError("Runtime manifest changed")
    manifest = read_json(directory / "manifest.json")
    for relative, expected in manifest["files"].items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory) or digest(path) != expected:
            raise ValueError("Frozen source changed: " + relative)
    return manifest


def validate_scenes(scenes, forbidden):
    if len(scenes) != 20 or len(set(scenes)) != 20 or any(type(x) is not int or x < 0 for x in scenes):
        raise ValueError("Exactly twenty distinct nonnegative scene seeds required")
    if set(scenes).intersection(forbidden):
        raise ValueError("Independent validation overlaps training/development scenes")


def validate_config(config, arm, *, production=True):
    from ..config import load_run_config
    q = config.training.qmix
    if (arm not in MODES or config.seed != 43 or config.mode != "rl"
            or q.responsibility_td_supervision_mode != MODES[arm]
            or q.c_feature_backbone_mode != "shared_single_v1"
            or q.c_feature_optimizer_mode != "legacy_route_scaled_v1"
            or q.route_event_supervision_mode != "event_q_on_v1"
            or q.tx_pair_supervision_mode != "paired_q_on_v1"):
        raise ValueError("Matched seed43 arm identity differs")
    if production:
        current, original = copy.deepcopy(config.resolved_dict()), load_run_config(BASE).resolved_dict()
        for item in (current, original):
            item.pop("seed")
            item.pop("output")
            item["training"]["qmix"].pop("responsibility_td_supervision_mode", None)
        if current != original:
            raise ValueError("Scientific parameters changed beyond seed and auxiliary label")
        for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
            expected = ROOT / f"{prefix}/credit_evidence/20261031/{arm}/seed43/40k"
            if (ROOT / getattr(config.output, key)).resolve() != expected:
                raise ValueError("Production arm output is not isolated")


def validate_pair_records(groups, scenes, horizon):
    """Compare actual exogenous traces, not just generation counts."""
    reference = None
    for label, records in groups.items():
        if [row["evaluation_seed"] for row in records] != list(scenes):
            raise ValueError("Scene order/coverage differs: " + label)
        if any(row["method_id"] != "c_feature_credit_qmix" or row["episode_horizon"] != horizon for row in records):
            raise ValueError("Policy or full horizon differs")
        import math
        for row in records:
            m = row["metrics"]
            if (m["generated"] != m["completed"] + m["expired"] + m["truncated"]
                    or not math.isclose(m["total_energy_j"], m["cpu_energy_j"] + m["tx_energy_j"], abs_tol=1e-9)
                    or any(row["invariants"].get(key) is not True for key in (
                        "generated_equals_completed_plus_expired_plus_truncated", "total_energy_equals_tx_plus_cpu",
                        "reward_equals_component_identity", "workload_bit_conservation", "workload_cycle_conservation"))
                    or any(v is not None and not math.isfinite(float(v)) for v in m.values())):
                raise ValueError("Frozen metric conservation or finiteness differs")
        identity = [(r["external_trace_sha256"], r["metrics"]["generated"]) for r in records]
        if reference is not None and identity != reference:
            raise ValueError("Methods did not share exogenous scene traces")
        reference = identity


def summarize(records):
    import math
    rows = [r["metrics"] for r in records]
    counts = {key: sum(r[key] for r in rows) for key in ("generated", "completed", "expired", "truncated")}
    done, generated = counts["completed"], counts["generated"]
    energy = math.fsum(r["total_energy_j"] for r in rows)
    return {**counts, "completion_ratio": done / generated if generated else None,
            "total_energy_j": energy, "energy_per_completed_task_j": energy / done if done else None,
            "completed_task_weighted_e2e_delay_s": math.fsum((r["completed_task_e2e_delay_s"] or 0) * r["completed"] for r in rows) / done if done else None}


def read_verified_result(job):
    output = Path(job["output"])
    receipt = read_json(output / "validation.json")
    if (receipt.get("status") != "PASS" or receipt.get("job_sha256") != digest(job["job_path"])
            or receipt.get("network_updates") != 0 or receipt.get("training_calls") != 0
            or receipt.get("checkpoint_sha256") != digest(job["checkpoint"])):
        raise ValueError("Frozen evaluation receipt identity differs")
    for path, expected in receipt["artifacts_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Saved frozen artifact changed")
    records = [json.loads(line) for line in (output / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    validate_pair_records({job["label"]: records}, job["scenes"], job["horizon"])
    if summarize(records) != receipt["summary"]:
        raise ValueError("Saved summary differs from actual episodes")
    return records, receipt


def make_job(label, checkpoint, checkpoint_sha256, runtime, scenes, output, *, horizon=500, steps=40000):
    return {"schema": "credit_frozen_job.v1", "label": label,
            "checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": checkpoint_sha256,
            "runtime": str(Path(runtime).resolve()), "runtime_manifest_sha256": digest(Path(runtime) / "manifest.json"),
            "scenes": list(scenes), "horizon": horizon, "expected_steps": steps,
            "output": str(Path(output).resolve()), "method_suite": ["c_feature_credit_qmix"],
            "worker_sha256": digest(WORKER), "purpose": "independent_validation_not_final_test"}
