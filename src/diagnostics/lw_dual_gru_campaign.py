"""Immutable training audits and paired reports for the two approved LW candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
OUT = LOGS / "lw_dual_gru_campaign_20261125"
FIRST = "dual_gru"
SECOND = "margin_gru"
BASELINES = ("shared", "original_d")
OLD_EVAL = LOGS / "complexity/cfc-qmix/lw-seed42-v1/d-vs-d-shared-lw-20261124"
PRE1 = LOGS / "lw_shared_graph_dual_gru_seed42_40k_20261125_preflight.json"
PRE2 = LOGS / "lw_service_margin_dual_gru_20261125/preflight.json"
SEEDS = tuple(range(2026112000, 2026112010))
MODEL_LABELS = dict(zip((*BASELINES, FIRST, SECOND), ("D-Shared", "D", "Shared graph + dual GRU", "Service-margin Route GRU"), strict=True))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event(phase, **details):
    with (OUT / "progress.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "phase": phase, **details},
                                ensure_ascii=False, allow_nan=False) + "\n")


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()]


def candidate_preflight(key):
    return read(PRE1 if key == FIRST else PRE2)


def actual_launch(pre, suffix):
    paths = pre["artifact_paths"]
    return Path(paths["checkpoint_directory"]) / (paths["periodic_checkpoint_prefix"] + suffix)


def verify_runtime(pre):
    runtime = Path(pre["runtime_path"])
    if digest(pre["profile"]) != pre["profile_sha256"]:
        raise ValueError("The registered profile changed")
    for name, expected in pre["runtime_source_hashes"].items():
        if digest(runtime / name) != expected:
            raise ValueError(f"Runtime source changed: {name}")
    return runtime


def validate_training(key):
    output = OUT / f"{key}_training.json"
    pre = candidate_preflight(key)
    runtime = verify_runtime(pre)
    sys.path.insert(0, str(runtime))
    from src.config import load_run_config
    from src.training.d_main_to_route_campaign import validate_stage

    launch = read(actual_launch(pre, "launch.json"))
    final_exit = actual_launch(pre, "recovery.exit.json")
    ended = read(final_exit if final_exit.is_file() else actual_launch(pre, "exit.json"))
    assert launch["run_id"] == ended["run_id"] == pre["run_id"]
    assert ended["exit_code"] == 0
    config = load_run_config(pre["profile"])
    steps = config.training.qmix.max_training_environment_steps
    assert (config.config_hash, config.seed, steps) == (pre["config_hash"], 42, 40000)
    snapshot = Path(pre["artifact_paths"]["config_snapshot"])
    assert load_run_config(snapshot).config_hash == config.config_hash
    checkpoint = Path(pre["artifact_paths"]["final_checkpoint"])
    accepted = validate_stage(config, checkpoint, steps, None)
    raw = json_lines(pre["artifact_paths"]["raw_metrics"])
    aggregate = read(pre["artifact_paths"]["aggregate_metrics"])
    assert 80 == len(raw) == len(aggregate["episodes"]) and raw == aggregate["episodes"]
    assert all(row["environment_steps"] == 500*index and row["epoch"] == index
               for index, row in enumerate(raw, 1))
    assert accepted["last_episode"] == raw[-1] and accepted["optimizer_updates"] == 1249
    assert all(Path(path).is_file() for path in pre["checkpoints"])
    started = datetime.fromisoformat(launch["started_local"])
    finished = datetime.fromisoformat(ended["ended_local"])
    record = {
        **accepted, "model": MODEL_LABELS[key], "backbone": config.training.qmix.c_feature_backbone_mode,
        "snapshot": str(snapshot), "runtime": str(runtime), "seeds": SEEDS,
        "episodes": len(raw), "elapsed_seconds": (finished - started).total_seconds(),
        "launch": launch, "exit": ended, "artifact_paths": pre["artifact_paths"],
        "actor_parameters": pre["trainable_actor_parameter_counts"]["candidate"],
    }
    write(output, record)
    event("training_accepted", model=key, steps=steps, checkpoint=str(checkpoint),
          sha256=record["checkpoint_sha256"], receipt=str(output))
    print(f"{key} 40k accepted, {record['elapsed_seconds']:.1f} wall seconds", flush=True)


def baseline_record(key):
    expected = read(OLD_EVAL / "evaluation_plan.json")
    accepted = read(OLD_EVAL / "validation.json")
    label = MODEL_LABELS[key]
    plan = next(record for record in expected["models"] if record["model"] == label)
    train = read(ROOT / plan["training_receipt"])
    historical = accepted["model_proofs"][label]
    checkpoint = Path(train["checkpoint_path"])
    assert accepted["status"] == train["status"] == historical["status"] == "PASS"
    assert tuple(expected["evaluation_seeds"]) == SEEDS
    assert train["factual_steps"] == 40000 and train["seed"] == 42
    assert train["config_hash"] == plan["config_hash"]
    assert train["checkpoint_sha256"] == plan["checkpoint_sha256"] == historical["checkpoint_sha256"]
    return {
        **train, "runtime": str(ROOT), "snapshot": str(checkpoint.parents[1] / "config_snapshot.yaml"),
        "backbone": plan["backbone"], "seeds": SEEDS, "historical_raw": str(ROOT / historical["raw_path"]),
        "historical_raw_sha256": historical["episodes_sha256"],
    }


def eval_proof(key):
    for attempt in ("", "_retry1"):
        proof = OUT / f"{key}_evaluation{attempt}_validation.json"
        if proof.exists():
            result = read(proof)
            if result["status"] != "PASS" or digest(result["raw"]) != result["raw_sha256"]:
                raise ValueError(f"Frozen evaluation proof has changed: {key}")
            if result["network_updates"] or result["exploration"] or result["episodes"] != len(SEEDS):
                raise ValueError(f"Invalid frozen inference protocol: {key}")
            return result
    return None


def evaluate(key):
    if eval_proof(key) is not None:
        return
    source = baseline_record(key) if key in BASELINES else read(OUT / f"{key}_training.json")
    runtime = Path(source["runtime"])
    base = OUT / f"{key}_evaluation"
    for attempt in ("", "_retry1"):
        dest = base.with_name(base.name + attempt)
        if dest.with_suffix(".jsonl").exists() or dest.with_name(dest.name + "_input.json").exists():
            continue
        input_path = dest.with_name(dest.name + "_input.json")
        write(input_path, source)
        event("evaluation_started", model=key, attempt=attempt or "initial", checkpoint=source["checkpoint_path"])
        executable = ROOT / "src/diagnostics/lw_dual_gru_frozen.py"
        log = dest.with_suffix(".log")
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", str(executable),
                            "--runtime", str(runtime), "--record", str(input_path),
                            "--output", str(dest)], cwd=runtime, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        result = eval_proof(key)
        if result is None:
            raise ValueError("Evaluator returned without a frozen proof")
        event("evaluation_accepted", model=key, episodes=result["episodes"], sha256=result["raw_sha256"])
        return
    raise RuntimeError(f"No remaining isolated evaluation attempt for {key}")


def budget_group(budget):
    if budget <= 20:
        return "deadline_budget_1_to_20"
    if budget <= 50:
        return "deadline_budget_21_to_50"
    return "deadline_budget_51_plus"


def summarize(rows):
    import numpy as np

    totals, outcomes, urgent, action_counts = Counter(), defaultdict(Counter), Counter(), Counter()
    route_groups, destinations, gate = defaultdict(Counter), Counter(), defaultdict(list)
    elapsed_delay, energy, seen_task_groups = [], [], defaultdict(dict)
    for row in rows:
        m = row["metrics"]
        totals.update({k: m[k] for k in ("generated", "completed", "expired", "truncated")})
        elapsed_delay.append((m["completed_task_e2e_delay_s"] or 0.)*m["completed"])
        energy.append(m["total_energy_j"])
        for task in row["tasks"]:
            outcomes[budget_group(task["deadline_budget_slots"])][task["outcome"]] += 1
            if task["active_in_last_three_slots"]:
                urgent[task["outcome"]] += 1
        for d in row["route_decisions"]:
            action_counts[d["action"]] += 1
            group = d["service_group"]
            record = route_groups[group]
            record["decisions"] += 1
            record[d["action"]] += 1
            if d["selected_node"] is not None:
                destinations[f'{d["uav"]}->{d["selected_node"]}'] += 1
                if d["selected_margin_s"] is not None:
                    record["selected_node_margin_nonnegative" if d["selected_margin_s"] >= 0
                           else "selected_node_margin_negative"] += 1
            identity = (row["evaluation_seed"], d["task_id"])
            seen_task_groups[group][identity] = d["eventual_outcome"]
            if "update_shift" in d:
                for mkey in ("update_shift", "retain_weight_mean", "route_state_change_l2"):
                    gate[group, mkey].append(d[mkey])
    completed = totals["completed"]
    energy_j = math.fsum(energy)
    gate_summary = defaultdict(dict)
    for (group, key), values in gate.items():
        lo, mid, hi = np.quantile(values, [0.1, 0.5, 0.9])
        gate_summary[group][key] = {"n": len(values), "mean": float(np.mean(values)),
                                    "p10": float(lo), "p50": float(mid), "p90": float(hi)}
    return {
        **totals, "completion_ratio": completed / totals["generated"],
        "expiration_ratio": totals["expired"] / totals["generated"],
        "truncation_ratio": totals["truncated"] / totals["generated"],
        "completed_delay_ms": 1000*math.fsum(elapsed_delay)/completed if completed else None,
        "energy_per_completed_j": energy_j/completed if completed else None,
        "total_energy_j": energy_j,
        "deadline_budget_outcomes": dict(outcomes),
        "reached_last_three_slots_outcomes": urgent,
        "route_action_counts": action_counts,
        "route_selected_destinations": destinations,
        "route_service_groups": {k: {**v, "distinct_task_outcomes": Counter(seen_task_groups[k].values())}
                                 for k,v in route_groups.items()},
        "route_gate_by_service_group": dict(gate_summary),
    }


def compare(stage):
    import numpy as np

    keys = (*BASELINES, FIRST) if stage == 1 else (*BASELINES, FIRST, SECOND)
    proofs, rows = {}, {}
    for key in keys:
        proof = eval_proof(key)
        if proof is None:
            raise ValueError(f"No accepted frozen run for {key}")
        proofs[key] = proof
        rows[key] = json_lines(proof["raw"])
        assert [row["evaluation_seed"] for row in rows[key]] == list(SEEDS)
    paired = []
    n = []
    for i, seed in enumerate(SEEDS):
        items = [rows[key][i] for key in keys]
        base = items[0]
        for row in items[1:]:
            for field in ("external_trace_sha256", "arrival_trace_sha256", "environment_contract_sha256"):
                assert row[field] == base[field], (seed, field)
            fields = ("task_id", "source_uav", "arrival_slot", "deadline_slot", "data_bits", "cpu_cycles")
            assert [tuple(task[k] for k in fields) for task in row["tasks"]] == [
                tuple(task[k] for k in fields) for task in base["tasks"]]
            assert row["metrics"]["generated"] == base["metrics"]["generated"]
        n.append(base["metrics"]["generated"])
        for key,row in zip(keys,items,strict=True):
            paired.append({"scene": seed, "model": key, **row["metrics"],
                           "external_trace_sha256": base["external_trace_sha256"]})
    summary = {key:summarize(group) for key,group in rows.items()}
    pairs = [(FIRST,"shared"), (FIRST,"original_d")]
    if stage == 2:
        pairs.extend((SECOND, baseline) for baseline in (FIRST,*BASELINES))
    generated = np.array(n)
    indices = np.random.default_rng(20261119).integers(len(SEEDS), size=(10000, len(SEEDS)))
    contrasts = []
    for a,b in pairs:
        difference = np.array([x["metrics"]["completed"]-y["metrics"]["completed"]
                               for x,y in zip(rows[a],rows[b],strict=True)])
        sample = 100*difference[indices].sum(axis=1)/generated[indices].sum(axis=1)
        lo,hi = np.quantile(sample,[.025,.975])
        contrasts.append({
            "candidate":a,"reference":b,"completed_difference":int(difference.sum()),
            "difference_pp":100*int(difference.sum())/int(generated.sum()),
            "delay_difference_ms":summary[a]["completed_delay_ms"]-summary[b]["completed_delay_ms"],
            "energy_per_completion_difference_j":summary[a]["energy_per_completed_j"]-summary[b]["energy_per_completed_j"],
            "ci95_low_pp":float(lo),"ci95_high_pp":float(hi),
            "wins":int((difference>0).sum()),"ties":int((difference==0).sum()),"losses":int((difference<0).sum()),
            "scene_completed_difference": dict(zip(SEEDS,difference.tolist(),strict=True)),
        })
    report = {
        "status":"PASS","round":stage,"condition":"LW","training_seed":42,"training_steps_per_model":40000,
        "scene_seeds":SEEDS,"generated_per_model":int(generated.sum()),"bootstrap_seed":20261119,
        "bootstrap_samples":10000,"network_updates":0,"summary":summary,"contrasts":contrasts,"proofs":proofs,
        "scope":"One training seed. Confidence intervals describe paired development scenarios.",
        "urgency":"Deadline budget uses arrival-time attributes. Last-three membership and margin groups depend on policy.",
    }
    stem = OUT / f"round{stage}"
    write_csv(stem.with_name(stem.name+"_scenes.csv"),paired)
    write_csv(stem.with_name(stem.name+"_contrasts.csv"),[
        {k:v for k,v in row.items() if k!="scene_completed_difference"} for row in contrasts])
    write(stem.with_name(stem.name+"_comparison.json"),report)
    event("comparison_accepted",round=stage,episodes=len(keys)*len(SEEDS),
          path=str(stem.with_name(stem.name+"_comparison.json")))
    print(json.dumps({"summary":{k:{m:v[m] for m in ("generated","completed","completion_ratio",
                                                          "completed_delay_ms","energy_per_completed_j")}
                                  for k,v in summary.items()}, "contrasts":contrasts},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate","evaluate","compare","round"))
    parser.add_argument("target")
    args = parser.parse_args()
    if not OUT.is_dir():
        raise ValueError(f"Missing registered campaign output directory: {OUT}")
    if args.action == "validate":
        validate_training(args.target)
    elif args.action == "evaluate":
        evaluate(args.target)
    elif args.action == "compare":
        compare(int(args.target))
    else:
        stage = int(args.target)
        if stage not in (1,2):
            raise ValueError("Only the two authorized stages are supported")
        candidate = FIRST if stage == 1 else SECOND
        if not (OUT / f"{candidate}_training.json").is_file():
            subprocess.run([sys.executable,"-B","-u","-X","utf8",__file__,"validate",candidate],check=True)
        else:
            assert read(OUT / f"{candidate}_training.json")["status"] == "PASS"
        for key in (*BASELINES,FIRST,SECOND)[:stage+2]:
            evaluate(key)
        if not (OUT / f"round{stage}_comparison.json").is_file():
            compare(stage)


if __name__=="__main__":
    main()
