"""Run one CA-GAT-MAPPO or rule policy using the frozen C/D evaluator."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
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


def summarize(records):
    rows = [record["metrics"] for record in records]
    counts = {
        key: sum(row[key] for row in rows)
        for key in ("generated", "completed", "expired", "truncated")
    }
    done, generated = counts["completed"], counts["generated"]
    energy = math.fsum(row["total_energy_j"] for row in rows)
    return {
        **counts,
        "completion_ratio": done / generated if generated else None,
        "total_energy_j": energy,
        "energy_per_completed_task_j": energy / done if done else None,
        "completed_task_weighted_e2e_delay_s": math.fsum(
            (row["completed_task_e2e_delay_s"] or 0) * row["completed"] for row in rows
        ) / done if done else None,
    }


def execute(job_path):
    if any(name == "src" or name.startswith("src.") for name in sys.modules):
        raise RuntimeError("Worker requires a fresh process with no preimported src")
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    runtime = Path(job["runtime"]).resolve()
    output = Path(job["output"]).resolve()
    configuration = Path(job["source_configuration"]).resolve()
    if (runtime != (root / "metadata/reference/frozen_runtime/cd40k_20261023").resolve()
            or not output.is_relative_to(root) or not configuration.is_relative_to(root)):
        raise ValueError("Worker paths escape the authorized workspace or runtime")
    suite = job["method_suite"]
    if suite not in (["ca_gat_mappo"], ["heuristic"], ["local_only"]):
        raise ValueError("Worker requires one authorized policy")
    method = suite[0]
    learned = method == "ca_gat_mappo"
    if sha(__file__) != job["worker_sha256"] or sha(configuration) != job["source_configuration_sha256"]:
        raise ValueError("Worker source or configuration changed")
    scenes = job["scenes"]
    if (not scenes or any(type(scene) is not int or scene < 0 for scene in scenes)
            or len(set(scenes)) != len(scenes)):
        raise ValueError("Scene seeds must be distinct nonnegative integers")
    manifest_path = runtime / "manifest.json"
    if sha(manifest_path) != job["runtime_manifest_sha256"]:
        raise ValueError("Runtime manifest differs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest["files"]:
        raise ValueError("Runtime manifest has no source fingerprints")
    for relative, expected in manifest["files"].items():
        source_path = (runtime / relative).resolve()
        if not source_path.is_relative_to(runtime) or sha(source_path) != expected:
            raise ValueError("Frozen runtime changed: " + relative)
    checkpoint = Path(job["checkpoint"]).resolve() if learned else None
    if learned:
        if (not checkpoint.is_relative_to(root / "logs") or checkpoint.name != "final.pt"
                or sha(checkpoint) != job["checkpoint_sha256"]):
            raise ValueError("Final checkpoint identity differs")
    elif (job["checkpoint"] is not None or job["checkpoint_sha256"] is not None
          or job["expected_steps"] != 0 or job.get("training_seed") is not None):
        raise ValueError("Rule baseline must run without a training model")
    if output.exists():
        raise FileExistsError("Worker output exists; keep partial results in place")

    sys.dont_write_bytecode = True
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    sys.path.insert(0, str(runtime))
    import torch
    from src import config as config_module
    from src.evaluation import actor_loader, route_oracle, runner as runner_module
    from src.models import ca_gat_mappo_checkpoint, ca_gat_mappo_trainer
    from src.env import environment as environment_module
    from src.policies import heuristic_policy, local_only_policy

    modules = (config_module, actor_loader, route_oracle, runner_module, ca_gat_mappo_checkpoint,
               ca_gat_mappo_trainer, environment_module, heuristic_policy, local_only_policy)
    actual = {module.__name__: str(Path(module.__file__).resolve()) for module in modules}
    for path in map(Path, actual.values()):
        if not path.is_relative_to(runtime) or path.relative_to(runtime).as_posix() not in manifest["files"]:
            raise ValueError("Scientific imports did not come from the fingerprinted snapshot")
    torch.set_num_threads(1)
    source = config_module.load_run_config(configuration)
    if (source.method_id != "ca_gat_mappo" or source.mode != "rl"
            or source.environment.episode_horizon != job["horizon"]):
        raise ValueError("Unexpected source configuration or scenario horizon")
    evaluation = config_module.load_run_config(configuration, cli_overrides={
        "mode": "evaluation",
        "launch_profile": None,
        "evaluation.evaluation_seeds": scenes,
        "evaluation.update_network": False,
        "training.formal_rl_enabled": False,
        "output.logs_dir": str(output),
    })

    with ExitStack() as guards:
        optimizers = (torch.optim.Adam, torch.optim.AdamW)
        for optimizer in optimizers:
            guards.enter_context(patch.object(
                optimizer, "step", side_effect=AssertionError("Frozen worker cannot optimize")
            ))
        trainer = ca_gat_mappo_trainer.CAGATMAPPOTrainer
        guards.enter_context(patch.object(
            trainer, "_run", side_effect=AssertionError("Frozen worker cannot train")
        ))
        runner_type = runner_module.FormalEvaluationRunner
        before, actor, source_hash, source_seed = None, None, None, None
        if learned:
            payload = ca_gat_mappo_checkpoint.load_checkpoint_payload(checkpoint)
            state = payload["training_state"]
            if (payload["checkpoint_kind"] != "FINAL_COMPLETED"
                    or payload["method_id"] != method
                    or payload["config_hash"] != source.config_hash
                    or payload["config_snapshot"]["seed"] != source.seed
                    or state["collected_environment_transitions"] != job["expected_steps"]
                    or state["completed_episodes"] * job["horizon"] != job["expected_steps"]
                    or job.get("training_config_hash", source.config_hash) != source.config_hash
                    or job.get("training_seed", source.seed) != source.seed):
                raise ValueError("Final checkpoint training identity or budget differs")
            del payload
            runner = runner_type(evaluation, checkpoint, evaluation_device="cpu",
                                 collect_route_telemetry=False, collect_service_telemetry=False)
            if runner.loaded_actor.source_checkpoint_sha256 != job["checkpoint_sha256"]:
                raise ValueError("Evaluator loaded a different checkpoint")
            actor = runner.loaded_actor.actor.requires_grad_(False)
            before = route_oracle.actor_state_digest(actor)
            source_hash, source_seed = source.config_hash, source.seed
        else:
            runner_type._validate_config(evaluation)
            guards.enter_context(patch.object(
                runner_module, "load_final_actor_for_evaluation",
                side_effect=AssertionError("Rule baseline cannot load an actor"),
            ))
            # _run_episode's rule-policy path needs only these runner attributes.
            runner = runner_type.__new__(runner_type)
            runner.config = evaluation
            runner.environment_factory = environment_module.U2UMECEnvironment
            runner.collect_route_telemetry = False

        identity = {"method_suite": suite, "configuration": evaluation.config_hash,
                    "runtime": job["runtime_manifest_sha256"], "checkpoint": job["checkpoint_sha256"]}
        run_id = "development-bridge__" + runner_module._canonical_sha256(identity)[:16]
        runner.evaluation_run_id = run_id
        output.mkdir(parents=True, exist_ok=False)
        records, records_path = [], output / "episodes.jsonl"
        with records_path.open("x", encoding="utf-8", newline="\n") as stream:
            for index, scene in enumerate(scenes):
                episode = runner._run_episode(method, scene, episode_id=index, route_decision_trace=[])
                record = episode.artifact_record(run_id)
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps({
                    "label": job["label"], "scene": scene,
                    "completed": record["metrics"]["completed"],
                    "generated": record["metrics"]["generated"],
                    "completed_evaluation_episodes": len(records),
                }), flush=True)
        if learned and (actor.training or any(parameter.requires_grad for parameter in actor.parameters())
                        or route_oracle.actor_state_digest(actor) != before
                        or sha(checkpoint) != job["checkpoint_sha256"]):
            raise ValueError("Frozen actor or checkpoint changed")
    if sha(configuration) != job["source_configuration_sha256"]:
        raise ValueError("Source configuration changed during the worker")

    manifest_output = output / "manifest.json"
    save(manifest_output, {
        "schema": "credit_frozen_evaluation.v1",
        "job": job,
        "actual_imports": actual,
        "source_training_config_hash": source_hash,
        "source_environment_config_hash": source.config_hash,
        "training_seed": source_seed,
        "evaluation_config_hash": evaluation.config_hash,
        "actual_executed_episodes": len(records),
        "network_updates": 0,
        "training_calls": 0,
        "exploration": False,
        "agent_state_sha256_before_and_after": before,
        "telemetry": "No new behavior telemetry claimed",
    })
    save(output / "validation.json", {
        "status": "PASS", "job_sha256": sha(job_path),
        "checkpoint_sha256": job["checkpoint_sha256"], "summary": summarize(records),
        "actual_executed_episodes": len(records), "network_updates": 0, "training_calls": 0,
        "artifacts_sha256": {str(path): sha(path) for path in (records_path, manifest_output)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    execute(parser.parse_args().job)
