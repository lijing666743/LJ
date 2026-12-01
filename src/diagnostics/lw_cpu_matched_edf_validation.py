"""Apply the accepted matched EDF frozen protocol to fresh LW scenes."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import b_cpu_matched_edf_validation as frozen
import lw_shared_cpu_wait_multiseed as historical


ROOT, LOGS = frozen.ROOT, frozen.LOGS
SEEDS, ARMS = frozen.SEEDS, frozen.ARMS
read, jsonl, digest = frozen.read, frozen.jsonl, frozen.digest
FIRST_ATTEMPT = "lw_cpu_matched_edf_validation_20261127"
PREFIX = f"{FIRST_ATTEMPT}_retry1"
SCENES = tuple(range(2026112840, 2026112860))


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def build_plan():
    b_plan, table = frozen.check_protocol()
    past_paths = {}
    references, seed42_proof = historical.frozen_reference()
    multiseed = read(historical.path("summary.json"))
    if (multiseed["status"] != "PASS" or multiseed["training_updates"] != 0
            or b_plan["risk_samples_sha256"] != multiseed["risk_samples_sha256"]):
        raise ValueError("Previous LW evidence or its calibration failed verification")
    if set(SCENES).intersection(b_plan["evaluation_seeds"]) or set(SCENES).intersection(table.used_scenes):
        raise ValueError("Fresh LW scenes overlap the B validation or LW calibration scenes")

    jobs = {}
    for seed in SEEDS:
        job = b_plan["jobs"][str(seed)]
        if seed == 42:
            proof = seed42_proof
            records = references["original"]
            path = LOGS / f"{historical.fixed.PREFIX}_validation.json"
        else:
            path = historical.path(f"seed{seed}_validation.json")
            if digest(path) != multiseed["source_receipt_sha256"][path.name]:
                raise ValueError(f"LW seed{seed} receipt differs from the historical summary")
            proof = read(path)
            archive = historical.path(f"seed{seed}_original.jsonl")
            if digest(archive) != proof["artifacts_sha256"][archive.name]:
                raise ValueError(f"LW seed{seed} original record changed")
            records = jsonl(archive)
        if (proof["status"] != "PASS" or proof["training_updates"] != 0 or proof["training_seed"] != seed
                or any(proof[key] != job[key] for key in ("checkpoint_sha256", "actor_sha256", "source_config_hash"))):
            raise ValueError(f"The LW seed{seed} actor differs from the B validation actor")
        contracts = {row["environment_contract_sha256"] for row in records}
        if len(contracts) != 1 or set(SCENES).intersection(row["evaluation_seed"] for row in records):
            raise ValueError("Historical LW records have inconsistent contracts or overlapping scenes")
        contract, = contracts
        jobs[str(seed)] = {**job, "environment_contract_sha256": contract}
        past_paths[str(seed)] = digest(path)
    if len({job["environment_contract_sha256"] for job in jobs.values()}) != 1:
        raise ValueError("Historical LW actors do not share the same LW environment contract")

    return {
        **b_plan, "scope": "fresh LW development validation, separate from final holdout",
        "scenario_seed_selection": "Fixed consecutive seeds before evaluation, historical seed fields checked",
        "evaluation_seeds": list(SCENES), "source_sha256": digest(Path(__file__)),
        "b_validation_worker_sha256": digest(Path(frozen.__file__)),
        "b_validation_protocol_sha256": digest(frozen.output("protocol.json")),
        "historical_lw_receipt_sha256": past_paths, "lw_calibration_scene_seeds": sorted(table.used_scenes),
        "previous_attempt_protocol_sha256": digest(LOGS / f"{FIRST_ATTEMPT}_protocol.json"),
        "loading_protocol": "Initialize against the native B checkpoint contract and run each episode in LW",
        "jobs": jobs,
    }, table


def load_lw_screen(path, *, stack):
    # Adapt the condition of the pinned B validation worker without editing it.
    screen = runpy.run_path(path)
    target_config, run_episode = screen["target_config"], screen["run_episode"]

    def lw_target(source, condition, seeds):
        if condition != "B" or tuple(seeds) != SCENES:
            raise ValueError("Unexpected condition or scene list from the validation worker")
        from src.evaluation import qmix_runner

        b = target_config(source, "B", seeds)
        lw = target_config(source, "LW", seeds)
        native_runner = qmix_runner.QMIXEvaluationRunner

        def load_b_checkpoint(config, checkpoint, **kwargs):
            if config is not lw:
                raise ValueError("Unexpected config at cross-condition checkpoint initialization")
            return native_runner(b, checkpoint, **kwargs)

        stack.enter_context(patch.object(qmix_runner, "QMIXEvaluationRunner", new=load_b_checkpoint))
        return lw

    def lw_episode(runner, config, label, condition, seed, contract):
        if condition != "B" or seed not in SCENES:
            raise ValueError("Unexpected episode from the validation worker")
        return run_episode(runner, config, label, "LW", seed, contract)

    screen.update(target_config=lw_target, run_episode=lw_episode)
    return screen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if (args.seed is None) != (args.arm is None) or (args.register and args.seed is not None):
        parser.error("Use --register, --seed and --arm, or no flags to aggregate")
    plan, table = build_plan()
    if args.register:
        with output("protocol.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        print("Registered the twenty fresh LW development-validation scenes", flush=True)
    else:
        with ExitStack() as stack:
            stack.enter_context(patch.multiple(
                frozen, PREFIX=PREFIX, SCENES=SCENES, proposed_plan=lambda: (plan, table),
                runpy=SimpleNamespace(run_path=partial(load_lw_screen, stack=stack)),
            ))
            if args.seed is None:
                frozen.aggregate()
            else:
                frozen.worker(args.seed, args.arm)
