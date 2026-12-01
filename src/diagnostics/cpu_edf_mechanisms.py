"""Test EDF ranking and the ten-slot ceiling on the accepted four-UAV scenes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import cpu_edf_margin_independent as reference


archive, analysis = reference.archive, reference.analysis
ROOT, LOGS, SEEDS, SCENES = reference.ROOT, reference.LOGS, reference.SEEDS, reference.SCENES
ORIGINAL, MARGIN = reference.ORIGINAL, reference.MARGIN
MATCHED_LLF, NONNEGATIVE = ARMS = ("same_candidate_llf", "nonnegative_edf")
PREFIX = "cpu_edf_mechanisms_20261130"
verify_original_scene = archive.verify_scene
PROBES = ("decisions", "nonidle", "differs_from_window_edf",
          "above_ten_alternative_available", "above_ten_alternative_selected")


def output(name):
    return LOGS / f"{PREFIX}_{name}"


def choose_queue(arm, proposal, mask, scores, support, delta_t, task_ids, probes):
    probes["decisions"] += 1
    original = proposal.cpu_queue
    if original == mask.cpu_idle_action:
        return proposal, None
    probes["nonidle"] += 1
    atoms = archive.fixed.best_atoms(mask, scores, support)
    if original not in atoms or atoms[original][1] != proposal.cpu_frequency:
        raise ValueError("Native CPU proposal must use the highest-scored legal frequency")

    edf, margins = {}, {}
    for source in atoms:
        index = mask.cpu_queue_domain.index(source) - 1
        cycles, remaining, fmax = mask.cpu_deadline_context[index]
        margins[source] = remaining - math.ceil(cycles / (fmax * delta_t))
        edf[source] = (remaining, int(task_ids[source]), source)

    ceiling = archive.fixed.MAX_CANDIDATE_MARGIN
    window = [original] + [source for source in atoms if source != original and 0 <= margins[source] <= ceiling]
    window_edf = min(window, key=edf.__getitem__)
    if arm == MATCHED_LLF:
        chosen = min(window, key=lambda source: (margins[source], *edf[source]))
    elif arm == NONNEGATIVE:
        above_ten = [source for source in atoms if source != original and margins[source] > ceiling]
        chosen = min(window + above_ten, key=edf.__getitem__)
        probes["above_ten_alternative_available"] += bool(above_ten)
        probes["above_ten_alternative_selected"] += chosen in above_ten
    else:
        raise ValueError(f"Unknown mechanism arm: {arm}")

    probes["differs_from_window_edf"] += chosen != window_edf
    if chosen == original:
        return proposal, None
    action = replace(proposal, cpu_queue=chosen, cpu_frequency=atoms[chosen][1])
    if not mask.is_legal(action):
        raise ValueError("Mechanism rule proposed an illegal CPU action")
    return action, {"original_source": original, "chosen_source": chosen}


def protocol():
    base = reference.registered()
    if base["arms"][-1] != MARGIN or archive.fixed.MAX_CANDIDATE_MARGIN != 10:
        raise ValueError("The existing margin comparison no longer uses the registered rule")
    sources = [Path(__file__), Path(reference.__file__), Path(archive.__file__), Path(analysis.__file__),
               reference.output("protocol.json")]
    for condition in SCENES:
        path = reference.output(f"{condition}_summary.json")
        result = reference.read(path)
        if ((result["status"], result["condition"], result["new_frozen_episodes"],
             result["training_updates"], result["exploration"]) != ("PASS", condition, 360, 0, False)
                or result["training_seeds"] != list(SEEDS)
                or result["evaluation_seeds"] != list(SCENES[condition])
                or result["protocol_sha256"] != reference.digest(reference.output("protocol.json"))):
            raise ValueError(f"The accepted {condition} result does not match its protocol")
        sources.append(path)
        for name, sha in {**result["worker_receipt_sha256"], **{
                f"{reference.PREFIX}_{condition}_{name}": value for name, value in result["table_sha256"].items()
        }}.items():
            artifact = LOGS / name
            if reference.digest(artifact) != sha:
                raise ValueError(f"An accepted {condition} artifact changed: {name}")
            sources.append(artifact)
    return {
        **{key: base[key] for key in ("training_steps", "training_seeds", "training_updates", "exploration",
                                    "conditions", "jobs", "risk_samples_sha256", "bootstrap_seed", "bootstrap_draws")},
        "scope": "four-UAV paired mechanism supplement on reused independent confirmation scenes",
        "arms": list(ARMS), "reference_arms": [ORIGINAL, MARGIN],
        "new_evaluated_episodes": 360, "reused_evaluated_episodes": 360,
        "primary_metric": "on-time completions divided by generated tasks",
        "contrasts": [f"{MARGIN} minus {arm}" for arm in ARMS],
        "common": "retain native idle and original candidate; all legal alternative heads; peak compute margin; "
                  "actor's highest-rated legal frequency for the selected queue",
        MATCHED_LLF: "original plus alternatives with peak margin in [0,10]; order by margin/deadline/task/source",
        NONNEGATIVE: "original plus alternatives with peak margin >=0; order by deadline/task/source",
        "mechanism_probe": "against the [0,10] EDF selector on the same inputs in each new arm's own rollout",
        "sources_sha256": {path.relative_to(ROOT).as_posix(): reference.digest(path) for path in sources},
    }


def registered():
    plan = reference.read(output("protocol.json"))
    if plan != protocol():
        raise ValueError("Mechanism protocol or pinned reference artifacts changed")
    return plan


def reference_records(condition, seed):
    base = reference.registered()
    with reference.evaluation_scope(base), patch.multiple(analysis, output=reference.output, SCENES=SCENES):
        records, _, _ = analysis.worker_records(base, condition, seed)
    return records


def validate_pair(family, saved, condition, seed, actor, checkpoint_sha, protocol_sha):
    if tuple(family["arms"]) != ARMS or tuple(family["mechanism_probe"]) != ARMS:
        raise ValueError("The new record must contain exactly the two mechanism arms")
    for arm, probe in family["mechanism_probe"].items():
        if (set(probe) != set(PROBES) or probe["decisions"] != 500 * 4
                or not 0 <= probe["differs_from_window_edf"] <= probe["nonidle"] <= probe["decisions"]
                or not 0 <= probe["above_ten_alternative_selected"] <= probe["above_ten_alternative_available"] <= probe["nonidle"]
                or arm == MATCHED_LLF and probe["above_ten_alternative_available"]
                or arm == NONNEGATIVE and probe["above_ten_alternative_selected"] != probe["differs_from_window_edf"]):
            raise ValueError("Mechanism counters do not match the registered comparison")
    paired = {ORIGINAL: saved[family["scene"]]["arms"][ORIGINAL], **family["arms"]}
    with patch.object(archive, "ARMS", tuple(paired)), patch.object(archive, "SCENES", SCENES):
        verify_original_scene({**family, "arms": paired}, condition, seed, actor, checkpoint_sha, protocol_sha)


def worker(condition, seed, resume):
    plan = registered()
    saved = reference_records(condition, seed)
    counts = {arm: Counter(dict.fromkeys(PROBES, 0)) for arm in ARMS}

    def select(arm, proposal, mask, scores, support, delta_t, task_ids, table):
        return choose_queue(arm, proposal, mask, scores, support, delta_t, task_ids, counts[arm])

    def verify(family, *identity):
        if "mechanism_probe" not in family:
            family["mechanism_probe"] = {arm: dict(count) for arm, count in counts.items()}
            for arm in counts:
                counts[arm] = Counter(dict.fromkeys(PROBES, 0))
        validate_pair(family, saved, *identity)

    with patch.multiple(archive, PREFIX=PREFIX, SCENES=SCENES, ARMS=ARMS, registered=lambda: plan,
                        cpu_choice=select, verify_scene=verify):
        archive.worker(condition, seed, resume)


def publish(condition):
    from src.artifacts import atomic_write_text_group

    summary_path = output(f"{condition}_summary.json")
    if summary_path.exists():
        verify_summary(condition)
        return
    plan = registered()
    protocol_sha = reference.digest(output("protocol.json"))
    screen = runpy.run_path(str(archive.frozen.SCREEN))
    records, receipt_hashes, probes = {}, {}, {}
    for seed in SEEDS:
        saved = reference_records(condition, seed)
        receipt_path = output(f"{condition}_seed{seed}_validation.json")
        receipt = reference.read(receipt_path)
        job = plan["jobs"][str(seed)]
        with patch.object(archive, "PREFIX", PREFIX):
            parts = archive.parts_for(condition, seed)
        if ((receipt["status"], receipt["condition"], receipt["training_seed"], receipt["training_updates"],
             receipt["exploration"], receipt["new_frozen_episodes"]) != ("PASS", condition, seed, 0, False, 60)
                or receipt["protocol_sha256"] != protocol_sha
                or receipt["checkpoint_sha256"] != job["checkpoint_sha256"] or receipt["actor_sha256"] != job["actor_sha256"]
                or receipt["segments_sha256"] != {part.name: reference.digest(part) for part in parts}):
            raise ValueError(f"Invalid mechanism receipt: {condition} seed{seed}")

        def verify(family, *identity):
            validate_pair(family, saved, *identity)

        with patch.multiple(archive, SCENES=SCENES, verify_scene=verify):
            additions = archive.accepted_families(parts, condition, seed, job, protocol_sha)
        if tuple(additions) != SCENES[condition]:
            raise ValueError("The worker did not evaluate all registered scenes")
        records[seed] = {scene: {"arms": {ORIGINAL: saved[scene]["arms"][ORIGINAL],
                                        MARGIN: saved[scene]["arms"][MARGIN], **item["arms"]}}
                         for scene, item in additions.items()}
        probes[seed] = {scene: item["mechanism_probe"] for scene, item in additions.items()}
        receipt_hashes[receipt_path.name] = reference.digest(receipt_path)

    with patch.multiple(analysis, SCENES=SCENES, ARMS=(ORIGINAL, MARGIN, *ARMS),
                        RESTRICTED=MARGIN, DIRECT=MATCHED_LLF, BENEFIT=NONNEGATIVE):
        metrics, rows, deadline, _ = analysis.summarize(condition, records, screen)
    metrics["contrasts"] = reference.margin_labels(metrics["contrasts"])
    accepted = reference.read(reference.output(f"{condition}_summary.json"))
    for arm in (ORIGINAL, MARGIN):
        if metrics["pooled"][arm] != accepted["pooled"][arm]:
            raise ValueError(f"Expected the accepted {arm} metrics to be unchanged")
    for row in rows:
        for arm, probe in probes[row["training_seed"]][row["evaluation_seed"]].items():
            row.update({f"{arm}_{key}": value for key, value in probe.items()})
    counters = {arm: {key: sum(row[f"{arm}_{key}"] for row in rows) for key in PROBES} for arm in ARMS}
    tables = {name: analysis.PAIRED.csv_text(data) for name, data in (
        ("by_scene.csv", [reference.margin_labels(row) for row in rows]), ("deadline_budget.csv", deadline))}
    report = {"status": "PASS", "condition": condition, "training_seeds": list(SEEDS),
              "evaluation_seeds": list(SCENES[condition]), "training_updates": 0, "exploration": False,
              "new_frozen_episodes": len(rows) * len(ARMS), "reused_frozen_episodes": len(rows) * 2,
              "protocol_sha256": protocol_sha, "worker_receipt_sha256": receipt_hashes,
              "table_sha256": {name: hashlib.sha256(value.encode()).hexdigest() for name, value in tables.items()},
              "mechanism_probe": counters, **metrics}
    atomic_write_text_group([(output(f"{condition}_{name}"), value) for name, value in tables.items()]
                            + [(summary_path, json.dumps(report, indent=2, allow_nan=False) + "\n")],
                            group_name=f"{condition} frozen CPU mechanism comparison")
    print(f"{condition}: 180 new frozen episodes verified; reused the accepted controls", flush=True)


def verify_summary(condition):
    summary = reference.read(output(f"{condition}_summary.json"))
    if (summary["status"] != "PASS" or summary["new_frozen_episodes"] != 180
            or summary["protocol_sha256"] != reference.digest(output("protocol.json"))
            or any(reference.digest(output(f"{condition}_{name}")) != sha for name, sha in summary["table_sha256"].items())
            or any(reference.digest(LOGS / name) != sha for name, sha in summary["worker_receipt_sha256"].items())):
        raise ValueError(f"Existing summary failed verification: {condition}")


def run(workers):
    protocol_path = output("protocol.json")
    if not protocol_path.exists():
        archive.write_once(protocol_path, protocol())
    plan = registered()
    protocol_sha = reference.digest(protocol_path)
    for seed in SEEDS:
        path = output(f"seed{seed}_preflight.json")
        _, _, job = archive.preflight(seed, plan, verify_bytes=True)
        receipt = {"status": "PASS", "training_seed": seed, "checkpoint_sha256": job["checkpoint_sha256"],
                   "protocol_sha256": protocol_sha}
        if path.exists():
            if reference.read(path) != receipt:
                raise ValueError(f"Existing preflight differs for seed{seed}")
        else:
            archive.write_once(path, receipt)
    print("Checked the three 40k checkpoints, archived runtimes and registered comparison inputs", flush=True)

    def launch(job):
        condition, seed = job
        if output(f"{condition}_seed{seed}_validation.json").exists():
            return
        resume = any(LOGS.glob(output(f"{condition}_seed{seed}_part[0-9][0-9].jsonl").name))
        args = [sys.executable, "-B", "-X", "utf8", str(Path(__file__)), "worker", condition, str(seed)]
        if resume:
            args.append("--resume")
        attempt = len(list(LOGS.glob(output(f"{condition}_seed{seed}_execution*.log").name))) + 1
        with output(f"{condition}_seed{seed}_execution{attempt:02d}.log").open("x", encoding="utf-8") as stream:
            subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print(f"{condition} seed{seed}: 30 paired scenes complete", flush=True)

    jobs = [(condition, seed) for condition in SCENES for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch, jobs))
    for condition in SCENES:
        publish(condition)


if __name__ == "__main__":
    if Path.cwd().resolve() != ROOT:
        raise SystemExit(f"Run from {ROOT}")
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    campaign = phases.add_parser("run")
    campaign.add_argument("--workers", type=int, choices=(1, 2), default=1)
    child = phases.add_parser("worker")
    child.add_argument("condition", choices=SCENES)
    child.add_argument("seed", type=int, choices=SEEDS)
    child.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "run":
        sys.path.insert(0, str(ROOT))
        run(args.workers)
    else:
        worker(args.condition, args.seed, args.resume)
