"""Real serial CPU/CUDA smoke, full-state extension and frozen engineering eval."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from ..config import load_run_config
from ..training.d_lr_campaign import digest, parse_resume_check, publish
from ..training.shared_uniform_credit_validation import validate_training_stage

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit/engineering"
CONSOLE = ROOT / "logs/engineering/shared_uniform_credit_20261030/console"


def logged(arguments, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        process = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", *arguments],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        result = process.wait()
    if result:
        raise RuntimeError(f"engineering command failed {result}: {path}")
    return path.read_text(encoding="utf-8")


def execute(variant, device):
    import torch
    from ..evaluation.qmix_runner import QMIXEvaluationRunner
    from ..evaluation.qmix_responsibility_telemetry import validate_responsibility_telemetry
    torch.set_num_threads(1)
    stem = "engineering" if device == "cpu" else "cuda-smoke"
    paths = {step: ROOT / f"experiments/ablations/shared-uniform-credit/configs/{stem}-{step}.json"
             for step in (256, 512)}
    # The first CPU entrypoint was invoked with a relative path. Preserve its
    # literal source_config_path provenance as well as the scientific hash.
    configs = {step: load_run_config(path)
               for step, path in paths.items()}
    audit = AUDIT / variant / device
    if device in ("cpu", "cuda"):
        output = logged(["main.py", "--config", str(paths[256])], CONSOLE / f"{variant}-{device}256.log")
        if "status=completed" not in output:
            raise ValueError("CUDA256 lacks successful completion marker")
    first = validate_training_stage(configs[256], 256)
    publish(audit / "01_actual256.json", first)
    source = first["source_checkpoint"]
    arguments = ["main.py", "--config", str(paths[512]), "--resume-from", source, "--extend-training-budget"]
    output = logged([*arguments, "--check-resume"], CONSOLE / f"{variant}-{device}-resume-check.log")
    restored = parse_resume_check(output, source_steps=256, source_updates=first["optimizer_updates"], target_steps=512)
    publish(audit / "02_resume.json", restored)
    output = logged(arguments, CONSOLE / f"{variant}-{device}512.log")
    if "status=completed" not in output or "status=failed" in output:
        raise ValueError("extension lacks successful completion marker")
    second = validate_training_stage(configs[512], 512, previous=first, restore_verification=restored)
    if digest(source) != first["source_checkpoint_sha256"]:
        raise ValueError("engineering source checkpoint changed during extension")
    publish(audit / "03_actual512.json", second)
    data = torch.load(second["source_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    if (data["credit_collection_state"]["pair_count"] <= 0
            or not any(row["tx_pair_loss"] > 0 and row["tx_pair_samples"] > 0 for row in data["updates"])
            or not any(row["responsibility_loss"] > 0 and row["responsibility_label_samples"] > 0 for row in data["updates"])):
        raise ValueError("Responsibility engineering must exercise raw responsibility targets and retained TX labels")
    del data
    source_hash = second["source_checkpoint_sha256"]
    config = configs[512]
    evaluation = replace(config, mode="evaluation", launch_profile=None,
        training=replace(config.training, mappo=replace(config.training.mappo, training_device="cpu")),
        output=replace(config.output, logs_dir=f"logs/engineering/shared_uniform_credit_20261030/frozen/{variant}/{device}"))
    runner = QMIXEvaluationRunner(evaluation, second["source_checkpoint"], device="cpu",
                                 checkpoint_purpose="development_checkpoint", expected_training_steps=512)
    result = runner.run(progress=lambda row: print(json.dumps(row), flush=True))
    episodes = [item.artifact_record(runner.run_id) for item in result["episodes"]]
    raw = Path(runner.artifact_paths()["responsibility_telemetry"]).read_text(encoding="utf-8")
    telemetry = [json.loads(line) for line in raw.splitlines()]
    receipt = validate_responsibility_telemetry(telemetry, episodes)
    if (len(episodes) != 20 or receipt["episodes"] != 5 or result["manifest"]["network_updates"] != 0
            or digest(second["source_checkpoint"]) != source_hash):
        raise ValueError("engineering frozen evaluation coverage or immutability failed")
    publish(audit / "04_frozen.json", {"status": "PASS", "records": len(episodes),
        "network_updates": 0, "checkpoint_unchanged": True, "telemetry": receipt,
        "manifest": result["manifest"], "artifacts": result["artifacts"],
        "boundary": "32-slot engineering scenarios, not development605 performance"})
    print(json.dumps({"variant": variant, "device": device, "status": "PASS",
                      "steps": [256, 512], "replayed_steps": 0, "frozen_records": 20}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--variant", choices=("shared-uniform-credit",), default="shared-uniform-credit")
    args = parser.parse_args()
    execute(args.variant, args.device)


if __name__ == "__main__":
    main()
