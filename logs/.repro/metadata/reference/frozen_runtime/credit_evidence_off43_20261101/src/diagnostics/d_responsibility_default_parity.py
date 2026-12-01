"""Bounded real default-on D/Shared/D-LR parity against immutable old code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/pre_d_responsibility_20261028"
MANIFEST = "02d067da42d60f9b5faee80e10df90bf5b1b4b82a6c570d8009dc9806ed39a12"
OUT = ROOT / "logs/engineering/d_responsibility_20261028/default_parity"
VARIANTS = ("dual", "shared", "lr", "event-dual", "event-shared", "tx-off")


def verify_snapshot():
    raw = (SNAPSHOT / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("pre-responsibility-TD snapshot manifest changed")
    for relative, expected in json.loads(raw)["files"].items():
        path = (SNAPSHOT / relative).resolve()
        if not path.is_relative_to(SNAPSHOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("pre-responsibility-TD snapshot file changed: " + relative)


def execute(runtime, variant):
    if "src.config" in sys.modules:
        raise RuntimeError("parity must use a fresh standalone process")
    verify_snapshot()
    sys.path.insert(0, str(SNAPSHOT if runtime == "frozen" else ROOT))
    import torch
    from src.config import load_run_config
    from src.models.qmix_trainer import QMIXTrainer
    from src.models.qmix_continuation import CONTINUITY_KEYS, state_digest
    torch.set_num_threads(1)
    profile = ROOT / f"experiments/ablations/d-responsibility/configs/parity-{variant}.json"
    config = load_run_config(profile)
    trainer = QMIXTrainer(config)
    trainer.train()
    payload = trainer.payload("final")
    state = {key: payload[key] for key in CONTINUITY_KEYS}
    if state["steps"] != 64 or state["update_count"] != 15:
        raise ValueError("default parity real-step/update accounting differs")
    record = {"config_hash": config.config_hash, "science_state_sha256": state_digest(state),
              "implementation_contract": payload["implementation_contract"],
              "science_state": state, "variant": variant}
    directory = OUT / variant
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{runtime}.pt").open("xb") as stream:
        torch.save(record, stream)
    print(json.dumps({"runtime": runtime, "variant": variant, "steps": state["steps"],
                      "updates": state["update_count"], "science_state_sha256": record["science_state_sha256"]}), flush=True)


def validate(variant):
    import torch
    directory = OUT / variant
    left = torch.load(directory / "frozen.pt", weights_only=True, map_location="cpu")
    right = torch.load(directory / "current.pt", weights_only=True, map_location="cpu")
    for key in ("config_hash", "science_state_sha256", "implementation_contract", "variant"):
        if left[key] != right[key]:
            raise ValueError("default-on parity changed: " + variant + ":" + key)
    proof = {"schema": "d_responsibility_default_parity.v1", "status": "PASS", "variant": variant,
             "steps_per_backend": 64, "updates_per_backend": 15,
             "config_hash": left["config_hash"], "science_state_sha256": left["science_state_sha256"],
             "online_target_Adam_replay_RNG_credit_histories_and_contract_exact": True,
             "boundary": "Bounded CPU engineering; no new development performance result"}
    with (directory / "validation.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(proof, stream, ensure_ascii=False, indent=2)
    print(json.dumps(proof), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("frozen", "current", "validate"))
    parser.add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    validate(args.variant) if args.runtime == "validate" else execute(args.runtime, args.variant)


if __name__ == "__main__":
    main()
