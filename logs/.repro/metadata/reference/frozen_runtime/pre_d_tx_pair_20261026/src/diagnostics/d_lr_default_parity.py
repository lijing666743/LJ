"""Real bounded legacy-D science parity across the frozen/current runtimes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/engineering/d_route_encoder_lr_20261024/default_parity"
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/pre_d_lr_20261024"
MANIFEST = "972c85421a5650927b99134047e410c25e1aa913af8c460c46a4f35b54521841"


def verify_snapshot():
    raw = (SNAPSHOT / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("pre D-LR manifest differs")
    data = json.loads(raw)
    for name, digest in data["files"].items():
        path = (SNAPSHOT / name).resolve()
        if not path.is_relative_to(SNAPSHOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("pre D-LR file differs")


def execute(runtime):
    if "src" in sys.modules:
        raise RuntimeError("parity backend requires a fresh standalone process")
    verify_snapshot()
    sys.path.insert(0, str(SNAPSHOT if runtime == "frozen" else ROOT))
    import torch
    from src.config import load_run_config
    from src.models.qmix_trainer import QMIXTrainer
    from src.models.qmix_continuation import CONTINUITY_KEYS, state_digest
    torch.set_num_threads(1)
    config = load_run_config(ROOT / "experiments/ablations/d-route-encoder-lr/configs/d-legacy-parity-64.json")
    trainer = QMIXTrainer(config)
    trainer.train()
    payload = trainer.payload("final")
    state = {key: payload[key] for key in CONTINUITY_KEYS}
    if state["steps"] != 64 or state["update_count"] != 15 or state["credit_collection_state"]["pair_count"] != 0:
        raise ValueError("default parity accounting differs")
    data = {"config_hash": config.config_hash, "science_state": state,
            "science_state_sha256": state_digest(state), "contract": payload["implementation_contract"]}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (runtime + ".pt")).open("xb") as stream:
        torch.save(data, stream)
    print(json.dumps({"runtime": runtime, "steps": 64, "updates": 15,
                      "science_state_sha256": data["science_state_sha256"]}), flush=True)


def validate():
    import torch
    left = torch.load(OUT / "frozen.pt", weights_only=True, map_location="cpu")
    right = torch.load(OUT / "current.pt", weights_only=True, map_location="cpu")
    if any(left[key] != right[key] for key in ("config_hash", "science_state_sha256", "contract")):
        raise ValueError("legacy default science changed across implementation")
    result = {"schema": "d_lr_default_science_parity.v1", "status": "PASS", "steps_per_backend": 64,
        "updates_per_backend": 15, "config_hash": left["config_hash"], "science_state_sha256": left["science_state_sha256"],
        "online_target_Adam_replay_rng_credit_and_histories_exact": True,
        "original_contract_exact": True, "shadow_pairs": 0,
        "boundary": "Two bounded CPU legacy-D runs; no new evaluation or performance conclusion."}
    with (OUT / "validation.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("frozen", "current", "validate"))
    args = parser.parse_args()
    validate() if args.runtime == "validate" else execute(args.runtime)


if __name__ == "__main__":
    main()
