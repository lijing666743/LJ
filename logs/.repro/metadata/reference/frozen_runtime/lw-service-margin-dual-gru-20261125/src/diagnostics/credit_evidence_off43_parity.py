"""Fresh-process scientific-state parity against the pre-OFF-wrapper snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/credit_evidence_off43_20261101"
OUT = ROOT / "logs/engineering/credit_evidence_off43_20261101/parity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("frozen", "current", "validate"))
    parser.add_argument("variant", choices=("responsibility", "uniform", "off"))
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    directory = OUT / args.variant
    directory.mkdir(parents=True, exist_ok=True)
    if args.runtime == "validate":
        left, right = [torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True) for name in ("frozen", "current")]
        if any(left[key] != right[key] for key in ("state_sha256", "config_hash", "implementation_contract")):
            raise ValueError("Actual old scientific state changed: " + args.variant)
        proof = {"status": "PASS", "steps_per_runtime": 64, "updates_per_runtime": 15,
                 "science_state_sha256": left["state_sha256"], "actual_imports": [left["actual_imports"], right["actual_imports"]]}
        with (directory / "validation.json").open("x", encoding="utf-8") as stream:
            json.dump(proof, stream, ensure_ascii=False, indent=2)
    else:
        if "src" in sys.modules:
            raise RuntimeError("Parity requires a fresh process")
        runtime = SNAPSHOT if args.runtime == "frozen" else ROOT
        sys.path.insert(0, str(runtime))
        from src.config import load_run_config
        from src.models.qmix_trainer import QMIXTrainer
        from src.models.qmix_continuation import CONTINUITY_KEYS, state_digest
        import src.config, src.models.qmix_trainer
        actual = {m.__name__: str(Path(m.__file__).resolve()) for m in (src.config, src.models.qmix_trainer)}
        if any(not Path(path).is_relative_to(runtime) for path in actual.values()):
            raise ValueError("Wrong scientific import path")
        config = load_run_config(ROOT / f"experiments/credit_evidence/20261031_off43/parity-{args.variant}.json")
        trainer = QMIXTrainer(config)
        trainer.train()
        payload = trainer.payload("final")
        state = {key: payload[key] for key in CONTINUITY_KEYS}
        if state["steps"] != 64 or state["update_count"] != 15:
            raise ValueError("Actual parity budget differs")
        with (directory / f"{args.runtime}.pt").open("xb") as stream:
            torch.save({"state_sha256": state_digest(state), "config_hash": config.config_hash,
                        "implementation_contract": payload["implementation_contract"], "actual_imports": actual}, stream)
        proof = {"status": "PASS", "runtime": args.runtime, "variant": args.variant, "steps": 64, "updates": 15}
    print(json.dumps(proof, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
