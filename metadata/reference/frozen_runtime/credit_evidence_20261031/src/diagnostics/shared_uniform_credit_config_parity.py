"""Check every frozen pre-Responsibility JSON identity in fresh runtimes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "metadata/reference/frozen_runtime/pre_shared_uniform_credit_20261030"
OUT = ROOT / "logs/engineering/shared_uniform_credit_20261030/config_parity"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("frozen", "current", "validate"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.runtime == "validate":
        left, right = (json.loads((OUT / f"{kind}.json").read_text(encoding="utf-8"))
                       for kind in ("frozen", "current"))
        if left != right:
            raise ValueError("historical configuration bytes/validity/canonical identities changed")
        result = {"status": "PASS", "files": len(left),
                  "loadable_identity_matches": sum("config_hash" in value for value in left.values()),
                  "all_original_files_byte_unchanged": True}
        with (OUT / "validation.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        print(json.dumps(result), flush=True)
        return
    if "src.config" in sys.modules:
        raise RuntimeError("configuration parity requires a fresh process")
    sys.path.insert(0, str(SNAPSHOT if args.runtime == "frozen" else ROOT))
    from src.config import load_run_config
    import src.config
    expected=SNAPSHOT if args.runtime=="frozen" else ROOT
    assert Path(src.config.__file__).resolve().is_relative_to(expected), "wrong actual config source"
    with (OUT/f"{args.runtime}_import_identity.json").open("x",encoding="utf-8") as stream:
        json.dump({"status":"PASS","runtime":args.runtime,"actual_config":str(src.config.__file__),"expected_source_root":str(expected)},stream)
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text(encoding="utf-8"))
    result = {}
    for relative, expected in manifest["files"].items():
        if not relative.endswith(".json"):
            continue
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("original configuration file changed: " + relative)
        row = {"file_sha256": actual}
        try:
            row["config_hash"] = load_run_config(path).config_hash
        except (ValueError, KeyError, TypeError) as exc:
            row["validation_error"] = str(exc)
        result[relative] = row
    with (OUT / f"{args.runtime}.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
    print(json.dumps({"runtime": args.runtime, "files": len(result)}), flush=True)


if __name__ == "__main__":
    main()
