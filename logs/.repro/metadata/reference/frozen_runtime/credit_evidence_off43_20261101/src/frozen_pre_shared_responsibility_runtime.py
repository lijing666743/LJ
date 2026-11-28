"""Verify and run the exact source preceding shared responsibility supervision ablation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

SNAPSHOT_RELATIVE = Path("metadata/reference/frozen_runtime/pre_shared_responsibility_20261029")
MANIFEST_SHA256 = "01afcb1a917e87d66c37619e0d7fbc353072bc67784cfe825fe29a9c2b8bac93"


def verify_frozen_runtime(workspace=None):
    root = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    snapshot = root / SNAPSHOT_RELATIVE
    raw = (snapshot / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("pre-shared-responsibility manifest identity differs")
    manifest = json.loads(raw)
    if manifest.get("schema") != "frozen_pre_shared_responsibility_runtime.v1":
        raise ValueError("pre-shared-responsibility manifest schema differs")
    for relative, expected in manifest["files"].items():
        path = (snapshot / relative).resolve()
        if not path.is_relative_to(snapshot.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("pre-shared-responsibility frozen file differs: " + relative)
    return snapshot


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    try:
        snapshot = verify_frozen_runtime(root)
        if args == ["--verify-only"]:
            print("Pre-responsibility-TD runtime verified: " + str(snapshot))
            return 0
        if args[:1] == ["--"]:
            args = args[1:]
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(snapshot / "main.py"), *args],
                              cwd=root, check=False).returncode
    except (OSError, ValueError) as exc:
        print("Frozen pre-shared-responsibility runtime error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
