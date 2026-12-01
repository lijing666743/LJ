"""Verify and run the exact source preceding the Route event ablation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

SNAPSHOT_RELATIVE = Path("metadata/reference/frozen_runtime/pre_d_event_20261025")
MANIFEST_SHA256 = "370afded4d655c48577c8424cac552923063c2e91267413d624d45c139cd0398"


def verify_frozen_runtime(workspace=None):
    root = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    snapshot = root / SNAPSHOT_RELATIVE
    raw = (snapshot / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("pre-event manifest identity differs")
    manifest = json.loads(raw)
    if manifest.get("schema") != "frozen_pre_d_event_runtime.v1":
        raise ValueError("pre-event manifest schema differs")
    for relative, expected in manifest["files"].items():
        path = (snapshot / relative).resolve()
        if not path.is_relative_to(snapshot.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("pre-event frozen file differs: " + relative)
    return snapshot


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    try:
        snapshot = verify_frozen_runtime(root)
        if args == ["--verify-only"]:
            print("Pre-event runtime verified: " + str(snapshot))
            return 0
        if args[:1] == ["--"]:
            args = args[1:]
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(snapshot / "main.py"), *args],
                              cwd=root, check=False).returncode
    except (OSError, ValueError) as exc:
        print("Frozen pre-event runtime error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
