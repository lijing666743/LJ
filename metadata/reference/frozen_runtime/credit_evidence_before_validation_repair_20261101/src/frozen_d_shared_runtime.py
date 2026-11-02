"""Strictly launch the pre-C-shared D-Shared source snapshot.

The immutable snapshot keeps existing C/D and D-Shared checkpoints usable
after explicitly authorized C-only implementation changes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SNAPSHOT_RELATIVE = Path("metadata/reference/frozen_runtime/d_shared40k_20261024")
MANIFEST_SHA256 = "09c8cb589ef74730e7bb5e53f1e28636df2f36986d4a3e7fe7466a6b986491a8"


def verify_frozen_runtime(workspace: Path | None = None) -> Path:
    root = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    frozen = root / SNAPSHOT_RELATIVE
    raw = (frozen / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("pre-C-shared runtime manifest identity differs")
    manifest = json.loads(raw)
    if manifest.get("schema") != "frozen_cd_shared_runtime.v1":
        raise ValueError("unsupported pre-C-shared frozen manifest")
    for relative, expected in manifest["files"].items():
        path = (frozen / relative).resolve()
        if not path.is_relative_to(frozen.resolve()):
            raise ValueError("frozen manifest path escapes snapshot")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("frozen runtime source differs: " + relative)
    for relative, expected in manifest["qmix_fingerprints"].items():
        if manifest["files"].get(relative) != expected:
            raise ValueError("frozen D-Shared scientific fingerprint differs: " + relative)
    return frozen


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    try:
        frozen = verify_frozen_runtime(root)
        if args == ["--verify-only"]:
            print("Frozen pre-C-shared D runtime verified: " + str(frozen))
            return 0
        if args[:1] == ["--"]:
            args = args[1:]
        if sys.flags.safe_path or os.environ.get("PYTHONSAFEPATH"):
            raise ValueError("frozen script requires its script directory on sys.path")
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(frozen / "main.py"), *args],
            cwd=root, check=False,
        ).returncode
    except (OSError, ValueError) as exc:
        print("Frozen D-Shared runtime error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
