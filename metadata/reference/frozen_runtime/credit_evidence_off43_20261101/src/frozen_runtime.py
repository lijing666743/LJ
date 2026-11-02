"""Verify and launch the original C/D source snapshot without changing models.

The child uses the frozen main.py as a script and the original workspace as
cwd, so source checks use frozen bytes while relative artifact paths retain
their original meaning. Existing Git/device/checkpoint restrictions still apply.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


SNAPSHOT_RELATIVE = Path("metadata/reference/frozen_runtime/cd40k_20261023")
MANIFEST_SHA256 = "fb88406a143f4ffda8ea751b7ea4c470b7adf0bb5ff2107a0cce14cba715463a"


def verify_frozen_runtime(workspace: Path | None = None) -> Path:
    """Check the pinned manifest and every original source/configuration byte."""
    root = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
    frozen = root / SNAPSHOT_RELATIVE
    manifest_path = frozen / "manifest.json"
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("frozen runtime manifest identity differs")
    manifest = json.loads(raw)
    if manifest.get("schema") != "frozen_cd_runtime.v1":
        raise ValueError("unsupported frozen runtime manifest")
    for relative, expected in manifest["files"].items():
        path = (frozen / relative).resolve()
        if not path.is_relative_to(frozen.resolve()):
            raise ValueError("frozen runtime manifest path escapes snapshot")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("frozen runtime source differs: " + relative)
    for relative, expected in manifest["qmix_fingerprints"].items():
        if manifest["files"].get(relative) != expected:
            raise ValueError("frozen QMIX fingerprint differs: " + relative)
    return frozen


def main(argv: list[str] | None = None) -> int:
    """Forward explicit arguments to the original, strictly verified launcher."""
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[1]
    try:
        frozen = verify_frozen_runtime(root)
        if args == ["--verify-only"]:
            print("Frozen C/D runtime verified: " + str(frozen))
            return 0
        if args[:1] == ["--"]:
            args = args[1:]
        if sys.flags.safe_path or os.environ.get("PYTHONSAFEPATH"):
            raise ValueError("frozen script requires the script directory on sys.path")
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(frozen / "main.py"), *args],
            cwd=root, check=False,
        ).returncode
    except (OSError, ValueError) as exc:
        print("Frozen runtime error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
