"""Immutable D-Shared runtime identity and usable public entrypoint."""
from pathlib import Path
import subprocess
import sys
import pytest
from src.frozen_d_shared_runtime import MANIFEST_SHA256, SNAPSHOT_RELATIVE, verify_frozen_runtime


def test_snapshot_and_all_scientific_fingerprints_verify():
    frozen = verify_frozen_runtime()
    assert frozen.name == "d_shared40k_20261024"
    assert (frozen / "src/models/c_feature_qmix_shared.py").is_file()


def test_manifest_tampering_is_rejected_before_any_source_is_loaded(tmp_path):
    frozen = tmp_path / SNAPSHOT_RELATIVE
    frozen.mkdir(parents=True)
    (frozen / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="identity differs"):
        verify_frozen_runtime(tmp_path)


def test_original_public_entrypoint_help_remains_executable():
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "src.frozen_d_shared_runtime", "--", "--help"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout and "--resume-from" in result.stdout
