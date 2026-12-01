"""Frozen runtime identity and forwarding guard tests."""
import hashlib
import json

import pytest

from src import frozen_pre_d_lr_runtime as runtime


def test_actual_snapshot_retains_all_recorded_files():
    snapshot = runtime.verify_frozen_runtime()
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 190
    assert len(manifest["existing_config_files"]) == 34


def test_tampered_source_and_manifest_are_rejected(tmp_path, monkeypatch):
    snapshot = tmp_path / "frozen"; snapshot.mkdir()
    source = snapshot / "main.py"; source.write_text("original", encoding="utf-8")
    manifest = snapshot / "manifest.json"
    manifest.write_text(json.dumps({"schema": "frozen_pre_d_lr_runtime.v1", "files": {"main.py": hashlib.sha256(source.read_bytes()).hexdigest()}}), encoding="utf-8")
    monkeypatch.setattr(runtime, "SNAPSHOT_RELATIVE", snapshot.relative_to(tmp_path))
    monkeypatch.setattr(runtime, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert runtime.verify_frozen_runtime(tmp_path) == snapshot
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="file differs"):
        runtime.verify_frozen_runtime(tmp_path)
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest identity"):
        runtime.verify_frozen_runtime(tmp_path)
