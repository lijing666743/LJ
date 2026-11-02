"""Completion safeguards, using the real persisted engineering evidence."""
import copy
import json
from pathlib import Path

import pytest
import torch

from src.config import load_run_config
from src.training import shared_development_completion as completion


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-8k.json"
ENGINEERING = PROFILE.with_name("d-shared-seed42-engineering.json")
AUDIT = ROOT / "metadata/audits/ablations/20261023_shared_backbone/seed42_8k"


def test_console_requires_success_and_failure_takes_precedence(tmp_path):
    console = tmp_path / "unit_marker_fixture.log"
    assert completion.inspect_training_log(console) == "waiting"
    console.write_text("epoch=5/16 factual_steps=2500\n", encoding="utf-8")
    assert completion.inspect_training_log(console) == "waiting"
    console.write_text(completion.SUCCESS_MARKER, encoding="utf-8")
    assert completion.inspect_training_log(console) == "completed"
    for failure in ("status=failed", "Traceback (most recent call last):"):
        console.write_text(completion.SUCCESS_MARKER + "\n" + failure, encoding="utf-8")
        with pytest.raises(completion.CompletionError, match="reports a failure"):
            completion.inspect_training_log(console)


def test_waiting_and_failed_worker_never_enter_evaluation(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unfinished/failed trainer cannot enter completion")
    monkeypatch.setattr(completion, "complete_run", forbidden)
    console = tmp_path / "unit_unfinished_fixture.log"
    audit = tmp_path / "completion_audit"
    assert completion.run_worker(PROFILE, console, audit, once=True) == 0
    state = completion.read_json(audit / "completion_state.json")
    assert state["status"] == "waiting" and not state["worker_alive"]
    assert not (audit / "completion_worker.lock").exists()
    console.write_text("status=failed\n", encoding="utf-8")
    assert completion.run_worker(PROFILE, console, audit, once=True) == 1
    state = completion.read_json(audit / "completion_state.json")
    assert state["status"] == "failed" and state["error_type"] == "CompletionError"
    assert not (audit / "completion_worker.lock").exists()


def test_existing_worker_lock_blocks_duplicate_without_removing_lock(tmp_path):
    audit = tmp_path / "duplicate_audit"
    audit.mkdir()
    lock = audit / "completion_worker.lock"
    lock.write_text("unit-test-owner", encoding="utf-8")
    with pytest.raises(completion.CompletionError, match="lock exists"):
        completion.run_worker(PROFILE, tmp_path / "absent.log", audit, once=True)
    assert lock.read_text(encoding="utf-8") == "unit-test-owner"


def test_preflight_rechecks_actual_pinned_sources_and_rejects_drift(monkeypatch):
    from src.models import qmix_trainer
    cfg = load_run_config(PROFILE)
    assert completion.validate_preflight(cfg, AUDIT)["status"] == "PASS"
    monkeypatch.setattr(qmix_trainer, "implementation_fingerprints", lambda: {})
    with pytest.raises(completion.CompletionError, match="source changed"):
        completion.validate_preflight(cfg, AUDIT)


def test_completion_budget_guard_rejects_engineering_before_evaluation(tmp_path):
    console = tmp_path / "unit_success_marker_only_fixture.log"
    console.write_text(completion.SUCCESS_MARKER, encoding="utf-8")
    # A marker alone cannot promote the real 256-step engineering run to 8k.
    with pytest.raises(completion.CompletionError, match="authorized seed42 8k"):
        completion.complete_run(ENGINEERING, console, tmp_path, None)


def test_actual_engineering_artifacts_pass_full_training_validation():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = completion.validate_training(load_run_config(ENGINEERING))
    finally:
        torch.set_num_threads(before)
    assert result["status"] == "PASS"
    assert result["factual_steps"] == 256 and result["optimizer_updates"] == 63
    assert result["dashboard_csv_rows"] == 8 and result["paired_labels"] == 2
    assert result["json_csv_checkpoint_history_match"]
    assert all(result["finite_checkpoint_tensor_counts"].values())


def test_original_reference_recomputed_from_real_raw_sources_rejects_cache_drift():
    reference = completion.read_json(AUDIT / "original_D_reference.json")
    for relative, digest in reference["source_files_sha256"].items():
        assert completion.file_sha256(ROOT / relative) == digest
    expected = {(method, seed) for method in reference["evaluation"]["4000"]["methods"]
                for seed in reference["evaluation_seeds"]}
    for step, completed in ((4000, 43), (8000, 352)):
        result = completion._original_records(reference, step, expected)
        assert result[completion.METHOD]["completed"] == completed
    assert completion._original_training_cost(reference) == reference["training_cost"]
    altered = copy.deepcopy(reference)
    altered["evaluation"]["4000"]["methods"][completion.METHOD]["completed"] += 1
    with pytest.raises(completion.CompletionError, match="cached summary differs"):
        completion._original_records(altered, 4000, expected)
    altered = copy.deepcopy(reference)
    altered["training_cost"]["shadow_steps"] += 1
    with pytest.raises(completion.CompletionError, match="cached training cost differs"):
        completion._original_training_cost(altered)


def test_published_results_are_immutable_and_protected_paths_rejected(tmp_path):
    output = tmp_path / "unit_fixture.txt"
    completion.publish_text(output, "unit fixture\n")
    completion.publish_text(output, "unit fixture\n")
    with pytest.raises(completion.CompletionError, match="artifact differs"):
        completion.publish_text(output, "changed\n")
    assert output.read_text(encoding="utf-8") == "unit fixture\n"
    for path in (ROOT.parent / "outside", ROOT / "knowledge/result", ROOT / ".agents/result"):
        with pytest.raises(completion.CompletionError):
            completion.workspace_path(path)
