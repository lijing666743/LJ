"""Saved-artifact-only reductions; fixtures are copied actual frozen metrics."""
from copy import deepcopy
import csv
import io

import pytest

from src.diagnostics import d_shared_behavior as behavior


@pytest.fixture(scope="module")
def saved_sources():
    return (behavior.load_saved_evaluation(behavior.ROOT / behavior.ORIGINAL, backbone_mode="dual_private_v1"),
            behavior.load_saved_evaluation(behavior.ROOT / behavior.SHARED, backbone_mode="shared_single_v1"))


def test_actual_frozen_results_and_scene_directions(saved_sources):
    result = behavior.compare_saved(*saved_sources)
    assert result["pooled"]["D"]["completed"] == 425
    assert result["pooled"]["D-Shared"]["completed"] == 430
    deltas = {row["evaluation_seed"]: row for row in result["scene_delta_rows"]}
    assert [deltas[seed]["completed"] for seed in behavior.SCENES] == [0, 2, -3, 1, 5]
    assert result["checks"]["matching_fixed_baselines"] == 15
    assert len(result["focus_scenes"]) == 4
    assert len(result["unavailable"]) == 7


def test_completed_delay_is_weighted_not_scene_mean(saved_sources):
    result = behavior.compare_saved(*saved_sources)
    assert result["pooled"]["D"]["completed_task_weighted_e2e_delay_s"] == pytest.approx(0.4154823529411765)
    assert result["pooled"]["D-Shared"]["completed_task_weighted_e2e_delay_s"] == pytest.approx(0.40213953488372095)
    assert result["pooled"]["D"]["slot_weighted_backlog_mean_tasks"] == pytest.approx(6.0996)
    assert result["pooled"]["D-Shared"]["slot_weighted_backlog_mean_tasks"] == pytest.approx(6.2004)


def test_sources_reject_wrong_backbone_or_update_contract():
    with pytest.raises(ValueError, match="backbone"):
        behavior.load_saved_evaluation(behavior.ROOT / behavior.ORIGINAL, backbone_mode="shared_single_v1")


@pytest.mark.parametrize("field", ["external_trace_sha256", "metrics"])
def test_source_or_fixed_baseline_mismatch_rejected(saved_sources, field):
    left, right = deepcopy(saved_sources)
    if field == "metrics":
        right["rows"][1044, "local_only"][field]["completed"] += 1
    else:
        right["rows"][1044, behavior.METHOD][field] = "unrelated"
    with pytest.raises(ValueError, match="differ"):
        behavior.compare_saved(left, right)


def test_task_and_energy_accounting_rejected(saved_sources):
    original, _ = saved_sources
    manifest = original["manifest"]
    row = deepcopy(original["rows"][1044, behavior.METHOD])
    row["metrics"]["completed"] += 1
    with pytest.raises(ValueError, match="conservation"):
        behavior.validate_episode(row, manifest)
    row = deepcopy(original["rows"][1044, behavior.METHOD])
    row["metrics"]["total_energy_j"] += 1
    with pytest.raises(ValueError, match="energy"):
        behavior.validate_episode(row, manifest)


def test_csv_roundtrip_keeps_na_and_actual_scene_counts(saved_sources):
    result = behavior.compare_saved(*saved_sources)
    rows = list(csv.DictReader(io.StringIO(behavior.csv_text(result["scene_rows"]))))
    assert len(rows) == 10
    assert [(row["variant"], row["completed"]) for row in rows if row["evaluation_seed"] == "1046"] == [("D", "72"), ("D-Shared", "77")]
    missing = [{"metric": key, "value": None, "available": False} for key in result["unavailable"]]
    assert all(row["value"] == "" for row in csv.DictReader(io.StringIO(behavior.csv_text(missing))))


def test_actual_source_inventory_and_immutable_read():
    result, evidence = behavior.analyze_sources()
    assert evidence["source_files_unchanged_after_read"] is True
    assert len(evidence["source_files_sha256"]) == 8
    assert evidence["new_environment_steps"] == evidence["new_evaluation_episodes"] == evidence["optimizer_updates"] == 0
    assert "action_trace_sha256" in evidence["persisted_episode_keys"]
    assert "action_trace" not in evidence["persisted_episode_keys"]
    assert result["unavailable"]["route_local_remote_defer_counts"]
