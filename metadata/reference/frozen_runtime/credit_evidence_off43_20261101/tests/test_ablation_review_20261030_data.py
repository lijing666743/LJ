"""Arithmetic and evidence gates; synthetic fixtures never become result files."""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from src.analysis import ablation_review_20261030_data as review


def records(completions=(1, 2, 0, 4, 3)):
    output = []
    for index, done in enumerate(completions):
        metrics = {"generated": 10, "completed": done, "expired": 10 - done,
            "truncated": 0, "total_energy_j": float(index + 1),
            "cpu_energy_j": (index + 1) * .8, "tx_energy_j": (index + 1) * .2,
            "completed_task_e2e_delay_s": index + 1.0 if done else None,
            "total_reward": float(done)}
        for method in (review.METHOD, "local_only", "heuristic", "random"):
            output.append({"method_id": method, "evaluation_seed": review.SEEDS[index],
                "episode_horizon": 500, "metrics": dict(metrics)})
    return output


def test_pooled_completion_energy_and_delay_use_correct_denominators():
    actual = review.validate_frozen_records(records(), expected_generated=50)
    assert actual["generated"] == 50 and actual["completed"] == 10
    assert actual["completion_ratio"] == .2
    assert actual["energy_per_completed_task_j"] == 1.5
    assert actual["completed_task_weighted_e2e_delay_s"] == 3.6


def test_zero_completions_leave_ratio_metrics_undefined():
    actual = review.validate_frozen_records(records((0,) * 5), expected_generated=50)
    assert actual["completion_ratio"] == 0
    assert actual["total_energy_j"] == 15
    assert actual["energy_per_completed_task_j"] is None
    assert actual["completed_task_weighted_e2e_delay_s"] is None


@pytest.mark.parametrize("mutation", ("denominator", "horizon", "duplicate_scene", "task_conservation", "energy_conservation"))
def test_invalid_frozen_record_contract_rejected(mutation):
    saved = records()
    expected = 50
    if mutation == "denominator":
        expected = 605
    elif mutation == "horizon":
        saved[0]["episode_horizon"] = 4
    elif mutation == "duplicate_scene":
        saved[0]["evaluation_seed"] = review.SEEDS[1]
    elif mutation == "task_conservation":
        saved[0]["metrics"]["generated"] += 1
    else:
        saved[0]["metrics"]["total_energy_j"] += .5
    with pytest.raises(ValueError):
        review.validate_frozen_records(saved, expected_generated=expected)


def complete_index():
    return ([{"variant": name, "training_steps": step} for name in review.VARIANTS[:-1] for step in review.STEPS]
        + [{"variant": review.NEW_VARIANT, "training_steps": 40000}]
        + [{"variant": name, "training_steps": step} for name in ("C", "C-Shared") for step in (4000, 8000)])


def test_new_final_only_arm_has_no_invented_intermediate_curve():
    accepted = complete_index()
    review.validate_checkpoint_coverage(accepted)
    assert len(accepted) == 75
    for invalid in (accepted + [{"variant": review.NEW_VARIANT, "training_steps": 4000}],
                    accepted[:-1], accepted + [accepted[0]]):
        with pytest.raises(ValueError, match="coverage"):
            review.validate_checkpoint_coverage(invalid)


def final_fixture():
    # Explicit local arithmetic fixture, never published as an experiment.
    completed = {"D": 425, "D-Shared": 430, "D-LR": 390, "D−Event": 410,
        "Shared−Event": 410, "D−TX-Pair": 420, "D−Responsibility": 422,
        review.NEW_VARIANT: 415}
    return [{"variant": name, "completed": count, "completion_ratio": count / 605,
        "total_energy_j": 180., "energy_per_completed_task_j": 180. / count,
        "completed_task_weighted_e2e_delay_s": .4} for name, count in completed.items()]


def test_each_shared_treatment_uses_shared_on_as_its_reference():
    rows = review.component_effects(final_fixture())
    row = next(r for r in rows if r["intervention"] == review.NEW_VARIANT and r["metric"] == "completed")
    assert row["reference_variant"] == "D-Shared"
    assert row["benefit_reference_minus_treatment"] == 15
    event = next(r for r in rows if r["intervention"] == "Shared−Event" and r["metric"] == "completed")
    assert event["benefit_reference_minus_treatment"] == 20
    structure = next(r for r in rows if r["intervention"] == "D-Shared" and r["metric"] == "completed")
    assert structure["is_component_removal"] is False
    assert structure["comparison_kind"] == "structure_control"
    assert structure["treatment_minus_reference"] == 5


def test_interaction_convention_is_fixed_and_not_absolute_ranking():
    rows = review.interactions(final_fixture())
    role = next(r for r in rows if r["factor"] == "Responsibility TD" and r["metric"] == "completed")
    event = next(r for r in rows if r["factor"] == "Route event Q" and r["metric"] == "completed")
    assert (role["dual_on_minus_off"], role["shared_on_minus_off"], role["dual_benefit_minus_shared_benefit"]) == (3, 15, -12)
    assert event["dual_benefit_minus_shared_benefit"] == -5


def test_saved_source_hash_gate_rejects_mutation_and_escape(tmp_path):
    source = tmp_path / "accepted.json"
    source.write_bytes(b'{"explicit_unit_fixture":true}')
    expected = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
    assert review.verify_expected_inputs(expected, root=tmp_path) == expected
    source.write_bytes(b'{"explicit_unit_fixture":false}')
    with pytest.raises(ValueError, match="identity changed"):
        review.verify_expected_inputs(expected, root=tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        review.verify_expected_inputs({"../outside.json": "irrelevant"}, root=tmp_path)


def test_derived_table_publication_does_not_overwrite_conflicting_results(tmp_path):
    path = tmp_path / "explicit_unit_fixture.csv"
    with patch.object(review, "ROOT", tmp_path):
        review.write_csv(path, [{"fixture": "first"}])
        before = path.read_bytes()
        review.write_csv(path, [{"fixture": "first"}])
        assert path.read_bytes() == before
        with pytest.raises(FileExistsError):
            review.write_csv(path, [{"fixture": "different"}])
        assert path.read_bytes() == before
