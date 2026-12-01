"""Audit guards for the common development comparison."""
from copy import deepcopy

import pytest

from src.evaluation.development_bridge import (
    SCENES, shared_reference, sources, validate_pair, validate_rows,
)


@pytest.fixture(scope="module")
def reference():
    groups, _ = shared_reference(sources())
    return groups["Shared42"]


def test_saved_shared_reference_is_twenty_paired_episodes(reference):
    assert len(reference) == 20
    assert sum(row["metrics"]["generated"] for row in reference) == 2373


def test_same_scene_seed_with_different_realization_is_rejected(reference):
    records = deepcopy(reference)
    records[0]["external_trace_sha256"] = "different"
    with pytest.raises(ValueError, match="External trace"):
        validate_pair(records, reference)


@pytest.mark.parametrize("field", ["completed", "total_energy_j"])
def test_conservation_failures_are_rejected(reference, field):
    records = deepcopy(reference)
    records[0]["metrics"][field] += 1
    with pytest.raises(ValueError, match="Invalid frozen episode"):
        validate_rows(records, SCENES, "c_feature_credit_qmix")
