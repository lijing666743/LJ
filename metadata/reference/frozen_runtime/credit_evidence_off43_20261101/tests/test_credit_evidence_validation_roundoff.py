"""Production minibatch geometry must tolerate ULP rounding, not disabled TD."""
import copy
from dataclasses import replace
import math

import pytest

from src.config import load_run_config
from src.env.randomness import derive_training_episode_seed
from src.training.credit_evidence_protocol import PROFILES
from src.training.credit_evidence_validation import validate_history


def fixture_history():
    config = load_run_config(PROFILES / "uniform-seed43-40k.json")
    config = replace(config, training=replace(config.training, qmix=replace(config.training.qmix,
                     max_training_environment_steps=1500, max_training_episodes=3)))
    lengths = [32]*30 + [20, 20]
    weighted_unit = 0.
    for length in lengths:
        weighted_unit += length / sum(lengths)
    assert weighted_unit != 1. and abs(weighted_unit - 1.) < 1e-14
    episodes = [{"episode": i, "epoch": i+1, "seed": 43, "environment_steps": (i+1)*500,
                 "environment_seed": derive_training_episode_seed(43, i), "c_feature_backbone_mode": "shared_single_v1",
                 "responsibility_td_supervision_mode": "uniform_td_on_v1"} for i in range(3)]
    clocks = [1000, *range(1032, 1500, 32), 1500]
    assert len(clocks) == 17
    updates = [{"update": i+1, "environment_steps": clock, "target_updated": False,
                "uniform_auxiliary_label_indicator": weighted_unit,
                "responsibility_supervision_coefficient": weighted_unit,
                "responsibility_applied_samples": 4*sum(lengths), "responsibility_label_samples": 4*sum(lengths),
                "responsibility_optimized_loss": 0.375, "responsibility_loss": 0.375} for i, clock in enumerate(clocks)]
    return config, {"episodes": episodes, "updates": updates}


def test_actual_32_sequence_short_tail_unit_rounding_is_accepted():
    config, data = fixture_history()
    proof = validate_history(data, config, 1500)
    assert proof["episodes"] == 3 and proof["optimizer_updates"] == 17


@pytest.mark.parametrize("field", ["uniform_auxiliary_label_indicator", "responsibility_supervision_coefficient"])
@pytest.mark.parametrize("value", [0., .5, 1.00000001, 1.000001, math.nan, math.inf])
def test_disabled_wrong_or_nonfinite_unit_flags_still_rejected(field, value):
    config, data = fixture_history()
    data["updates"][0][field] = value
    with pytest.raises(ValueError, match="update 1"):
        validate_history(data, config, 1500)


@pytest.mark.parametrize("field,value", [("responsibility_applied_samples", 0),
    ("responsibility_applied_samples", 1), ("responsibility_optimized_loss", 0.), ("responsibility_optimized_loss", .374)])
def test_samples_and_optimized_loss_checks_are_not_relaxed(field, value):
    config, data = fixture_history()
    data["updates"][0][field] = value
    with pytest.raises(ValueError, match="update 1"):
        validate_history(data, config, 1500)
