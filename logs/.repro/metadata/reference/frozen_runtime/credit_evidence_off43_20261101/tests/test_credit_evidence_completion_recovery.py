"""The recovery guard permits no additional training or live-owner takeover."""
import pytest
from src.training.credit_evidence_completion_recovery import validate_failure_context


def failed_state():
    return {"status": "failed", "failed_phase": "training_validation", "current_variant": "uniform",
            "known_completed_steps": 40000, "known_completed_epochs": 80, "active_child_pid": None,
            "error": "Uniform targets/optimization were not actually applied"}


def test_only_completed_training_validation_failure_allowed():
    validate_failure_context(failed_state(), lock_exists=False)


@pytest.mark.parametrize("key,value", [("status", "running"), ("status", "completed"),
    ("failed_phase", "CUDA_training"), ("known_completed_steps", 36000),
    ("active_child_pid", 12345), ("current_variant", "responsibility"), ("error", "other failure")])
def test_wrong_failure_or_active_owner_rejected(key, value):
    state = failed_state()
    state[key] = value
    with pytest.raises(ValueError):
        validate_failure_context(state, lock_exists=False)


def test_existing_campaign_lock_rejected():
    with pytest.raises(ValueError):
        validate_failure_context(failed_state(), lock_exists=True)
