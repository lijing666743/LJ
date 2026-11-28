"""Check that the isolated 0.75 treatment changes only Route Event-Q supervision."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import load_run_config
from src.models import c_feature_qmix_credit as credit
from src.models.qmix_trainer import QMIXTrainer, validate_checkpoint_contract


if not hasattr(credit, "ROUTE_EVENT_WEIGHTED"):
    pytest.skip("The Event-Q weight treatment is installed only in the isolated runtime", allow_module_level=True)

from tests.test_d_event_credit import gradient_map, independent_components, synthetic_case


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(params=("dual_main_to_route_fixed_v1", "shared_single_v1"))
def candidate(request, tmp_path):
    profile = Path(__file__).resolve().parents[1] / "candidate.json"
    return load_run_config(profile, cli_overrides={
        "training.mappo.training_device": "cpu",
        "training.qmix.c_feature_backbone_mode": request.param,
        "output.logs_dir": str(tmp_path / "logs"),
        "output.plots_dir": str(tmp_path / "plots"),
        "output.dashboard_logs_dir": str(tmp_path / "dashboard"),
    })


def test_auxiliary_loss_and_gradient_only_rescale_route_event(candidate, monkeypatch):
    def forbid_step(*args, **kwargs):
        raise AssertionError("Preflight must not perform optimizer updates")

    monkeypatch.setattr(torch.optim.Adam, "step", forbid_step)
    learner, output, sequence, replay, role_target = synthetic_case(candidate)
    arguments = (learner.online, learner.target, sequence, output, replay, 0.99, role_target, "cpu")
    weighted, statistics = credit.auxiliary_losses(*arguments)
    role, event, task_value, tx_pair = independent_components(
        learner.online, learner.target, output, sequence, replay, role_target)
    expected = role + 0.75 * event + 0.5 * task_value + 0.5 * tx_pair
    assert event.detach().item() > 0.0
    torch.testing.assert_close(weighted, expected)
    assert statistics["route_event_loss"] == pytest.approx(event.detach().item())
    assert statistics["route_event_optimized_loss"] == pytest.approx(0.75 * event.detach().item())
    assert statistics["route_event_applied_samples"] == statistics["route_credit_samples"] > 0
    current_gradients = gradient_map(weighted, learner.online)
    expected_gradients = gradient_map(expected, learner.online)
    for name in current_gradients:
        torch.testing.assert_close(current_gradients[name], expected_gradients[name])

    original_qmix = replace(candidate.training.qmix, route_event_supervision_mode=credit.ROUTE_EVENT_ON)
    learner.online.agent.config = replace(candidate, training=replace(candidate.training, qmix=original_qmix))
    original, _ = credit.auxiliary_losses(*arguments)
    torch.testing.assert_close(original, expected + 0.25 * event)
    assert learner.updates == 0


def test_checkpoint_contract_records_weight_for_both_structures(candidate):
    trainer = QMIXTrainer(candidate)
    payload = trainer.payload("periodic")
    assert payload["steps"] == payload["update_count"] == 0
    assert payload["route_event_supervision_mode"] == credit.ROUTE_EVENT_WEIGHTED
    assert payload["implementation_contract"]["credit"]["route_event_q_coefficient"] == 0.75
    validate_checkpoint_contract(payload)
    payload["implementation_contract"]["credit"]["route_event_q_coefficient"] = 1.0
    with pytest.raises(ValueError, match="credit"):
        validate_checkpoint_contract(payload)
