from copy import deepcopy
import json

import pytest

from src.config import load_run_config
from src.evaluation import cfc_qmix_complexity as screen


PLAN = screen.ROOT / "experiments/complexity/cfc-qmix/frozen-screen-v1.json"
FIXED = screen.ROOT / "experiments/ablations/d-main-to-route/d-main-to-route-fixed-seed42-40k.json"


@pytest.mark.parametrize("condition", screen.CONDITIONS)
def test_target_changes_only_registered_fields(condition):
    plan = screen.load_plan(PLAN)
    source = load_run_config(FIXED)
    target = screen.target_config(source, condition, screen.SCREEN_SEEDS)
    original_contract = screen.environment_contract(source)
    target_contract = screen.environment_contract(target)
    original_env = original_contract.pop("environment")
    target_env = target_contract.pop("environment")
    assert target_contract == original_contract
    assert {field for field in original_env if original_env[field] != target_env[field]} == set(
        plan["conditions"][condition]
    )
    assert target.mode == "evaluation"
    assert not target.training.formal_rl_enabled
    assert not target.evaluation.update_network


def test_rejects_unapproved_condition_parameter(tmp_path):
    plan = screen.load_plan(PLAN)
    plan["conditions"]["W"]["uav_count"] = 6
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="approved 4-UAV matrix"):
        screen.load_plan(path)


def sample(model, seed, complete=5, generated=10, energy=1.5, latency=0.2):
    return {
        "condition": "B", "model": model, "evaluation_seed": seed,
        "external_trace_sha256": "external", "arrival_trace_sha256": "arrival",
        "environment_contract_sha256": "contract",
        "metrics": {
            "generated": generated, "completed": complete, "expired": generated - complete,
            "truncated": 0, "total_energy_j": energy, "tx_energy_j": energy / 2,
            "cpu_energy_j": energy / 2, "completed_task_e2e_delay_s": latency,
        },
    }


@pytest.mark.parametrize("field", ("external_trace_sha256", "arrival_trace_sha256",
                                   "environment_contract_sha256"))
def test_rejects_unpaired_scenes(field):
    rows = [sample(model, 101) for model in screen.MODEL_MODES]
    _, pairs = screen.validate_pairing(rows, ("B",), (101,))
    assert pairs[0]["models"] == 3
    changed = deepcopy(rows)
    changed[0][field] = "mismatch"
    with pytest.raises(ValueError, match="Unpaired external traces"):
        screen.validate_pairing(changed, ("B",), (101,))


def test_summarizes_pooled_metrics_and_zero_completions():
    rows = [sample("D", 101), sample("D", 102, complete=1, generated=2, energy=0.3, latency=0.8)]
    result = screen.summarize(rows)
    assert result["completion_ratio"] == result["expiration_ratio"] == 0.5
    assert result["completed_task_weighted_e2e_delay_s"] == pytest.approx(0.3)
    assert result["energy_per_completed_task_j"] == pytest.approx(0.3)
    assert screen.summarize([sample("D", 103, complete=0, latency=None)])[
        "energy_per_completed_task_j"
    ] is None
