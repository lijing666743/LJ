"""Actual short frozen neutrality and passive-record corruption checks."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.evaluation.qmix_event_telemetry import EventEvaluationTelemetry, validate_event_telemetry
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.models.qmix_continuation import state_digest
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "experiments/strong-baselines/configs/c-feature-credit-qmix-engineering.json"
METHOD = "c_feature_credit_qmix"


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class NoopTelemetry:
    """Control arm that observes nothing and never touches the environment."""
    def __init__(self, *args, **kwargs):
        pass

    def before_step(self, **kwargs):
        pass

    def observe_step(self, **kwargs):
        pass

    def to_record(self, **kwargs):
        return {"control": "no_observation"}


def engineering_config(root, backbone, event="event_q_off_v1"):
    return load_run_config(PROFILE, cli_overrides={
        "training.mappo.training_device": "cpu",
        "training.qmix.c_feature_backbone_mode": backbone,
        "training.qmix.route_event_supervision_mode": event,
        "training.qmix.max_training_episodes": 1,
        "training.qmix.max_training_environment_steps": 32,
        "training.qmix.checkpoint_interval_steps": 32,
        "evaluation.evaluation_seeds": [1042],
        "output.logs_dir": str(root / "logs"),
        "output.plots_dir": str(root / "plots"),
        "output.dashboard_logs_dir": str(root / "dashboard"),
    })


@pytest.fixture(scope="module", params=("dual_private_v1", "shared_single_v1"))
def actual_frozen_pair(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("event_neutral_" + request.param.split("_")[0])
    config = engineering_config(root, request.param)
    trainer = QMIXTrainer(config)
    trainer.train()
    assert trainer.steps == 32 and trainer.learner.updates > 0
    assert trainer.learner.optimizer.state_dict()["state"]
    # A 32-step engineering budget is below the original 256-step pair window.
    assert trainer.credit_collection_state["pair_count"] == 0
    checkpoint = root / "actual_final.pt"
    checkpoint.write_bytes(checkpoint_bytes(trainer.payload("final")))
    training_digest = state_digest(trainer.payload("final"))
    evaluation = replace(config, mode="evaluation", launch_profile=None,
                         training=replace(config.training, formal_rl_enabled=False))
    with patch("torch.optim.Adam", side_effect=AssertionError("frozen evaluation constructed Adam")):
        runner = QMIXEvaluationRunner(evaluation, checkpoint)
    before_agent = state_digest(runner.agent.state_dict())
    before_rng = torch.random.get_rng_state().clone()
    captured = []
    original_actions = runner.agent.actions

    def record_actions(batch, hidden, contracts, **kwargs):
        output = original_actions(batch, hidden, contracts, **kwargs)
        captured.append({"route": output.credit_values["route"][0, 0].detach().clone(),
                         "indices": output.indices["route"][0, 0].detach().clone(),
                         "masks": tuple(mask.route_mask.tolist() for mask in contracts[0][0])})
        return output

    with patch("torch.Tensor.backward", side_effect=AssertionError("frozen backward")), \
         patch("torch.autograd.backward", side_effect=AssertionError("frozen backward")), \
         patch("torch.autograd.grad", side_effect=AssertionError("frozen gradients")), \
         patch("src.evaluation.qmix_event_telemetry.EventEvaluationTelemetry", NoopTelemetry):
        control = runner.episode(METHOD, 1042)
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert before_agent == state_digest(runner.agent.state_dict())
    runner._event_telemetry_records = []
    with patch("torch.Tensor.backward", side_effect=AssertionError("frozen backward")), \
         patch("torch.autograd.backward", side_effect=AssertionError("frozen backward")), \
         patch("torch.autograd.grad", side_effect=AssertionError("frozen gradients")), \
         patch.object(runner.agent, "actions", side_effect=record_actions):
        observed = runner.episode(METHOD, 1042)
    assert len(captured) == config.environment.episode_horizon
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert before_agent == state_digest(runner.agent.state_dict())
    assert training_digest == state_digest(trainer.payload("final"))
    assert control == observed
    record = copy.deepcopy(runner._event_telemetry_records[-1])
    evidence = {"status": "PASS", "scope": "short_engineering_frozen_telemetry_neutrality_only",
        "backbone_mode": request.param, "training_steps": trainer.steps,
        "training_updates": trainer.learner.updates, "evaluation_horizon": config.environment.episode_horizon,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "control_action_sha256": control.action_trace_sha256,
        "observed_action_sha256": observed.action_trace_sha256,
        "control_external_sha256": control.external_trace_sha256,
        "observed_external_sha256": observed.external_trace_sha256,
        "control_hidden_sha256": list(control.hidden_trace_sha256),
        "observed_hidden_sha256": list(observed.hidden_trace_sha256),
        "before_agent_digest": before_agent, "after_agent_digest": state_digest(runner.agent.state_dict()),
        "before_rng_digest": state_digest(before_rng), "after_rng_digest": state_digest(torch.random.get_rng_state()),
        "before_training_digest": training_digest, "after_training_digest": state_digest(trainer.payload("final")),
        "metrics": dict(observed.metrics), "network_updates_during_evaluation": 0,
        "Adam_backward_autograd_forbidden": True,
        "boundary": "32-step engineering only; not a 605-task development comparison"}
    (root / "neutrality.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (root / "observed_telemetry.jsonl").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (root / "episode.jsonl").write_text(json.dumps(observed.artifact_record(runner.run_id), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return config, runner, control, observed, record, captured


def test_real_passive_collection_preserves_actions_hidden_external_metrics_and_RNG(actual_frozen_pair):
    config, runner, control, observed, record, _ = actual_frozen_pair
    assert control == observed
    assert control.action_trace == observed.action_trace
    assert control.hidden_trace_sha256 == observed.hidden_trace_sha256
    assert control.external_trace == observed.external_trace
    assert control.metrics == observed.metrics
    assert len(control.hidden_trace_sha256) == config.environment.episode_horizon + 1
    report = validate_event_telemetry([record], [observed.artifact_record(runner.run_id)])
    assert report["status"] == "PASS" and report["network_updates"] == 0


def test_saved_Route_Q_masks_and_task_links_are_from_the_actual_forward(actual_frozen_pair):
    config, _, _, observed, record, captured = actual_frozen_pair
    assert record["generated"] > 0 and record["route_decisions"]
    tasks = {task["task_id"]: task for task in record["tasks"]}
    assert len(tasks) == len(record["tasks"])
    for decision in record["route_decisions"]:
        slot, source = decision["slot"], decision["source_uav"]
        original = captured[slot]
        assert 0 <= source < config.environment.uav_count
        assert decision["legal_mask"] == original["masks"][source]
        torch.testing.assert_close(torch.tensor(decision["route_q"]), original["route"][source], rtol=0, atol=0)
        assert decision["chosen_index"] == int(original["indices"][source])
        assert decision["legal_mask"][decision["chosen_index"]]
        assert decision["chosen_q"] == decision["route_q"][decision["chosen_index"]]
        assert decision["route"] == observed.action_trace[slot][source]["route"]
        assert decision["score_semantics"] == "raw_Q_not_probability"
        assert tasks[decision["task_id"]]["source_uav"] == source
        assert tasks[decision["task_id"]]["generation_slot"] <= slot
    assert record["action_trace_sha256"] == observed.action_trace_sha256
    assert record["external_trace_sha256"] == observed.external_trace_sha256
    assert record["hidden_trace_sha256"] == list(observed.hidden_trace_sha256)


def test_real_service_energy_has_one_CPU_debit_and_one_link_debit(actual_frozen_pair):
    config, _, _, observed, record, _ = actual_frozen_pair
    cpu = record["cpu_slots"]
    assert len(cpu) == config.environment.episode_horizon * config.environment.uav_count
    assert len({(row["slot"], row["uav_id"]) for row in cpu}) == len(cpu)
    links = {}
    for row in record["tx_slots"]:
        key = row["slot"], row["uav_id"]
        assert key not in links or links[key] == row["tx_energy_j"]
        links[key] = row["tx_energy_j"]
    assert math.fsum(row["cpu_energy_j"] for row in cpu) == pytest.approx(observed.metrics["cpu_energy_j"], abs=1e-12)
    assert math.fsum(links.values()) == pytest.approx(observed.metrics["tx_energy_j"], abs=1e-12)
    assert record["cpu_energy_j"] + record["tx_energy_j"] == pytest.approx(observed.metrics["total_energy_j"], abs=1e-9)


@pytest.mark.parametrize("tamper", ["run", "method", "scene", "slots", "updates", "outcome",
                                    "action_hash", "external_hash", "hidden_hash", "route_task",
                                    "route_source", "route_mask", "route_q", "duplicate_task"])
def test_validator_rejects_actual_record_identity_and_linkage_corruption(actual_frozen_pair, tamper):
    _, runner, _, episode, record, _ = actual_frozen_pair
    row = copy.deepcopy(record)
    if tamper == "run":
        row["evaluation_run_id"] += "wrong"
    elif tamper == "method":
        row["method_id"] = "heuristic"
    elif tamper == "scene":
        row["evaluation_seed"] += 1
    elif tamper == "slots":
        row["slots"] -= 1
    elif tamper == "updates":
        row["network_updates"] = 1
    elif tamper == "outcome":
        row["tasks"][0]["final_status"] = "NOT_TERMINAL"
    elif tamper in {"action_hash", "external_hash"}:
        row["action_trace_sha256" if tamper == "action_hash" else "external_trace_sha256"] = "0" * 64
    elif tamper == "hidden_hash":
        row["hidden_trace_sha256"][0] = "0" * 64
    elif tamper == "route_task":
        row["route_decisions"][0]["task_id"] = -999
    elif tamper == "route_source":
        row["route_decisions"][0]["source_uav"] = (row["route_decisions"][0]["source_uav"] + 1) % 4
    elif tamper == "route_mask":
        route = row["route_decisions"][0]
        route["legal_mask"][route["chosen_index"]] = False
    elif tamper == "route_q":
        row["route_decisions"][0]["chosen_q"] += 0.1
    else:
        assert len(row["tasks"]) > 1
        row["tasks"] = list(row["tasks"])
        row["tasks"][1] = copy.deepcopy(row["tasks"][0])
    with pytest.raises(ValueError):
        validate_event_telemetry([row], [episode.artifact_record(runner.run_id)])


def test_validator_rejects_missing_and_duplicate_learned_scene_coverage(actual_frozen_pair):
    _, runner, _, episode, record, _ = actual_frozen_pair
    artifact = episode.artifact_record(runner.run_id)
    for records in ([], [record, copy.deepcopy(record)]):
        with pytest.raises(ValueError, match="coverage"):
            validate_event_telemetry(records, [artifact])


def test_link_serving_multiple_tasks_is_not_charged_multiple_times(tmp_path):
    config = engineering_config(tmp_path, "dual_private_v1")
    collector = EventEvaluationTelemetry(config, method_id=METHOD, evaluation_seed=1042)
    # Isolated ledger unit fixture: two service rows share one physical debit.
    collector.last_metrics = {"generated_task_count": 0, "completed_task_count": 0,
                              "total_active_energy_j": 3.0}
    collector.slot_count = 1
    collector.service.cpu_slots = [{"slot": 0, "uav_id": 0, "cpu_energy_j": 1.0}]
    collector.service.tx_slots = [{"slot": 0, "uav_id": 0, "task_id": task,
                                  "tx_energy_j": 2.0} for task in (1, 2)]
    record = collector.to_record()
    assert record["cpu_energy_j"] == 1.0 and record["tx_energy_j"] == 2.0
    collector.service.tx_slots[1]["tx_energy_j"] = 2.1
    with pytest.raises(ValueError, match="inconsistent repeated link debit"):
        collector.to_record()


def test_original_event_on_path_never_constructs_the_new_collector(tmp_path):
    config = engineering_config(tmp_path, "dual_private_v1", "event_q_on_v1")
    trainer = QMIXTrainer(config)
    trainer.train()
    checkpoint = tmp_path / "actual_on_final.pt"
    checkpoint.write_bytes(checkpoint_bytes(trainer.payload("final")))
    evaluation = replace(config, mode="evaluation", launch_profile=None,
                         training=replace(config.training, formal_rl_enabled=False))
    with patch("src.evaluation.qmix_event_telemetry.EventEvaluationTelemetry",
               side_effect=AssertionError("default-on unexpectedly used new telemetry")), \
         patch("torch.optim.Adam", side_effect=AssertionError("frozen Adam construction")), \
         patch("torch.Tensor.backward", side_effect=AssertionError("frozen backward")):
        runner = QMIXEvaluationRunner(evaluation, checkpoint)
        episode = runner.episode(METHOD, 1042)
    assert episode.episode_horizon == 32
    assert not hasattr(runner, "_event_telemetry_records")
    assert "telemetry" not in runner.artifact_paths()

