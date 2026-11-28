"""Responsibility-only treatment gradients, identities and frozen observer neutrality."""
import copy
from dataclasses import replace
from unittest.mock import patch
import pytest
import torch
from src.config import ConfigError, _construct_run_config
from src.models.c_feature_qmix_credit import auxiliary_losses, credit_contract, CREDIT_CONTRACT
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, validate_checkpoint_contract
from src.models.qmix_continuation import state_digest, validate_budget_extension
from src.models.qmix_replay import QMIXLearner, optimizer_parameter_groups
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.evaluation.qmix_responsibility_telemetry import validate_responsibility_telemetry
from tests.test_d_event_credit import config, single_thread, synthetic_case, independent_components, gradient_map
from tests.test_qmix_event_telemetry import NoopTelemetry

ON, OFF = "responsibility_td_on_v1", "responsibility_td_off_v1"
def changed(c, mode=OFF, **kwargs):
    return replace(c, training=replace(c.training, qmix=replace(c.training.qmix, responsibility_td_supervision_mode=mode, **kwargs)))

def test_identity_and_roundtrip(config):
    assert "responsibility_td_supervision_mode" not in config.resolved_dict()["training"]["qmix"]
    assert changed(config, ON).config_hash == config.config_hash
    off=changed(config); off.validate()
    assert off.config_hash != config.config_hash
    assert _construct_run_config({k:v for k,v in off.snapshot_dict().items() if k!="_metadata"}).config_hash==off.config_hash
    assert credit_contract()==CREDIT_CONTRACT
    assert credit_contract(responsibility_mode=OFF)["responsibility_td_coefficient"]==0
    assert credit_contract(responsibility_mode=OFF)["tx_pair_gap_coefficient"]==.5
    assert credit_contract(responsibility_mode=OFF)["route_event_q_coefficient"]==1

@pytest.mark.parametrize("mode", ["", "off", False, 0, None])
def test_invalid_mode_rejected(config, mode):
    with pytest.raises(ConfigError,match="responsibility_td_supervision_mode"):
        changed(config, mode).validate()

@pytest.mark.parametrize("kwargs", [{"c_feature_optimizer_mode":"route_encoder_base_v1"}, {"route_event_supervision_mode":"event_q_off_v1"}, {"tx_pair_supervision_mode":"paired_q_off_v1"}])
def test_combined_intervention_rejected(config, kwargs):
    with pytest.raises(ConfigError): changed(config, **kwargs).validate()

def test_weights_rng_Adam_and_shadow_settings_preserved(config):
    rng=torch.random.get_rng_state().clone()
    on,off=QMIXLearner(config),QMIXLearner(changed(config))
    assert torch.equal(rng,torch.random.get_rng_state())
    assert state_digest(on.online.state_dict())==state_digest(off.online.state_dict())
    assert state_digest(on.target.state_dict())==state_digest(off.target.state_dict())
    assert optimizer_parameter_groups(on)==optimizer_parameter_groups(off)
    assert on.config.training.mappo==off.config.training.mappo

def test_only_responsibility_gradient_removed_and_other_targets_learn(config):
    learner,out,seq,replay,role_target=synthetic_case(changed(config))
    role,event,value,pair=independent_components(learner.online,learner.target,out,seq,replay,role_target)
    actual,stats=auxiliary_losses(learner.online,learner.target,seq,out,replay,.99,role_target,"cpu")
    team_prediction=learner.online.mixer(out.utilities,seq.state)
    team=.5*(team_prediction-team_prediction.detach()-.45).square().mean()
    torch.testing.assert_close(actual,event+.5*value+.5*pair,rtol=0,atol=0)
    original=gradient_map(team+role+event+.5*value+.5*pair,learner.online)
    applied=gradient_map(team+actual,learner.online)
    removed=gradient_map(role,learner.online)
    for name in applied:
        torch.testing.assert_close(applied[name],original[name]-removed[name],rtol=3e-4,atol=2e-5)
    assert any(x.count_nonzero()>0 for x in removed.values())
    assert stats["responsibility_loss"]==pytest.approx(float(role.detach())) and stats["responsibility_loss"]>0
    assert stats["tx_pair_loss"]==pytest.approx(float(pair.detach())) and stats["tx_pair_loss"]>0
    assert stats["responsibility_optimized_loss"]==stats["responsibility_applied_samples"]==stats["responsibility_supervision_coefficient"]==0
    assert stats["route_credit_samples"]==stats["task_value_samples"]==4 and stats["tx_pair_samples"]==1
    for loss in (team,event,value,pair):
        assert any(x.count_nonzero()>0 for x in gradient_map(loss,learner.online).values())
    assert all(p.grad is None for p in learner.target.parameters())

def test_cross_mode_restore_and_evaluation_rejected(config,tmp_path):
    off=changed(config); trainer=QMIXTrainer(off); payload=trainer.payload("periodic")
    validate_checkpoint_contract(payload)
    bad=copy.deepcopy(payload);bad["responsibility_td_supervision_mode"]=ON
    with pytest.raises(ValueError,match="responsibility TD"):validate_checkpoint_contract(bad)
    with pytest.raises(ValueError):validate_budget_extension(off,config)
    path=tmp_path/"unit_initial.pt";path.write_bytes(checkpoint_bytes(payload))
    with pytest.raises(ValueError):QMIXEvaluationRunner(replace(config,mode="evaluation"),path)

def test_actual_passive_responsibility_telemetry_is_neutral_and_identity_checked(config,tmp_path):
    off=changed(config)
    off=replace(off,training=replace(off.training,qmix=replace(off.training.qmix,max_training_environment_steps=32,max_training_episodes=1,checkpoint_interval_steps=32)))
    trainer=QMIXTrainer(off);trainer.train()
    path=tmp_path/"actual32.pt";path.write_bytes(checkpoint_bytes(trainer.payload("final")))
    runner=QMIXEvaluationRunner(replace(off,mode="evaluation"),path)
    before=state_digest(runner.agent.state_dict());rng=torch.random.get_rng_state().clone()
    with patch("src.evaluation.qmix_responsibility_telemetry.ResponsibilityEvaluationTelemetry",NoopTelemetry):
        control=runner.episode(off.method_id,1042)
    observed=runner.episode(off.method_id,1042)
    assert control==observed
    assert state_digest(runner.agent.state_dict())==before
    assert torch.equal(rng,torch.random.get_rng_state())
    row=runner._responsibility_telemetry_records[-1]
    raw=[observed.artifact_record(runner.run_id)]
    assert validate_responsibility_telemetry([row],raw)["episodes"]==1
    for field,new in [("responsibility_td_supervision_mode",ON),("route_event_supervision_mode","event_q_off_v1"),("tx_pair_supervision_mode","paired_q_off_v1"),("network_updates",1),("action_trace_sha256","bad")]:
        bad=copy.deepcopy(row);bad[field]=new
        with pytest.raises(ValueError):validate_responsibility_telemetry([bad],raw)
