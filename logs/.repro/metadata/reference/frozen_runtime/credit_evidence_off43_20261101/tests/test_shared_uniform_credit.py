"""Uniform-target semantics and attribution controls; fixtures are not results."""
import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from src.config import ConfigError, _construct_run_config, load_run_config
from src.models.c_feature_qmix_credit import (auxiliary_agent_rewards, credit_return_targets,
    auxiliary_losses, credit_contract)
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes, validate_checkpoint_contract
from src.models.qmix_continuation import state_digest, validate_budget_extension
from src.models.qmix_replay import QMIXLearner, optimizer_parameter_groups
from src.evaluation.qmix_runner import QMIXEvaluationRunner
from src.evaluation.qmix_responsibility_telemetry import validate_responsibility_telemetry
from tests.test_d_event_credit import config, single_thread, synthetic_case, independent_components, gradient_map
from tests.test_qmix_event_telemetry import NoopTelemetry

MODE="uniform_td_on_v1"
def changed(c,mode=MODE,**kw):
    return replace(c,training=replace(c.training,qmix=replace(c.training.qmix,
        c_feature_backbone_mode="shared_single_v1",responsibility_td_supervision_mode=mode,**kw)))

def test_uniform_identity_contract_and_roundtrip(config):
    c=changed(config);c.validate()
    assert c.config_hash!=changed(config,"responsibility_td_on_v1").config_hash
    assert _construct_run_config({k:v for k,v in c.snapshot_dict().items() if k!="_metadata"}).config_hash==c.config_hash
    contract=credit_contract(responsibility_mode=MODE)
    assert contract["responsibility_td_coefficient"]==1.
    assert contract["responsibility_auxiliary_rewards"]=="original_team_reward_divided_by_agent_count"

@pytest.mark.parametrize("kw",[{"route_event_supervision_mode":"event_q_off_v1"},{"tx_pair_supervision_mode":"paired_q_off_v1"},{"c_feature_optimizer_mode":"route_encoder_base_v1"}])
def test_combined_treatment_rejected(config,kw):
    with pytest.raises(ConfigError):changed(config,**kw).validate()

def test_uniform_rejects_dual_structure(config):
    c=replace(config,training=replace(config.training,qmix=replace(config.training.qmix,responsibility_td_supervision_mode=MODE)))
    with pytest.raises(ConfigError):c.validate()

def test_uniform_labels_conserve_team_and_leave_original_records_unchanged():
    rows=[{"agent_reward":[4.,0.,0.,0.]},{"agent_reward":[0.,-2.,0.,0.]},{"agent_reward":[1.,2.,3.,0.]}]
    before=copy.deepcopy(rows);team=torch.tensor([[4.,-2.,6.]])
    labels=auxiliary_agent_rewards(rows,team,MODE)
    torch.testing.assert_close(labels,torch.tensor([[[1.]*4,[-.5]*4,[1.5]*4]]),rtol=0,atol=0)
    torch.testing.assert_close(labels.sum(-1),team,rtol=0,atol=0)
    assert rows==before

def test_original_on_and_off_labels_remain_lifecycle_values():
    rows=[{"agent_reward":[1.,2.,-1.,0.]}];team=torch.tensor([[2.]])
    for mode in ("responsibility_td_on_v1","responsibility_td_off_v1"):
        torch.testing.assert_close(auxiliary_agent_rewards(rows,team,mode),torch.tensor([[[1.,2.,-1.,0.]]]),rtol=0,atol=0)

def test_real_target_builder_matches_independent_TD_lambda_recursion(config):
    c=changed(config);online=SimpleNamespace(agent=SimpleNamespace(config=c))
    team=torch.tensor([[4.,-2.,6.]])
    boot=torch.tensor([[True,True,False]])
    role_next=torch.tensor([[[.2,.3,.4,.5],[.6,.7,.8,.9],[1.,1.1,1.2,1.3]]])
    rows=[{"slot":i,"agent_reward":r} for i,r in enumerate([[4.,0.,0.,0.],[0.,-2.,0.,0.],[1.,2.,3.,0.]])]
    seq=SimpleNamespace(length=3,episode=0,first_slot=0)
    context=SimpleNamespace(length=3,first_slot=0,reward=team,bootstrap=boot)
    replay=SimpleNamespace(future_sequences=lambda s:[seq],credit_records={0:rows})
    with patch("src.models.c_feature_qmix_credit.join_return_context",return_value=context),patch("src.models.c_feature_qmix_credit.next_components",return_value=(torch.zeros_like(team),role_next)):
        targets,stats=credit_return_targets(online,None,[seq],replay,"cpu",.99)
    expected=torch.empty(1,3,4);following=torch.zeros(4)
    for t in reversed(range(3)):
        following=team[0,t]/4+(.99*(.05*role_next[0,t]+.95*following) if boot[0,t] else 0.)
        expected[0,t]=following
    torch.testing.assert_close(targets[0][1],expected,rtol=1e-6,atol=1e-6)
    assert not targets[0][1].requires_grad and stats["uniform_vs_lifecycle_immediate_reward_l1"]>0

def test_same_initial_weights_Adam_RNG_and_environment(config):
    on=changed(config,"responsibility_td_on_v1");uniform=changed(config)
    rng=torch.random.get_rng_state().clone();a,b=QMIXLearner(on),QMIXLearner(uniform)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert state_digest(a.online.state_dict())==state_digest(b.online.state_dict())
    assert optimizer_parameter_groups(a)==optimizer_parameter_groups(b)
    assert on.environment==uniform.environment and on.reward==uniform.reward

def test_exact_single_target_gradient_replacement_and_other_objectives_preserved(config):
    learner,out,seq,replay,old_target=synthetic_case(changed(config))
    new_target=old_target.new_full(old_target.shape,.75)
    old,event,value,pair=independent_components(learner.online,learner.target,out,seq,replay,old_target)
    role=.5*(out.utilities-new_target).square().mean()
    actual,stats=auxiliary_losses(learner.online,learner.target,seq,out,replay,.99,new_target,"cpu")
    prediction=learner.online.mixer(out.utilities,seq.state)
    team=.5*(prediction-prediction.detach()-.45).square().mean()
    torch.testing.assert_close(actual,role+event+.5*value+.5*pair,rtol=0,atol=0)
    before=gradient_map(team+old+event+.5*value+.5*pair,learner.online)
    after=gradient_map(team+actual,learner.online)
    removed,added=gradient_map(old,learner.online),gradient_map(role,learner.online)
    for name in before:torch.testing.assert_close(after[name],before[name]-removed[name]+added[name],rtol=3e-4,atol=2e-5)
    assert stats["responsibility_supervision_coefficient"]==1 and stats["responsibility_applied_samples"]==new_target.numel()
    assert stats["route_credit_samples"]==stats["task_value_samples"]==4 and stats["tx_pair_samples"]==1
    for loss in (team,event,value,pair):assert any(g.count_nonzero()>0 for g in gradient_map(loss,learner.online).values())

@pytest.mark.parametrize("mode",["responsibility_td_on_v1","responsibility_td_off_v1"])
def test_cross_mode_restore_and_evaluation_rejected(config,tmp_path,mode):
    uniform=changed(config);other=changed(config,mode)
    data=QMIXTrainer(uniform).payload("periodic");validate_checkpoint_contract(data)
    bad=copy.deepcopy(data);bad["responsibility_td_supervision_mode"]=mode
    with pytest.raises(ValueError):validate_checkpoint_contract(bad)
    with pytest.raises(ValueError):validate_budget_extension(uniform,other)
    path=tmp_path/"initial_uniform.pt";path.write_bytes(checkpoint_bytes(data))
    with pytest.raises(ValueError):QMIXEvaluationRunner(replace(other,mode="evaluation"),path)

def test_actual_passive_uniform_telemetry_neutral_and_identity_checked(config,tmp_path):
    c=changed(config);c=replace(c,training=replace(c.training,qmix=replace(c.training.qmix,max_training_environment_steps=32,max_training_episodes=1,checkpoint_interval_steps=32)))
    trainer=QMIXTrainer(c);trainer.train();path=tmp_path/"actual32.pt";path.write_bytes(checkpoint_bytes(trainer.payload("final")))
    runner=QMIXEvaluationRunner(replace(c,mode="evaluation"),path)
    before=state_digest(runner.agent.state_dict());rng=torch.random.get_rng_state().clone()
    with patch("src.evaluation.qmix_responsibility_telemetry.ResponsibilityEvaluationTelemetry",NoopTelemetry):control=runner.episode(c.method_id,1042)
    observed=runner.episode(c.method_id,1042)
    assert control==observed and state_digest(runner.agent.state_dict())==before
    assert torch.equal(rng,torch.random.get_rng_state())
    row=runner._responsibility_telemetry_records[-1]
    assert row["responsibility_td_supervision_mode"]==MODE
    assert validate_responsibility_telemetry([row],[observed.artifact_record(runner.run_id)])["episodes"]==1
    bad=copy.deepcopy(row);bad["responsibility_td_supervision_mode"]="responsibility_td_off_v1"
    with pytest.raises(ValueError):validate_responsibility_telemetry([bad],[observed.artifact_record(runner.run_id)])

def test_production_budget_and_single_intervention_profile():
    from src.training.shared_uniform_credit_campaign import PROFILE,validate_config
    validate_config(load_run_config(PROFILE))

def test_training_receipt_handles_weighted_short_chunk_roundoff_and_rejects_wrong_clock(config):
    from src.training.shared_uniform_credit_validation import validate_history
    from src.env.randomness import derive_training_episode_seed
    c=changed(config);h=c.environment.episode_horizon
    data={"episodes":[{"episode":0,"epoch":1,"seed":42,"environment_steps":h,
        "environment_seed":derive_training_episode_seed(42,0),"c_feature_backbone_mode":"shared_single_v1",
        "responsibility_td_supervision_mode":MODE}],"updates":[{"update":1,"environment_steps":h,
        "target_updated":False,"responsibility_supervision_coefficient":1.+2e-16,
        "uniform_auxiliary_label_indicator":1.+2e-16,"responsibility_applied_samples":16,
        "responsibility_label_samples":16,"responsibility_optimized_loss":.3,"responsibility_loss":.3}]}
    with patch("src.training.shared_uniform_credit_validation.expected_updates",return_value=1):
        assert validate_history(data,c,h)["uniform_labels_and_coefficient_verified"]
        data["updates"][0]["environment_steps"]=h+1
        with pytest.raises(ValueError,match="clock"):validate_history(data,c,h)
