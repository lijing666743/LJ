"""OFF43 intervention, retained gradients, zero metrics and one-call supervision."""
import copy
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from src.config import load_run_config
from src.training import credit_evidence_off43 as off
from src.training import credit_evidence_off43_campaign as campaign
from src.training.credit_evidence_validation import validate_history
from tests.test_d_event_credit import config, single_thread
from tests import test_d_responsibility_credit as checks


def test_registered_off43_single_intervention():
    c = load_run_config(off.PROFILE)
    off.validate_config(c)
    for change in ({"route_event_supervision_mode": "event_q_off_v1"},
                   {"tx_pair_supervision_mode": "paired_q_off_v1"},
                   {"max_training_environment_steps": 80000},
                   {"c_feature_backbone_mode": "dual_private_v1"}):
        bad = replace(c, training=replace(c.training, qmix=replace(c.training.qmix, **change)))
        with pytest.raises(ValueError):
            off.validate_config(bad)
    with pytest.raises(ValueError):
        off.validate_config(replace(c, seed=42))


def test_seed43_shared_exact_preclip_subtraction_retains_all_other_gradients(config):
    c = replace(config, seed=43, training=replace(config.training,
        qmix=replace(config.training.qmix, c_feature_backbone_mode="shared_single_v1")))
    checks.test_only_responsibility_gradient_removed_and_other_targets_learn(c)


def history_fixture():
    from src.env.randomness import derive_training_episode_seed
    from src.training.d_lr_campaign import expected_updates
    c = load_run_config(off.PROFILES / "parity-off.json")
    episodes = [{"episode": i, "epoch": i+1, "seed": 43, "environment_steps": (i+1)*16,
                 "environment_seed": derive_training_episode_seed(43, i),
                 "c_feature_backbone_mode": "shared_single_v1", "responsibility_td_supervision_mode": off.MODE}
                for i in range(4)]
    updates = [{"update": i+1, "environment_steps": min(64,8+4*i), "target_updated": False,
                "responsibility_loss": 0.4, "responsibility_label_samples": 32,
                "responsibility_optimized_loss": 0., "responsibility_supervision_coefficient": 0.,
                "responsibility_applied_samples": 0., "uniform_auxiliary_label_indicator": 0.}
               for i in range(expected_updates(c,64))]
    return c, {"episodes": episodes, "updates": updates}


def test_off_raw_targets_nonzero_and_optimized_metrics_zero():
    c, data = history_fixture()
    assert validate_history(data,c,64)["optimizer_updates"] == 15


@pytest.mark.parametrize("key,value", [("responsibility_optimized_loss",1e-15),
    ("responsibility_supervision_coefficient",1.),("responsibility_applied_samples",1),
    ("responsibility_label_samples",0),("responsibility_loss",-0.1),
    ("responsibility_loss",float("nan")),("uniform_auxiliary_label_indicator",1.)])
def test_off_false_zero_or_lost_targets_rejected(key,value):
    c,data=history_fixture();data['updates'][0][key]=value
    with pytest.raises(ValueError):
        validate_history(data,c,64)


@pytest.mark.parametrize("status",["failed","running","completed","implementing"])
def test_off_supervisor_never_restarts(tmp_path,status):
    (tmp_path/'run_state.json').write_text(json.dumps({'status':status,'development_training_started':True}),encoding='utf-8')
    with patch.object(campaign,'check_preflight'),patch.object(campaign,'run_logged',side_effect=AssertionError('duplicate')):
        with pytest.raises(ValueError,match='already started'):
            campaign.run_campaign(tmp_path)


def test_saved_five_model_cache_never_loads_models_or_simulates():
    with patch('torch.load',side_effect=AssertionError('old model loaded')), \
         patch('src.training.credit_evidence_campaign.run_job',side_effect=AssertionError('old simulation')):
        groups=off.read_old_groups()
    assert len(groups)==5 and sum(map(len,groups.values()))==100


def test_final_comparison_requires_six_models():
    with pytest.raises(ValueError,match='six'):
        off.write_final_comparison({'off43':[]})


def test_one_from_zero_training_call_and_only_final_frozen_job(tmp_path):
    c=load_run_config(off.PROFILE)
    c=replace(c,output=replace(c.output,logs_dir=str(tmp_path/'logs'),plots_dir=str(tmp_path/'plots'),dashboard_logs_dir=str(tmp_path/'csv')))
    (tmp_path/'run_state.json').write_text(json.dumps({'status':'ready','development_training_started':False}),encoding='utf-8')
    calls=[]
    def train(args,*unused,**kwargs):
        calls.append(args)
        assert args[0]=='main.py' and '--resume-from' not in args
        assert kwargs['progress_source']=='actual_off43_training_console'
        return 'status=completed'
    with patch.object(campaign,'check_preflight'),patch('src.config.load_run_config',return_value=c), \
         patch.object(campaign,'run_logged',side_effect=train), \
         patch.object(campaign,'validate_training',return_value={'source_checkpoint':str(tmp_path/'explicit_mock.pt'),'source_checkpoint_sha256':'test-fixture'}), \
         patch.object(campaign,'make_job',return_value={}),patch.object(campaign,'read_old_groups',return_value={}), \
         patch.object(campaign,'run_job',return_value=([],{'status':'PASS'})) as evaluate, \
         patch.object(campaign,'write_final_comparison',return_value={'csv':'explicit_mock_comparison.csv'}):
        campaign.run_campaign(tmp_path)
    assert len(calls)==1 and evaluate.call_count==1
    assert json.loads((tmp_path/'run_state.json').read_text())['factual_steps_total']==40000
