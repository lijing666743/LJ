"""Shared responsibility-only gradients and final-only orchestration contracts."""
import copy
from dataclasses import replace
import json
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.training import shared_responsibility_campaign as campaign
from src.evaluation.shared_responsibility_final import four_cell_contrast
from tests.test_d_event_credit import config, single_thread
from tests import test_d_responsibility_credit as checks


@pytest.fixture
def shared(config):
    return replace(config, training=replace(config.training, qmix=replace(config.training.qmix,
        c_feature_backbone_mode="shared_single_v1")))


def test_shared_identity_default_and_roundtrip(shared):
    checks.test_identity_and_roundtrip(shared)


def test_shared_initial_weights_rng_and_Adam_partition(shared):
    checks.test_weights_rng_Adam_and_shadow_settings_preserved(shared)


def test_shared_exact_loss_preclip_gradient_and_retained_objectives(shared):
    checks.test_only_responsibility_gradient_removed_and_other_targets_learn(shared)


def test_shared_wrong_mode_restore_and_evaluation_rejected(shared, tmp_path):
    checks.test_cross_mode_restore_and_evaluation_rejected(shared, tmp_path)


def test_shared_actual_passive_telemetry_is_neutral(shared, tmp_path):
    checks.test_actual_passive_responsibility_telemetry_is_neutral_and_identity_checked(shared, tmp_path)


def test_original_shared_profile_diff_is_exactly_one_loss_and_outputs():
    config = load_run_config(campaign.PROFILE)
    campaign.validate_config(config)
    assert campaign.expected_updates(config, 40000) == 1249
    assert config.training.qmix.checkpoint_interval_steps == 4000


@pytest.mark.parametrize("field,value", [("max_training_environment_steps",48000),
    ("c_feature_backbone_mode","dual_private_v1"), ("responsibility_td_supervision_mode","responsibility_td_on_v1"),
    ("route_event_supervision_mode","event_q_off_v1"), ("tx_pair_supervision_mode","paired_q_off_v1")])
def test_science_and_budget_changes_rejected(field, value):
    config = load_run_config(campaign.PROFILE)
    config = replace(config, training=replace(config.training,qmix=replace(config.training.qmix,**{field:value})))
    with pytest.raises(ValueError):
        campaign.validate_config(config)


def test_four_cell_interaction_not_absolute_superiority():
    # Explicit synthetic unit fixture, never saved as an experimental result.
    rows = [{"variant": label, "generated": 605, "completed": n, "completion_ratio": n/605,
             "total_energy_j": 1., "energy_per_completed_task_j": 1./n,
             "completed_task_weighted_e2e_delay_s": .4}
            for label,n in [("D",425),("D−Responsibility",422),("D-Shared",430),("Shared−Responsibility",430)]]
    contrast = four_cell_contrast(rows)["metrics"]["completed"]
    assert contrast["dual_benefit_minus_shared_benefit"] == 3
    assert rows[0]["completed"] < rows[2]["completed"]
    with pytest.raises(ValueError):
        four_cell_contrast(rows[:-1])


@pytest.mark.parametrize("status", ["running", "failed", "completed"])
def test_no_automatic_production_restart(tmp_path, status):
    (tmp_path / "run_state.json").write_text(json.dumps({"status":status,"development_training_started":True}),encoding="utf-8")
    with patch.object(campaign,"check_preflight"), patch.object(campaign,"run_logged",side_effect=AssertionError("duplicate")):
        with pytest.raises(ValueError,match="already started"):
            campaign.run_campaign(campaign.PROFILE,tmp_path)


def test_only_one_training_call_then_final_evaluation(tmp_path):
    original = load_run_config(campaign.PROFILE)
    config = replace(original, output=replace(original.output, logs_dir=str(tmp_path/"logs"),
        plots_dir=str(tmp_path/"plots"),dashboard_logs_dir=str(tmp_path/"dashboard")))
    (tmp_path/"run_state.json").write_text(json.dumps({"status":"ready","development_training_started":False}),encoding="utf-8")
    calls=[]
    def execute(args,log,state,**kwargs):
        calls.append(args)
        if args[0]=="main.py":
            assert "--resume-from" not in args
            return "status=completed"
        stage=tmp_path/campaign.ARM/"stage_040000"
        (stage/"03_evaluation_validation.json").write_text(json.dumps({"status":"PASS","network_updates":0,
            "training_calls":0,"total_records":20,"new_checkpoint_steps":[40000]}),encoding="utf-8")
        (stage/"04_comparison.json").write_text(json.dumps({"status":"PASS","comparison_csv":"explicit_mock_fixture.csv"}),encoding="utf-8")
        return "completed"
    with patch("src.config.load_run_config",return_value=config),patch.object(campaign,"check_preflight"), \
         patch.object(campaign,"run_logged",side_effect=execute), \
         patch.object(campaign,"validate_training_stage",return_value={"status":"PASS","optimizer_updates":1249}), \
         patch.object(campaign,"record_completed_docs"):
        campaign.run_campaign(campaign.PROFILE,tmp_path)
    assert len(calls)==2 and calls[0][0]=="main.py" and calls[1][1]=="src.evaluation.shared_responsibility_final"
    assert json.loads((tmp_path/"run_state.json").read_text())["status"]=="completed"


def test_failed_training_preserves_and_never_evaluates(tmp_path):
    config=load_run_config(campaign.PROFILE)
    config=replace(config,output=replace(config.output,logs_dir=str(tmp_path/"logs"),
        plots_dir=str(tmp_path/"plots"),dashboard_logs_dir=str(tmp_path/"dashboard")))
    (tmp_path/"run_state.json").write_text(json.dumps({"status":"ready","development_training_started":False}),encoding="utf-8")
    with patch("src.config.load_run_config",return_value=config),patch.object(campaign,"check_preflight"),patch.object(campaign,"run_logged",side_effect=RuntimeError("injected")) as run:
        with pytest.raises(RuntimeError,match="injected"):
            campaign.run_campaign(campaign.PROFILE,tmp_path)
    assert run.call_count==1
    assert json.loads((tmp_path/"run_state.json").read_text())["status"]=="failed"


def test_completion_macro_is_idempotent(tmp_path):
    config=load_run_config(campaign.PROFILE)
    path=tmp_path/"README.md"
    path.write_text("# Explicit test fixture\n\nOld macro.\n",encoding="utf-8")
    campaign.record_completed_docs(config,tmp_path,readme=path)
    before=path.read_bytes()
    campaign.record_completed_docs(config,tmp_path,readme=path)
    assert path.read_bytes()==before
    assert "最终单点20条" in path.read_text(encoding="utf-8")
