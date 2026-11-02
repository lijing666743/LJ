"""Single-call, exclusive-state and no-retry uniform campaign tests."""
import json
from dataclasses import replace
from unittest.mock import patch
import pytest
from src.config import load_run_config
from src.training import shared_uniform_credit_campaign as campaign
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
    assert len(calls)==2 and calls[0][0]=="main.py" and calls[1][1]=="src.evaluation.shared_uniform_credit_final"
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
