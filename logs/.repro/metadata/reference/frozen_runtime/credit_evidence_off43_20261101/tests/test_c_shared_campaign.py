"""Production budget/source guards and preserved scientific configuration."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from src.config import load_run_config
from src.training.c_shared_campaign import (
    ROOT, check_preflight, finite_tensors, validate_campaign_config, workspace_path,
)

PROFILE = ROOT / 'experiments/ablations/c-shared-backbone/configs/c-shared-seed42-40k.json'


def test_production_profile_only_changes_backbone_and_isolated_outputs():
    old = json.loads((ROOT / 'experiments/task-allocation/configs/c-seed42-40k-resume.json').read_text(encoding='utf-8'))
    new = json.loads(PROFILE.read_text(encoding='utf-8'))
    assert new['training']['mappo'].pop('c_feature_backbone_mode') == 'shared_single_v1'
    new['output'] = old['output']
    assert new == old
    validate_campaign_config(load_run_config(PROFILE))


@pytest.mark.parametrize('field,value', [('max_training_environment_steps',48000),('max_training_episodes',96),('training_device','cpu')])
def test_unauthorized_budget_or_device_is_rejected(field,value):
    cfg=load_run_config(PROFILE)
    cfg=replace(cfg,training=replace(cfg.training,mappo=replace(cfg.training.mappo,**{field:value})))
    with pytest.raises(ValueError,match='authorized'):
        validate_campaign_config(cfg)


def test_extra_seed_and_nonisolated_outputs_are_rejected():
    cfg=load_run_config(PROFILE)
    with pytest.raises(ValueError,match='authorized'):
        validate_campaign_config(replace(cfg,seed=43))
    with pytest.raises(ValueError,match='isolated'):
        validate_campaign_config(replace(cfg,output=replace(cfg.output,logs_dir='logs/C/original')))


def test_failed_engineering_gate_never_launches_a_child(tmp_path):
    cfg=load_run_config(PROFILE)
    (tmp_path/'01_preflight.json').write_text(json.dumps({'status':'FAIL'}),encoding='utf-8')
    with patch('subprocess.Popen',side_effect=AssertionError('training must not start')):
        with pytest.raises(ValueError,match='preflight'):
            check_preflight(cfg,PROFILE,tmp_path)


def test_protected_or_external_paths_and_nonfinite_state_rejected():
    for path in (ROOT/'.agents/forbidden',ROOT/'knowledge/forbidden',ROOT.parent/'outside'):
        with pytest.raises(ValueError,match='workspace'):
            workspace_path(path)
    with pytest.raises(ValueError,match='nonfinite'):
        finite_tensors({'actor':torch.tensor([float('nan')])})
    assert finite_tensors({'actor':torch.ones(2)}) == 1


def test_all_thirty_existing_profiles_keep_original_hashes_and_bytes():
    frozen=ROOT/'metadata/reference/frozen_runtime/d_shared40k_20261024'
    manifest=json.loads((frozen/'manifest.json').read_text(encoding='utf-8'))
    profiles=[name for name in manifest['files'] if name.startswith('experiments/') and name.endswith('.json')]
    assert len(profiles)==30
    for name in profiles:
        assert (ROOT/name).read_bytes()==(frozen/name).read_bytes()
    script='import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from src.config import load_run_config; names=json.loads(sys.argv[2]); print(json.dumps({n:load_run_config(n).config_hash for n in names}))'
    old=subprocess.run([sys.executable,'-B','-X','utf8','-c',script,str(frozen),json.dumps(profiles)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=60)
    assert old.returncode==0,old.stderr
    assert {n:load_run_config(ROOT/n).config_hash for n in profiles}==json.loads(old.stdout)


@pytest.mark.parametrize('status',['completed','failed'])
def test_duplicate_entry_preserves_prior_state_and_never_starts_training(tmp_path,status):
    from src.training.c_shared_campaign import run_campaign
    state=tmp_path/'run_state.json'
    state.write_text(json.dumps({'status':status,'phase':status}),encoding='utf-8')
    original=state.read_bytes()
    with patch('src.training.c_shared_campaign.check_preflight',return_value={}), \
         patch('src.evaluation.c_shared_progress.load_reference',return_value={'points':{str(i):{} for i in range(4000,40001,4000)}}), \
         patch('src.training.c_shared_campaign.run_logged',side_effect=AssertionError('duplicate training')):
        with pytest.raises(ValueError,match='already started'):
            run_campaign(PROFILE,tmp_path)
    assert state.read_bytes()==original
    assert not (tmp_path/'campaign.lock').exists()


def test_mixed_training_records_validate_by_type_and_jsonl_matches(tmp_path):
    import csv
    from src.training.c_shared_campaign import validate_training_csv
    rows=[]
    for episode in range(2):
        rows.append({'record_type':'episode','episode_index':episode})
    for epoch in range(4):
        rows.append({'record_type':'ppo_epoch','update_index':0,'ppo_epoch_index':epoch,
                     'loss':.5,'actor_loss':.2,'critic_loss':.3})
    rows.append({'record_type':'route_sample'})
    keys=('record_type','episode_index','update_index','ppo_epoch_index','loss','actor_loss','critic_loss')
    normalized=[{key:row.get(key) for key in keys} for row in rows]
    csv_path=tmp_path/'test_metrics.csv';raw_path=tmp_path/'test_metrics.jsonl'
    with csv_path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(normalized)
    raw_path.write_text(''.join(json.dumps(row)+'\n' for row in normalized),encoding='utf-8')
    proof=validate_training_csv(csv_path,episodes=2,updates=1,update_epochs=4,raw_path=raw_path)
    assert proof=={'total_rows':7,'episode_rows':2,'ppo_epoch_rows':4,'json_csv_exact':True}
    raw_path.write_text(raw_path.read_text(encoding='utf-8').splitlines()[0]+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='row count'):
        validate_training_csv(csv_path,episodes=2,updates=1,update_epochs=4,raw_path=raw_path)
