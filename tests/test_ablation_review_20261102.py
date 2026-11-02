"""Read-only metric pooling and evidence-boundary tests; explicit unit fixtures."""
import copy

import pytest

from src.analysis.ablation_review_20261102 import pool, pair_difference, check_scenes, publish_bytes


def record(seed=1, done=2, generated=5, energy=1., delay=.2):
    return {"evaluation_seed": seed, "external_trace_sha256": "explicit-test-exogenous", "episode_horizon": 500,
        "method_id": "c_feature_credit_qmix", "metrics": {"generated": generated, "completed": done,
        "expired": generated-done, "truncated": 0, "total_energy_j": energy, "cpu_energy_j": energy, "tx_energy_j": 0.,
        "completed_task_e2e_delay_s": delay}}


def test_pool_uses_total_energy_and_completion_weighted_delay():
    result = pool([record(done=3,energy=9.,delay=.4),record(2,done=1,energy=1.,delay=2.)])
    assert result['energy_per_completed_task_j']==2.5
    assert result['completed_task_weighted_e2e_delay_s']==pytest.approx(.8)
    assert result['completion_ratio']==.4


def test_zero_completions_remain_undefined():
    result=pool([record(done=0,delay=None)])
    assert result['energy_per_completed_task_j'] is None and result['completed_task_weighted_e2e_delay_s'] is None


def test_task_conservation_rejected():
    row=record();row['metrics']['generated']+=1
    with pytest.raises(ValueError,match='conservation'):pool([row])


def test_scene_count_not_training_seed_repetition():
    left=[record(i,done=3) for i in range(20)];right=[record(i,done=2) for i in range(20)]
    result,diffs=pair_difference(left,right)
    assert result['completed_difference']==20 and result['scene_wins']==20
    assert result['completion_percentage_points']==20
    assert len(diffs)==20  # Scenes are retained, never relabelled as training seeds.


@pytest.mark.parametrize('field,value',[('external_trace_sha256','different'),('evaluation_seed',4)])
def test_equal_counts_do_not_replace_exogenous_pairing(field,value):
    left,right=record(),record();right[field]=value
    with pytest.raises(ValueError,match='identity'):pair_difference([left],[right])


def test_different_generation_denominator_rejected_in_pair():
    with pytest.raises(ValueError,match='identity'):pair_difference([record()],[record(generated=6)])


def test_missing_or_engineering_horizon_cannot_enter_full_curve():
    with pytest.raises(ValueError,match='coverage'):check_scenes([record()],scenes=[1,2])
    row=record();row['episode_horizon']=32
    with pytest.raises(ValueError,match='horizon'):check_scenes([row],scenes=[1])


def test_existing_different_derived_artifact_is_preserved(tmp_path):
    path=tmp_path/'explicit_test_fixture.txt';publish_bytes(path,b'old')
    publish_bytes(path,b'old')
    with pytest.raises(FileExistsError):publish_bytes(path,b'new')
    assert path.read_bytes()==b'old'


def test_historical_code_uses_verified_archive_not_current_code(tmp_path,monkeypatch):
    import hashlib,json
    from src.analysis import ablation_review_20261102 as review
    monkeypatch.setattr(review,'ROOT',tmp_path)
    source=tmp_path/'src/config.py';source.parent.mkdir();source.write_bytes(b'explicit current test code')
    archive=tmp_path/'metadata/reference/frozen_runtime/unit_fixture';(archive/'src').mkdir(parents=True)
    (archive/'src/config.py').write_bytes(b'explicit old test code')
    expected=hashlib.sha256(b'explicit old test code').hexdigest()
    (archive/'manifest.json').write_text(json.dumps({'files':{'src/config.py':expected}}))
    inputs=review.Inputs();review.reconcile_historical_inputs(inputs,{'src/config.py':expected})
    binding=inputs.historical_code_bindings[0]
    assert binding['historical_sha256']==expected and binding['current_source_reproduction_claimed'] is False
    assert inputs.hashes['src/config.py']!=expected


@pytest.mark.parametrize('filename',['episodes.jsonl','config.json'])
def test_changed_historical_data_or_config_is_never_rebound(tmp_path,monkeypatch,filename):
    from src.analysis import ablation_review_20261102 as review
    monkeypatch.setattr(review,'ROOT',tmp_path)
    (tmp_path/filename).write_text('explicit changed unit fixture')
    with pytest.raises(ValueError,match='scientific data/config/receipt changed'):
        review.reconcile_historical_inputs(review.Inputs(),{filename:'explicit-old-digest'})
