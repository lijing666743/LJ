"""Actual independent OFF43 regression, CPU/CUDA restore and final pipeline gates."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from ..training.credit_evidence_off43 import (AUDIT, ROOT, PROFILE, PROFILES, SNAPSHOT,
    verify_predecessor, verify_old_scientific_sources, validate_config, write_comparison, check_preflight)
from ..training.credit_evidence_protocol import make_job, WORKER, read_verified_result
from ..training.credit_evidence_validation import validate_training
from ..training.d_lr_campaign import read_json,publish,digest,source_fingerprints,parse_resume_check,CampaignState,utc_now
from .credit_evidence_preflight import logged

OUT = ROOT / "logs/engineering/credit_evidence_off43_20261101"


def main():
    from ..config import load_run_config
    import torch
    torch.set_num_threads(1)
    initial=read_json(AUDIT/'run_state.json')
    if initial.get('development_training_started') or initial.get('campaign_started') or (AUDIT/'campaign.lock').exists():
        raise ValueError('OFF43 production already started; no engineering rerun')
    verify_predecessor()
    validate_config(load_run_config(PROFILE))
    scientific=verify_old_scientific_sources()
    out=OUT/'attempt_01'
    index=1
    while out.exists():
        index+=1;out=OUT/f'attempt_{index:02d}'
    out.mkdir(parents=True)
    state=CampaignState(AUDIT/'run_state.json')
    state.update(status='implementing',phase='engineering_regression',engineering_started_at_utc=utc_now(),engineering_attempt=str(out))
    state.start()
    evidence=[AUDIT/'00_source_freeze.json',AUDIT/'predecessor_completion_evidence.json']
    try:
        names=('test_credit_evidence_off43','test_credit_evidence_off43_registration','test_credit_evidence',
            'test_credit_evidence_validation_roundoff','test_credit_evidence_completion_recovery',
            'test_environment_gate0','test_shared_responsibility','test_shared_uniform_credit',
            'test_shared_uniform_credit_campaign','test_c_feature_shared_backbone','test_d_lr_optimizer','test_d_event_credit')
        logged(['-m','pytest',*[f'tests/{name}.py' for name in names],'-q','--basetemp',str(out/'tmp'),
            '--junitxml',str(out/'tests.xml')],out/'regression.log')
        cases=list(ET.parse(out/'tests.xml').getroot().iter('testcase'))
        if not cases or any(c.find(tag) is not None for c in cases for tag in ('failure','error','skipped')):
            raise ValueError('OFF43 regression not all actual PASS')
        evidence.extend([out/'tests.xml',out/'regression.log'])
        print(f'Actual OFF43 regression PASS: {len(cases)} test cases',flush=True)
        state.update(phase='engineering_old_scientific_parity',engineering_tests_passed=len(cases))
        parity=ROOT/'src/diagnostics/credit_evidence_off43_parity.py'
        for arm in ('responsibility','uniform','off'):
            for runtime in ('frozen','current','validate'):
                logged([parity,runtime,arm],out/f'parity-{arm}-{runtime}.log')
            evidence.append(OUT/'parity'/arm/'validation.json')
            print(f'Actual frozen/current complete scientific-state parity PASS: {arm}',flush=True)
        groups={}
        state.update(phase='engineering_CPU_CUDA_complete_restore')
        for device in ('cpu','cuda'):
            first_path,second_path=(PROFILES/f'engineering-{device}-{n}.json' for n in (256,512))
            first_config,second_config=load_run_config(first_path),load_run_config(second_path)
            if any(Path(p).exists() for p in first_config.artifact_paths().values()):
                raise FileExistsError('Engineering artifacts already exist; inspect before continuing')
            text=logged(['main.py','--config',first_path],out/f'{device}-256.log')
            if 'status=completed' not in text:raise ValueError('Actual engineering training completion missing')
            first=validate_training(first_config,256)
            directory=out/device
            publish(directory/'01_actual256.json',first)
            args=['main.py','--config',second_path,'--resume-from',first['source_checkpoint'],'--extend-training-budget']
            text=logged([*args,'--check-resume'],out/f'{device}-restore-check.log')
            restored=parse_resume_check(text,source_steps=256,source_updates=first['optimizer_updates'],target_steps=512)
            publish(directory/'02_restore.json',restored)
            text=logged(args,out/f'{device}-512.log')
            if 'status=completed' not in text:raise ValueError('Actual engineering extension missing')
            second=validate_training(second_config,512,previous=first,restore_verification=restored)
            data=torch.load(second['source_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
            if (data['credit_collection_state']['pair_count']<=0
                    or not any(r['responsibility_loss']>0 and r['responsibility_label_samples']>0 for r in data['updates'])
                    or any(not any(r[k]>0 for r in data['updates']) for k in ('tx_pair_samples','route_credit_samples','task_value_samples'))):
                raise ValueError('OFF43 engineering did not exercise retained real responsibility/Route/value/TX targets')
            del data
            if digest(first['source_checkpoint'])!=first['source_checkpoint_sha256']:
                raise ValueError('Engineering ancestor checkpoint changed')
            publish(directory/'03_actual512.json',second)
            for mode in ('responsibility_td_on_v1','uniform_td_on_v1'):
                wrong=read_json(second_path)
                wrong['training']['qmix']['responsibility_td_supervision_mode']=mode
                for key,prefix in (('logs_dir','logs'),('plots_dir','plots'),('dashboard_logs_dir','dashboard_logs')):
                    wrong['output'][key]=f'{prefix}/engineering/credit_evidence_off43_20261101/rejected/{device}/{mode}'
                wrong_path=PROFILES/f'negative-{device}-{mode}.json'
                publish(wrong_path,wrong)
                text=logged(['main.py','--config',wrong_path,'--resume-from',first['source_checkpoint'],
                    '--extend-training-budget','--check-resume'],out/f'{device}-reject-{mode}.log',expected_success=False)
                if 'cannot change scientific settings' not in text.lower():raise ValueError('Cross-mode rejection lacks identity reason')
                publish(directory/f'rejected-{mode}.json',{'status':'PASS','log':str(out/f'{device}-reject-{mode}.log')})
                evidence.extend([directory/f'rejected-{mode}.json',wrong_path])
            job_path=AUDIT/f'engineering_jobs/{device}.json'
            job=make_job('engineering-off43-'+device,second['source_checkpoint'],second['source_checkpoint_sha256'],
                         SNAPSHOT,[1042],ROOT/f'logs/engineering/credit_evidence_off43_20261101/frozen/{device}',horizon=32,steps=512)
            job['job_path']=str(job_path);publish(job_path,job)
            logged([WORKER,'--job',job_path],out/f'{device}-frozen.log')
            records,receipt=read_verified_result(job)
            if receipt['actual_executed_episodes']!=1:raise ValueError('Engineering frozen coverage differs')
            publish(directory/'04_frozen.json',receipt)
            # Same cache reader used by final reporting: explicitly disallow model loading.
            from unittest.mock import patch
            with patch('torch.load',side_effect=AssertionError('Cache must not load models')):
                cached,cached_receipt=read_verified_result(job)
            if cached!=records or cached_receipt!=receipt:raise ValueError('Engineering saved-result cache differs')
            groups[job['label']]=records
            evidence.extend([directory/name for name in ('01_actual256.json','02_restore.json','03_actual512.json','04_frozen.json')])
            evidence.extend([job_path,Path(job['output'])/'validation.json',Path(job['output'])/'manifest.json',Path(job['output'])/'episodes.jsonl'])
            print(f'Actual OFF43 {device}256->512 complete restore, two mode rejections, frozen updates0 and cache PASS',flush=True)
        comparison=write_comparison(groups,[1042],out/'comparison',ROOT/'dashboard_logs/engineering/credit_evidence_off43_20261101/pipeline.csv',horizon=32)
        evidence.extend([out/'comparison/04_comparison.json',Path(comparison['csv'])])
        scientific=verify_old_scientific_sources()
        proof={'schema':'off43_preflight.v1','status':'PASS','distinct_tests':len(cases),
            'source_sha256':source_fingerprints(),'authorization_sha256':digest(AUDIT/'authorization.json'),
            'protocol_sha256':digest(AUDIT/'protocol.json'),'config_sha256':digest(PROFILE),
            'config_hash':load_run_config(PROFILE).config_hash,'snapshot_manifest_sha256':digest(SNAPSHOT/'manifest.json'),
            'evidence_sha256':{str(p):digest(p) for p in evidence},**scientific,
            'engineering_actual_steps':'Three frozen/current64-step parity pairs + CPU/CUDA256->512; separate from40000 production',
            'gates':['Gate0','seed43_shared_exact_preclip_gradient_subtraction_and_retained_objectives','old_config_identity',
                     'three_actual_frozen_current_state_parities','CPU_CUDA_nonempty_complete_restore',
                     'four_cross_mode_rejections','actual_raw_targets_and_zero_optimized_metrics',
                     'strict_frozen_imports_updates0','actual_comparison_and_model_free_cache'],
            'production_started':False,'engineering_results_are_not_2373_task_performance':True}
        publish(AUDIT/'01_preflight.json',proof)
        check_preflight()
        state.update(status='ready',phase='all_engineering_passed_not_started',engineering='PASS')
        print(json.dumps({'status':'PASS','tests':len(cases),'production_started':False}),flush=True)
    except BaseException as exc:
        state.update(status='engineering_failed',phase='engineering_failed',error=str(exc))
        raise
    finally:
        state.close()


if __name__=='__main__':
    main()
