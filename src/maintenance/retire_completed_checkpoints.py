"""Retire explicitly approved periodic files, preserving every lineage final.

The continuation loader checks ancestor final files on disk. Those finals must
remain even when they are earlier than the retained 36k/40k checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil

from src.maintenance.repository_housekeeping import AUDIT_REL, checked_path, digest, write_json


def is_retirable(relative: str, step: int) -> bool:
    match = re.fullmatch(r'step_(\d+)\.pt', Path(relative).name)
    return bool(match and int(match[1]) == step and 0 < step < 36000
                and '/checkpoints/' in relative
                and relative.startswith(('logs/ablations/', 'logs/credit_evidence/',
                                         'logs/strong_baselines/development/')))


def delete_verified(root, entry, retained):
    if not is_retirable(entry['path'], entry['training_step']):
        raise ValueError('only approved earlier periodic checkpoints may be retired')
    path = checked_path(root, entry['path'])
    if any(os.path.samefile(path, checked_path(root, p)) for p in retained):
        raise ValueError('candidate aliases a retained checkpoint')
    info = path.stat()
    if (info.st_size != entry['size'] or info.st_ino != entry['inode']
            or info.st_mtime_ns != entry['mtime_ns'] or digest(path) != entry['sha256']):
        raise ValueError('checkpoint changed after planning')
    path.unlink()


def prepare(root):
    audit = root / AUDIT_REL
    destination = audit / 'checkpoint_retirement_plan.json'
    if destination.exists():
        raise ValueError('retirement plan already exists; inspect state')
    authorization = json.loads((audit / 'checkpoint_retirement_authorization.json').read_text(encoding='utf-8'))
    if authorization['status'] != 'AUTHORIZED':
        raise ValueError('explicit retention authorization required')
    proposal = json.loads((audit / 'checkpoint_retention_proposal.json').read_text(encoding='utf-8'))
    selected = [x for x in proposal['experiments'] if x['status'] == 'REVIEWABLE_NOT_AUTHORIZED_FOR_DELETION']
    if len(selected) != 13:
        raise ValueError('reviewed experiment set changed')
    targets, retained, required_ancestors = [], [], []
    for experiment in selected:
        for entry in experiment['keep']:
            proof = next(v for v in experiment['retained_checkpoint_validation'] if v['path'] == entry['path'])
            if proof['status'] != 'PASS':
                raise ValueError('retained model lacks matching receipt')
            retained.append({**entry, 'sha256': proof['sha256'], 'role': 'final40k_or_backup36k'})
        for entry in experiment['candidates']:
            if Path(entry['path']).name == 'final.pt':
                required_ancestors.append(entry['path'])
                retained.append({**entry, 'sha256': digest(checked_path(root, entry['path'])),
                                 'role': 'required_ancestor_final'})
                continue
            if not is_retirable(entry['path'], entry['training_step']):
                raise ValueError('candidate outside the narrowed policy')
            path = checked_path(root, entry['path'])
            info = path.stat()
            if info.st_size != entry['size'] or info.st_ino != entry['inode'] or info.st_mtime_ns != entry['mtime_ns']:
                raise ValueError('candidate identity changed')
            targets.append({**entry, 'sha256': digest(path),
                            'final_path': experiment['final_path']})
        print(experiment['experiment'], 'hashed', flush=True)
    if len(targets) != 72 or len(required_ancestors) != 32:
        raise ValueError('unexpected narrowed retirement count')
    result = {'status': 'PREPARED', 'root': str(root),
              'authorization_sha256': digest(audit / 'checkpoint_retirement_authorization.json'),
              'scope': 'Approved subset only: periodic earlier checkpoints; every ancestor final retained to preserve continuation provenance checks',
              'source_dependency': 'src/models/qmix_continuation.py: load_continuation_checkpoint verifies ancestor files before restore/extension',
              'targets': targets, 'retained': retained,
              'required_ancestor_final_paths': required_ancestors,
              'expected_retired_bytes': sum(x['size'] for x in targets),
              'drive_before': shutil.disk_usage(root)._asdict()}
    write_json(destination, result)
    print('prepared', len(targets), result['expected_retired_bytes'], flush=True)
    return result


def apply(root):
    audit = root / AUDIT_REL
    data = json.loads((audit / 'checkpoint_retirement_plan.json').read_text(encoding='utf-8'))
    if Path(data['root']).resolve() != root.resolve():
        raise ValueError('root mismatch')
    if digest(audit / 'checkpoint_retirement_authorization.json') != data['authorization_sha256']:
        raise ValueError('authorization changed')
    ledger_path = audit / 'checkpoint_retirement_operations.jsonl'
    if ledger_path.exists():
        raise ValueError('retirement already attempted; inspect ledger, never restart blindly')
    for entry in data['retained']:
        if digest(checked_path(root, entry['path'])) != entry['sha256']:
            raise ValueError('retained model changed')
    retained = [e['path'] for e in data['retained']]
    with ledger_path.open('x', encoding='utf-8') as log:
        for entry in data['targets']:
            log.write(json.dumps({'event': 'verified_target', **entry}, ensure_ascii=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
            delete_verified(root, entry, retained)
            log.write(json.dumps({'event': 'retired', 'path': entry['path']}, ensure_ascii=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
            print('retired', entry['path'], flush=True)
    write_json(audit / 'checkpoint_retirement_apply.json', {
        'status': 'COMPLETED', 'retired_files': len(data['targets']),
        'retired_logical_bytes': data['expected_retired_bytes'],
        'required_ancestor_finals_preserved': len(data['required_ancestor_final_paths']),
        'drive_after': shutil.disk_usage(root)._asdict()})


def verify(root):
    audit = root / AUDIT_REL
    data = json.loads((audit / 'checkpoint_retirement_plan.json').read_text(encoding='utf-8'))
    errors = []
    for entry in data['targets']:
        if checked_path(root, entry['path']).exists():
            errors.append([entry['path'], 'retired target still present'])
    for entry in data['retained']:
        if digest(checked_path(root, entry['path'])) != entry['sha256']:
            errors.append([entry['path'], 'retained hash mismatch'])
    result = {'status': 'PASS' if not errors else 'FAIL', 'errors': errors,
              'retired_files': len(data['targets']), 'retired_bytes': data['expected_retired_bytes'],
              'retained_models_sha_checked': len(data['retained']),
              'ancestor_finals_kept': len(data['required_ancestor_final_paths']),
              'drive_free_increase_bytes': shutil.disk_usage(root).free - data['drive_before']['free'],
              'scope': 'Bytes and saved provenance checks only; no model deserialization or experiment execution'}
    write_json(audit / 'checkpoint_retirement_verification.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'apply', 'verify'])
    a = p.parse_args()
    globals()[a.action](Path('D:/My_project_li'))
