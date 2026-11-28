"""Inventory an optional checkpoint retirement; never delete or load models."""
from collections import defaultdict
import json
from pathlib import Path
import re

from src.maintenance.repository_housekeeping import AUDIT_REL, checked_path, digest, write_json


def collect_claims(node, claims, receipt):
    if isinstance(node, dict):
        for path_key, hash_key in [('source_checkpoint', 'source_checkpoint_sha256'),
                                   ('checkpoint_path', 'checkpoint_sha256'), ('path', 'sha256')]:
            path, sha = node.get(path_key), node.get(hash_key)
            if isinstance(path, str) and path.endswith('.pt') and isinstance(sha, str) and len(sha) == 64:
                normalized = path.replace('\\', '/').lower()
                claims[normalized].add((sha, receipt))
        for value in node.values():
            collect_claims(value, claims, receipt)
    elif isinstance(node, list):
        for value in node:
            collect_claims(value, claims, receipt)


def audit(root):
    directory = root / AUDIT_REL
    proposal = json.loads((directory / 'checkpoint_retention_proposal.json').read_text(encoding='utf-8'))
    original = json.loads((directory / 'inventory_before.json').read_text(encoding='utf-8'))
    claims = defaultdict(set)
    for entry in original:
        relative = entry['path']
        if not relative.startswith('metadata/audits/') or not relative.endswith('.json'):
            continue
        try:
            data = json.loads(checked_path(root, relative).read_text(encoding='utf-8-sig'))
        except (ValueError, UnicodeError):
            continue
        if isinstance(data, dict) and data.get('status') == 'PASS':
            collect_claims(data, claims, relative)
    for experiment in proposal['experiments']:
        experiment['retained_checkpoint_validation'] = []
        for entry in experiment['keep']:
            path = checked_path(root, entry['path'])
            actual = digest(path)
            matches = sorted([receipt for expected, receipt in claims[str(root / entry['path']).replace('\\', '/').lower()] if expected == actual])
            experiment['retained_checkpoint_validation'].append({
                'path': entry['path'], 'sha256': actual,
                'status': 'PASS' if matches else 'NO_MATCHING_PASS_RECEIPT',
                'matching_pass_receipts': matches})
        experiment['status'] = 'REVIEWABLE_NOT_AUTHORIZED_FOR_DELETION' if all(
            x['status'] == 'PASS' for x in experiment['retained_checkpoint_validation']) else 'REQUIRES_MORE_EVIDENCE'
        print(experiment['experiment'], experiment['status'], flush=True)
    proposal['status'] = 'PROPOSAL_NOT_APPLIED'
    proposal['note'] = 'Saved checkpoint bytes/receipts only; no model deserialization, evaluation or training. User retention choice pending.'
    write_json(directory / 'checkpoint_retention_proposal.json', proposal)
    return proposal


if __name__ == '__main__':
    audit(Path('D:/My_project_li'))
