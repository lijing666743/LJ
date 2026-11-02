"""File safety tests run exclusively on synthetic temporary data."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from src.maintenance.repository_housekeeping import (
    AUDIT_REL, apply, atomic_link, checked_path, delete_reason, digest,
    immutable_candidate, inventory, native, plan, verify,
)


def make(root, relative, content=b'checkpoint-test' * 400):
    path = native(root / relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.mark.parametrize('relative', ['../outside', '.agents/skill.md', 'knowledge/paper.txt',
                                    '.git/objects/x', '.', 'logs/../knowledge/x'])
def test_refuse_unsafe_target(tmp_path, relative):
    with pytest.raises(ValueError):
        checked_path(tmp_path, relative)


def test_inventory_does_not_descend_protected_directories(tmp_path):
    make(tmp_path, '.agents/private.txt')
    make(tmp_path, 'knowledge/paper.txt')
    make(tmp_path, 'logs/good.pt')
    assert [r['path'] for r in inventory(tmp_path)] == ['logs/good.pt']


def test_different_bytes_and_live_source_refused(tmp_path):
    a = make(tmp_path, 'logs/a.pt')
    b = make(tmp_path, 'logs/b.pt', b'different')
    with pytest.raises(ValueError):
        atomic_link(tmp_path, 'logs/a.pt', 'logs/b.pt', digest(a))
    assert b.read_bytes() == b'different'
    make(tmp_path, 'src/current.py', a.read_bytes())
    with pytest.raises(ValueError):
        atomic_link(tmp_path, 'logs/a.pt', 'src/current.py', digest(a))


def test_identical_content_retains_both_paths(tmp_path):
    a = make(tmp_path, 'logs/a.pt')
    b = make(tmp_path, 'logs/b.pt')
    sha = digest(a)
    assert atomic_link(tmp_path, 'logs/a.pt', 'logs/b.pt', sha)
    assert os.path.samefile(a, b)
    assert digest(b) == sha
    assert not atomic_link(tmp_path, 'logs/a.pt', 'logs/b.pt', sha)


def test_replace_failure_leaves_original_file(tmp_path, monkeypatch):
    a = make(tmp_path, 'logs/a.pt')
    b = make(tmp_path, 'logs/b.pt')
    def fail(*args):
        raise OSError('simulated locked destination')
    monkeypatch.setattr(os, 'replace', fail)
    with pytest.raises(OSError):
        atomic_link(tmp_path, 'logs/a.pt', 'logs/b.pt', digest(a))
    assert a.exists() and b.exists() and not os.path.samefile(a, b)
    assert list(b.parent.glob('*.housekeeping-*')) == []


def test_policy_preserves_real_scientific_material():
    for rel in ['logs/C/seed42/checkpoints/final.pt',
                'metadata/audits/proposal_revision_20261015/validation.json',
                'src/reporting/build_proposal_document.py',
                'plots/proposal_20261026/final/figure.png',
                'plots/task_routing_flow_grayscale_20261029/diagram.vsdx']:
        assert delete_reason(rel) is None
    assert not immutable_candidate('src/env/config.py')
    assert not immutable_candidate('experiments/credit_evidence/off.json')
    assert not immutable_candidate('metadata/audits/run_state.json')
    assert immutable_candidate('metadata/reference/frozen_runtime/old/src/config.py')


def test_plan_apply_verify_with_distinct_checkpoints(tmp_path):
    a = make(tmp_path, 'logs/a/final.pt')
    make(tmp_path, 'logs/b/final.pt')
    unique = make(tmp_path, 'logs/a/step_004000.pt', b'unique-checkpoint')
    ppt = make(tmp_path, 'docs/presentations/old.pptx', b'presentation')
    make(tmp_path, 'src/__pycache__/old.pyc', b'cache')
    live = make(tmp_path, 'src/live.py', a.read_bytes())
    protected = make(tmp_path, '.agents/private.txt', b'protected')
    before = live.stat()
    manifest = plan(tmp_path)
    assert len(manifest['hardlink_groups']) == 1
    apply(tmp_path)
    result = verify(tmp_path)
    assert result['status'] == 'PASS'
    assert not ppt.exists()
    assert unique.read_bytes() == b'unique-checkpoint'
    assert protected.read_bytes() == b'protected'
    assert live.stat().st_ino == before.st_ino
    assert not os.path.samefile(a, live)
    with pytest.raises(ValueError):
        apply(tmp_path)


def test_deletion_detects_changes_after_plan(tmp_path):
    ppt = make(tmp_path, 'docs/presentations/a.pptx', b'original')
    plan(tmp_path)
    ppt.write_bytes(b'new edit')
    with pytest.raises(ValueError):
        apply(tmp_path)
    assert ppt.read_bytes() == b'new edit'


def test_symlink_refused_if_supported(tmp_path):
    make(tmp_path, 'real/file.pt')
    try:
        (tmp_path / 'alias').symlink_to(tmp_path / 'real', target_is_directory=True)
    except OSError:
        pytest.skip('Windows symlink privilege unavailable')
    with pytest.raises(ValueError):
        checked_path(tmp_path, 'alias/file.pt')


def test_long_paths(tmp_path):
    relative = 'logs/' + '/'.join(['part0123456789'] * 20) + '/end.pt'
    path = make(tmp_path, relative, b'long path')
    assert digest(checked_path(tmp_path, relative)) == hashlib.sha256(b'long path').hexdigest()
    assert relative in [r['path'] for r in inventory(tmp_path)]
