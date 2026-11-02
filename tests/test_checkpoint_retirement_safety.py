"""Safety checks for the narrowed, explicitly authorized model retention."""
from pathlib import Path

import pytest

from src.maintenance.repository_housekeeping import digest
from src.maintenance.retire_completed_checkpoints import delete_verified, is_retirable


@pytest.mark.parametrize('name,step,expected', [
    ('step_004000.pt',4000,True), ('step_032000.pt',32000,True),
    ('step_036000.pt',36000,False), ('step_040000.pt',40000,False),
    ('final.pt',8000,False), ('final.pt',40000,False),
    ('step_004000.pt',8000,False), ('step_000000.pt',0,False),
])
def test_required_lineage_and_latest_models_never_retired(name, step, expected):
    assert is_retirable('logs/ablations/example/checkpoints/'+name,step) is expected


def test_outside_experiment_scope_refused():
    assert not is_retirable('metadata/reference/checkpoints/step_004000.pt',4000)
    assert not is_retirable('logs/C/seed42/checkpoints/step_004000.pt',4000)


def test_changed_checkpoint_remains(tmp_path):
    rel='logs/ablations/example/checkpoints/step_004000.pt'
    p=tmp_path/rel;p.parent.mkdir(parents=True);p.write_bytes(b'original')
    s=p.stat();e={'path':rel,'size':s.st_size,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,
                'training_step':4000,'sha256':digest(p)}
    p.write_bytes(b'changed!')
    with pytest.raises(ValueError):delete_verified(tmp_path,e,[])
    assert p.exists()


def test_only_explicit_verified_periodic_file_is_removed(tmp_path):
    rel='logs/ablations/example/checkpoints/step_004000.pt'
    p=tmp_path/rel;p.parent.mkdir(parents=True);p.write_bytes(b'old checkpoint')
    kept=p.with_name('final.pt');kept.write_bytes(b'completed final')
    s=p.stat();e={'path':rel,'size':s.st_size,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,
                'training_step':4000,'sha256':digest(p)}
    delete_verified(tmp_path,e,[kept.relative_to(tmp_path).as_posix()])
    assert not p.exists() and kept.read_bytes()==b'completed final'
