"""Audited file-only housekeeping; never execute or deserialize experiments.

Hard links are for immutable, completed artifacts only. Editing a linked alias
in place edits every alias. Live sources/configurations are never candidates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import uuid


PROTECTED = {'.agents', 'knowledge', '.git', '.codex', '.aws'}
AUDIT_REL = 'metadata/cleanup/20261102_repository_cleanup'
DELETE_TREES = (
    'docs/presentations', 'sections/presentations',
    'plots/proposal_revision_20261028',
    'plots/editable_background_slide_20261028',
    'plots/proposal_visual_revision_20261028',
    'logs/editable_background_slide_20261028',
    'logs/presentation_revision_20261028',
    'logs/proposal_visual_revision_20261028',
    'tests/presentation_revision_20261028',
)
DELETE_FILES = (
    'plots/proposal_revision_20261028_source_slide01.png',
    'src/artifact_tools/finalize_proposal.mjs',
    'src/artifact_tools/proposal_diagrams.mjs',
    'src/artifact_tools/proposal_original_style.py',
    'src/artifact_tools/proposal_revision.py',
    'src/build_editable_background_slide_20261028.mjs',
    'src/editable_background_icons_20261028.mjs',
    'src/reflow_proposal_presentation_20261028.mjs',
    'src/revise_proposal_presentation_20261028.mjs',
    'tests/test_proposal_revision_artifacts.py',
)


def native(path: Path) -> Path:
    """Support existing Windows paths longer than MAX_PATH."""
    text = str(path.absolute())
    return Path('\\\\?\\' + text) if os.name == 'nt' and not text.startswith('\\\\?\\') else path


def checked_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    candidate = root / relative
    lexical = candidate.absolute()
    try:
        parts = lexical.relative_to(root).parts
    except ValueError as exc:
        raise ValueError('outside workspace') from exc
    if not parts or any(p.lower() in PROTECTED for p in parts) or '..' in parts:
        raise ValueError('root, traversal, or protected directory')
    current = root
    for part in parts:
        current /= part
        try:
            info = native(current).lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('symlink or reparse point')
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('outside workspace')
    return native(candidate)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def inventory(root: Path) -> list[dict]:
    records = []
    base = native(root)
    for directory, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d.lower() not in PROTECTED)
        if Path(directory).relative_to(base).as_posix() == 'logs':
            dirs[:] = [d for d in dirs if d != 'maintenance']
        for directory_name in list(dirs):
            info = (Path(directory) / directory_name).lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                dirs.remove(directory_name)
        for name in sorted(files):
            path = Path(directory) / name
            rel = path.relative_to(base).as_posix()
            if rel.startswith(AUDIT_REL + '/'):
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                continue
            records.append({'path': rel, 'size': info.st_size,
                            'mtime_ns': info.st_mtime_ns, 'device': info.st_dev,
                            'inode': info.st_ino, 'links': info.st_nlink})
    return records


def delete_reason(relative: str) -> str | None:
    if relative in DELETE_FILES or any(relative == p or relative.startswith(p + '/') for p in DELETE_TREES):
        return 'explicitly retired presentation and its exclusive authoring/preview/test assets'
    parts = Path(relative).parts
    if '__pycache__' in parts or '.pytest_cache' in parts:
        return 'regenerable Python/pytest cache'
    return None


def immutable_candidate(relative: str) -> bool:
    if delete_reason(relative):
        return False
    if relative.startswith('metadata/reference/frozen_runtime/'):
        return True
    if relative.startswith(('logs/', 'dashboard_logs/', 'plots/')):
        if relative.startswith(('logs/maintenance/', 'logs/analysis/ablation_review_20261102/')):
            return False
        return Path(relative).suffix.lower() in {
            '.pt', '.jsonl', '.csv', '.yaml', '.json', '.png', '.svg', '.pdf'}
    return False


def plan(root: Path) -> dict:
    audit = root / AUDIT_REL
    before = inventory(root)
    write_json(audit / 'inventory_before.json', before)
    cache = {}

    def hashed(record):
        key = record['device'], record['inode']
        if key not in cache:
            cache[key] = digest(checked_path(root, record['path']))
        return cache[key]

    deletions = []
    for record in before:
        reason = delete_reason(record['path'])
        if reason:
            deletions.append({**record, 'sha256': hashed(record), 'reason': reason})
    by_size = defaultdict(list)
    for record in before:
        if record['size'] >= 4096 and immutable_candidate(record['path']):
            by_size[record['size']].append(record)
    groups = []
    for size, records in sorted(by_size.items(), reverse=True):
        if len({(r['device'], r['inode']) for r in records}) < 2:
            continue
        by_hash = defaultdict(list)
        for record in records:
            by_hash[hashed(record)].append(record)
        for sha, matches in by_hash.items():
            if len({(r['device'], r['inode']) for r in matches}) < 2:
                continue
            matches.sort(key=lambda r: (-r['links'], len(r['path']), r['path']))
            groups.append({'sha256': sha, 'size': size,
                           'canonical': matches[0]['path'], 'files': matches})
    result = {'schema': 'repository_housekeeping.v1', 'root': str(root.resolve()),
              'protected': sorted(PROTECTED), 'drive_before': shutil.disk_usage(root)._asdict(),
              'deletions': deletions, 'hardlink_groups': groups,
              'policy': 'explicit presentation retirement and caches; SHA256 plus byte comparison; immutable artifact aliases only; no experiment execution'}
    write_json(audit / 'plan.json', result)
    return result


def atomic_link(root: Path, canonical: str, alias: str, expected_sha: str) -> bool:
    source = checked_path(root, canonical)
    destination = checked_path(root, alias)
    if not immutable_candidate(canonical) or not immutable_candidate(alias):
        raise ValueError('mutable path rejected')
    if os.path.samefile(source, destination):
        return False
    if source.stat().st_dev != destination.stat().st_dev:
        raise ValueError('hard links require the same volume')
    if digest(source) != expected_sha or digest(destination) != expected_sha:
        raise ValueError('changed or different content')
    with source.open('rb') as left, destination.open('rb') as right:
        while True:
            a, b = left.read(4 * 1024 * 1024), right.read(4 * 1024 * 1024)
            if a != b:
                raise ValueError('byte mismatch')
            if not a:
                break
    temp = destination.with_name(destination.name + '.housekeeping-' + uuid.uuid4().hex)
    try:
        os.link(source, temp)
        if not os.path.samefile(source, temp):
            raise RuntimeError('temporary link verification failed')
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()
    if not os.path.samefile(source, destination) or digest(destination) != expected_sha:
        raise RuntimeError('hard link verification failed')
    return True


def apply(root: Path) -> dict:
    audit = root / AUDIT_REL
    result = json.loads((audit / 'plan.json').read_text(encoding='utf-8'))
    if root.resolve() != Path(result['root']).resolve():
        raise ValueError('plan root mismatch')
    ledger_path = audit / 'operations.jsonl'
    if ledger_path.exists():
        raise ValueError('operation ledger exists; inspect it before any further action')
    counts = {'deleted_files': 0, 'linked_aliases': 0, 'removed_empty_directories': 0}
    with ledger_path.open('x', encoding='utf-8') as ledger:
        def record(value):
            ledger.write(json.dumps(value, ensure_ascii=False) + '\n')
            ledger.flush()
            os.fsync(ledger.fileno())
        for group in result['hardlink_groups']:
            for entry in group['files']:
                if entry['path'] == group['canonical']:
                    continue
                if atomic_link(root, group['canonical'], entry['path'], group['sha256']):
                    counts['linked_aliases'] += 1
                    record({'action': 'hardlink', 'path': entry['path'],
                            'canonical': group['canonical'], 'sha256': group['sha256'], 'size': group['size']})
        for entry in result['deletions']:
            if delete_reason(entry['path']) != entry['reason']:
                raise ValueError('deletion is outside the explicit policy')
            path = checked_path(root, entry['path'])
            if path.stat().st_size != entry['size'] or digest(path) != entry['sha256']:
                raise ValueError('deletion target changed after planning')
            path.unlink()
            counts['deleted_files'] += 1
            record({'action': 'delete', **entry})
        # rmdir removes only empty directories, never a tree or nonempty target.
        safe_directories = []
        for directory, dirs, files in os.walk(native(root), topdown=True, followlinks=False):
            dirs[:] = [d for d in dirs if d.lower() not in PROTECTED]
            for name in list(dirs):
                try:
                    checked_path(root, (Path(directory) / name).relative_to(native(root)).as_posix())
                except ValueError:
                    dirs.remove(name)
            safe_directories.append(directory)
        for directory in reversed(safe_directories):
            path = Path(directory)
            relative = path.relative_to(native(root)).as_posix()
            if relative == '.' or relative.startswith(AUDIT_REL):
                continue
            try:
                safe = checked_path(root, relative)
            except ValueError:
                continue
            if any(safe.iterdir()):
                continue
            safe.rmdir()
            counts['removed_empty_directories'] += 1
            record({'action': 'rmdir_empty', 'path': relative})
    counts['drive_after'] = shutil.disk_usage(root)._asdict()
    write_json(audit / 'apply_summary.json', counts)
    return counts


def verify(root: Path) -> dict:
    audit = root / AUDIT_REL
    result = json.loads((audit / 'plan.json').read_text(encoding='utf-8'))
    old = json.loads((audit / 'inventory_before.json').read_text(encoding='utf-8'))
    removed = {r['path'] for r in result['deletions']}
    aliases = {r['path'] for g in result['hardlink_groups'] for r in g['files']}
    failures = []
    unchanged = 0
    for entry in old:
        path = checked_path(root, entry['path'])
        if entry['path'] in removed:
            if path.exists():
                failures.append([entry['path'], 'deletion not applied'])
            continue
        if not path.exists():
            failures.append([entry['path'], 'retained file missing'])
            continue
        info = path.stat()
        if info.st_size != entry['size']:
            failures.append([entry['path'], 'retained size changed'])
        if entry['path'] not in aliases and (info.st_ino != entry['inode'] or info.st_mtime_ns != entry['mtime_ns']):
            failures.append([entry['path'], 'unplanned identity or timestamp change'])
        else:
            unchanged += 1
    for group in result['hardlink_groups']:
        canonical = checked_path(root, group['canonical'])
        if digest(canonical) != group['sha256']:
            failures.append([group['canonical'], 'canonical hash mismatch'])
        for entry in group['files']:
            if not os.path.samefile(canonical, checked_path(root, entry['path'])):
                failures.append([entry['path'], 'hard link identity mismatch'])
    before_unique = {(e['device'], e['inode']): e['size'] for e in old}
    after = inventory(root)
    after_unique = {(e['device'], e['inode']): e['size'] for e in after}
    report = {'status': 'PASS' if not failures else 'FAIL', 'failures': failures,
              'retained_files_checked': unchanged,
              'logical_bytes_before': sum(e['size'] for e in old),
              'unique_file_content_bytes_before': sum(before_unique.values()),
              'unique_file_content_bytes_after': sum(after_unique.values()),
              'unique_file_content_bytes_reduced': sum(before_unique.values()) - sum(after_unique.values()),
              'drive_free_increase_bytes': shutil.disk_usage(root).free - result['drive_before']['free'],
              'note': 'unique file sizes exclude NTFS metadata/compression; drive delta may include concurrent external activity'}
    write_json(audit / 'verification.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'apply', 'verify'])
    parser.add_argument('--root', type=Path, default=Path('D:/My_project_li'))
    args = parser.parse_args()
    output = globals()[args.action](args.root)
    if args.action == 'plan':
        output = {'delete_files': len(output['deletions']),
                  'delete_logical_bytes': sum(r['size'] for r in output['deletions']),
                  'hardlink_groups': len(output['hardlink_groups']),
                  'hardlink_aliases': sum(len(g['files']) - 1 for g in output['hardlink_groups'])}
    print(json.dumps(output, ensure_ascii=False))
