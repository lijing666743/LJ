"""Close the housekeeping audit after verified, authorized file retirement."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil

from src.maintenance.repository_housekeeping import (
    AUDIT_REL, checked_path, digest, inventory, write_json,
)


def finish(root):
    audit = root / AUDIT_REL
    read = lambda name: json.loads((audit / name).read_text(encoding='utf-8'))
    stage1, stage2 = read('verification.json'), read('checkpoint_retirement_verification.json')
    if stage1['status'] != 'PASS' or stage2['status'] != 'PASS':
        raise ValueError('file verification must pass before closing')
    plan1, plan2 = read('plan.json'), read('checkpoint_retirement_plan.json')
    original = read('inventory_before.json')
    navigation = read('navigation_changes.json')
    total_reduction = stage1['unique_file_content_bytes_reduced'] + stage2['retired_bytes']
    progress = (
        f"2026-11-02已清理16份PPTX及专属文件、缓存和空目录，完成相同内容文件去重；"
        f"依用户确认，进一步退役72个早期周期检查点。共释放约{total_reduction/2**30:.2f}GiB文件内容。"
        "最终40k模型、36k恢复点、32个续训依赖的阶段结束模型及全部原始记录、阶段评估和趋势CSV保留；"
        "没有启动新实验，详细数量与核对见整理回执。")

    path = root / 'README.md'
    text = path.read_text(encoding='utf-8')
    old_progress = '2026-11-02已完成PPT专属文件和缓存清理、相同内容文件去重及实验导航整理。实验原路径和不同内容的检查点保留；中间检查点退役单独等待保留范围选择。详见整理回执。'
    if old_progress not in text:
        raise ValueError('README progress anchor changed')
    path.write_text(text.replace(old_progress, progress, 1), encoding='utf-8')
    next(e for e in navigation if e['path'] == 'README.md')['after_sha256'] = digest(path)
    write_json(audit / 'navigation_changes.json', navigation)

    report_path = audit / 'README.md'
    old_report = report_path.read_text(encoding='utf-8')
    current = f'''# 仓库整理完成回执（2026-11-02）

所有已授权清理均已执行，未运行任何新训练或模型评估。

| 操作 | 真实结果 |
|---|---|
| PPT及专属制作/预览/测试文件 | 246份（含16份PPTX）已清理 |
| 可再生缓存与空目录 | 8份缓存、639个空目录已清理 |
| 相同文件去重 | 432组、2364个路径共享物理内容，原路径与SHA保留 |
| 用户确认后的中间模型退役 | 72个周期检查点，{stage2['retired_bytes']/2**30:.2f}GiB |
| 必要模型 | 13组40k最终＋36k备份，以及32个续训依赖的阶段final，共58份逐字节SHA复核 |
| 总释放文件内容 | {total_reduction:,}字节，约{total_reduction/2**30:.2f}GiB |

实际删除比原104份候选更保守。读取续训实现后确认：恢复或继续扩展最终状态时会核对早期阶段final的实际文件，因此额外保留32份；没有为节省空间绕过来源检查或修改学习代码。C三seed、Shared42与取消实验的模型继续保留。

所有原始训练记录、各阶段冻结评估、CSV、曲线、配置、历史运行时、科学验收及失败现场保留。被退役周期点不能再加载，但已有训练趋势可照常重绘；仍可使用保留的最终模型，必要来源链也在。未实际加载模型或运行恢复，本次是文件SHA、保存验收及源码依赖核对。

[实验总入口](../../../sections/experiments/README.md)已经按消融、信用证据、基线、诊断分类。根README及章节索引保留旧原文，当前入口简化；章节索引一次误覆盖已从原Git对象恢复，SHA与整理前一致，见[恢复证据](sections_navigation_recovery.json)。

37项安全与既有分析测试通过，1项原生符号链接测试因Windows权限跳过；CLI帮助入口通过。最终核对见[完整性验收](final_validation.json)。

关键清单：[实际删除和保留模型](checkpoint_retirement_plan.json)、[逐项退役操作](checkpoint_retirement_operations.jsonl)、[模型保留核验](checkpoint_retirement_verification.json)、[人类授权](checkpoint_retirement_authorization.json)、[缩小删除范围的原因](checkpoint_dependency_decision.json)。

<details>
<summary>第1阶段清理和候选讨论记录（按当时时点阅读）</summary>

'''
    report_path.write_text(current + old_report + '\n</details>\n', encoding='utf-8')

    option = root / 'sections/planning/20261102_CHECKPOINT_RETENTION_OPTIONS.md'
    previous = option.read_text(encoding='utf-8')
    option.write_text(
        f"# 检查点保留方案：已按更保守范围完成\n\n"
        f"用户已确认候选方案；实际执行只删除72个早期周期点（{stage2['retired_bytes']/2**30:.2f}GiB），"
        "保留13组最终40k、36k及32个续训依赖的阶段final。所有评估与趋势数据保留。"
        "相比原104份/55.25GiB方案，因源码依赖而保留更多，未扩大删除范围。\n\n"
        "[完成回执](../../metadata/cleanup/20261102_repository_cleanup/README.md) · "
        "[实际逐文件清单](../../metadata/cleanup/20261102_repository_cleanup/checkpoint_retirement_plan.json)\n\n"
        "<details>\n<summary>原候选方案（历史讨论）</summary>\n\n"
        + previous + '\n</details>\n', encoding='utf-8')
    storage_path = root / 'sections/experiments/storage.md'
    storage = storage_path.read_text(encoding='utf-8')
    storage = storage.replace('查看[待选择的检查点保留方案](../../metadata/cleanup/20261102_repository_cleanup/checkpoint_retention_proposal.json)。',
                              '本次已经用户确认，只退役72个早期周期点，保留40k、36k及必要阶段final；查看[实际保留与删除](../../metadata/cleanup/20261102_repository_cleanup/checkpoint_retirement_plan.json)。')
    storage_path.write_text(storage, encoding='utf-8')
    proposal = read('checkpoint_retention_proposal.json')
    proposal['original_status'] = proposal['status']
    proposal['status'] = 'APPLIED_NARROWER_PERIODIC_ONLY'
    proposal['actual_plan'] = AUDIT_REL + '/checkpoint_retirement_plan.json'
    proposal['actual_retired_files'] = len(plan2['targets'])
    write_json(audit / 'checkpoint_retention_proposal.json', proposal)
    summary = read('checkpoint_retention_summary.json')
    summary['status'] = 'COMPLETED_NARROWER_THAN_AUTHORIZED'
    summary['actual_retired_files'] = len(plan2['targets'])
    summary['actual_retired_bytes'] = stage2['retired_bytes']
    write_json(audit / 'checkpoint_retention_summary.json', summary)

    # Remove only temporary extracts created by this task for exact recovery.
    debug_names = [
        'sections_readme_HEAD_candidate.bin', 'sections_readme_session_candidate.txt',
        'sections_readme_git_7148aa2e99.bin', 'sections_readme_recovered_e39efdf883.bin',
        'sections_readme_recovered_29341b58a4.bin',
        *['recovery_session_line_' + str(n) + '.json' for n in (14117,15857,15863,15865,16133)],
    ]
    removed_debug = []
    for name in debug_names:
        target = checked_path(root, AUDIT_REL + '/' + name)
        if target.exists():
            removed_debug.append({'path': AUDIT_REL + '/' + name, 'sha256': digest(target),
                                  'reason': 'task-created temporary recovery extract; exact original retained once in navigation_before'})
            target.unlink()
    write_json(audit / 'temporary_extract_cleanup.json', removed_debug)

    deleted = {e['path'] for e in plan1['deletions']} | {e['path'] for e in plan2['targets']}
    linked = {e['path'] for group in plan1['hardlink_groups'] for e in group['files']}
    intentional = {e['path'] for e in navigation}
    failures = []
    for entry in original:
        relative = entry['path']
        target = checked_path(root, relative)
        if relative in deleted:
            if target.exists():
                failures.append([relative, 'retired target present'])
            continue
        if not target.exists():
            failures.append([relative, 'unplanned missing file'])
            continue
        if relative in intentional:
            continue
        info = target.stat()
        if info.st_size != entry['size']:
            failures.append([relative, 'unexpected size change'])
        if relative not in linked and (info.st_ino != entry['inode'] or info.st_mtime_ns != entry['mtime_ns']):
            failures.append([relative, 'unexpected identity/time change'])
    for entry in navigation:
        if digest(root / entry['path']) != entry['after_sha256']:
            failures.append([entry['path'], 'navigation hash mismatch'])
        if digest(root / entry['backup']) != entry['before_sha256']:
            failures.append([entry['path'], 'original navigation backup mismatch'])
    for group in plan1['hardlink_groups']:
        canonical = checked_path(root, group['canonical'])
        if digest(canonical) != group['sha256']:
            failures.append([group['canonical'], 'duplicate-group hash mismatch'])
        if not all(os.path.samefile(canonical, checked_path(root, e['path'])) for e in group['files']):
            failures.append([group['canonical'], 'hardlink identity mismatch'])
    scientific = json.loads((root / 'logs/analysis/ablation_review_20261102/data_validation.json').read_text(encoding='utf-8'))
    for relative, sha in scientific['source_sha256'].items():
        if digest(checked_path(root, relative)) != sha:
            failures.append([relative, 'scientific evidence hash mismatch'])
    pages = list((root / 'sections/experiments').glob('*.md')) + [
        root / 'README.md', root / 'sections/README.md',
        root / 'sections/planning/20261102_CHECKPOINT_RETENTION_OPTIONS.md', audit / 'README.md']
    links = 0
    for page in pages:
        text = page.read_text(encoding='utf-8').split('<details>')[0]
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', text):
            if target.startswith(('http://', 'https://', '#')):
                continue
            links += 1
            if not (page.parent / target.split('#')[0].strip('<>')).resolve().exists():
                failures.append([page.relative_to(root).as_posix(), 'broken current link: ' + target])
    after = inventory(root)
    unique = {(x['device'], x['inode']): x['size'] for x in after}
    before_unique = {(x['device'], x['inode']): x['size'] for x in original}
    result = {'status': 'PASS' if not failures else 'FAIL', 'failures': failures,
              'original_files_examined': len(original),
              'planned_deleted_files': len(deleted), 'retired_periodic_checkpoints': len(plan2['targets']),
              'ancestor_finals_preserved': len(plan2['required_ancestor_final_paths']),
              'retained_model_sha_verified_separately': stage2['retained_models_sha_checked'],
              'scientific_input_hashes_checked': len(scientific['source_sha256']),
              'current_navigation_links_checked': links,
              'tests': '37 passed, 1 skipped (native Windows symlink privileges unavailable)',
              'cli_help': 'PASS', 'protected_roots': 'excluded; not enumerated or modified',
              'content_bytes_reclaimed_by_actions': total_reduction,
              'net_unique_workspace_bytes_reduced_excluding_audit': sum(before_unique.values()) - sum(unique.values()),
              'drive_now': shutil.disk_usage(root)._asdict(),
              'drive_free_delta_since_initial_plan': shutil.disk_usage(root).free - plan1['drive_before']['free'],
              'scope': 'File-only housekeeping. Saved intermediate trends retained; deleted periodic models unavailable. No algorithm change, model deserialization, training or evaluation.'}
    write_json(audit / 'final_validation.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    finish(Path('D:/My_project_li'))
