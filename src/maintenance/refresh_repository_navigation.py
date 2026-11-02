"""Add current navigation without moving experiment artifacts or erasing history."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from src.maintenance.repository_housekeeping import AUDIT_REL, write_json


def refresh(root):
    audit = root / AUDIT_REL
    changes = []

    def edit(relative, transform):
        path = root / relative
        before = path.read_bytes()
        after = transform(before.decode('utf-8-sig')).encode('utf-8')
        if after == before:
            return
        backup = audit / 'navigation_before' / relative
        if backup.exists():
            raise ValueError('navigation backup exists; inspect before another edit')
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(before)
        path.write_bytes(after)
        changes.append({'path': relative, 'before_sha256': hashlib.sha256(before).hexdigest(),
                        'after_sha256': hashlib.sha256(after).hexdigest(),
                        'backup': backup.relative_to(root).as_posix()})

    def main_readme(text):
        if '<!-- repository-entry-20261102 -->' in text:
            return text
        title, body = text.split('\n', 1)
        # Remove active links to intentionally retired PPT assets, retaining wording.
        def retire(match):
            label, target = match.group(1), match.group(2)
            if target.startswith(('sections/presentations/', 'docs/presentations/')):
                return label + '（PPT专属文件已于2026-11-02清理）'
            return match.group(0)
        body = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', retire, body)
        entry = '''
<!-- repository-entry-20261102 -->
当前已授权实验均已结束；下一阶段处于方案选择，未启动新训练。

| 现在要做什么 | 从这里进入 |
|---|---|
| 找每个实验的配置、原始数据、模型和验收 | [实验总入口](sections/experiments/README.md) |
| 看全部消融的效果与保留判断 | [综合比较](sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md) |
| 看后续实验安排 | [下一阶段计划](sections/planning/20261102_NEXT_EXPERIMENTS_PLAN.md) |
| 查源码和论文材料 | [目录指南](docs/DIRECTORY_GUIDE.md) · [研究材料](sections/README.md) |
| 查本次整理及空间清单 | [整理回执](metadata/cleanup/20261102_repository_cleanup/README.md) · [中间检查点保留方案](sections/planning/20261102_CHECKPOINT_RETENTION_OPTIONS.md) |

2026-11-02已完成PPT专属文件和缓存清理、相同内容文件去重及实验导航整理。实验原路径和不同内容的检查点保留；中间检查点退役单独等待保留范围选择。详见整理回执。

<details>
<summary>历史宏观进度（按记录日期阅读）</summary>

下列旧状态和预算只代表当时阶段；已清理PPT不再是当前仓库入口。

'''
        return title + '\n' + entry + body.rstrip() + '\n\n</details>\n'

    edit('README.md', main_readme)
    notices = {
        'logs/README.md': '当前完整入口见[实验总目录](../sections/experiments/README.md)，包含全部消融和最新两seed责任信用证据。以下C/D索引保留作原运行路径说明。',
        'metadata/README.md': '当前实验按[统一目录](../sections/experiments/README.md)查找；最新整理见[清单与核对](cleanup/20261102_repository_cleanup/README.md)。历史身份和科学验收保持原文。',
        'docs/DIRECTORY_GUIDE.md': '2026-11-02完整导航见[实验总入口](../sections/experiments/README.md)及[文件查找规则](../sections/experiments/storage.md)。原始运行目录保持不变；下方2026-10-21说明按历史时点阅读，PPT专属文件已按本次授权退役。',
        'docs/results/CURRENT_EXPERIMENT_STATUS.md': '2026-11-02当前状态：已授权训练全部结束。最新六模型结果与全部消融见[综合报告](../../sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)，按实验查找看[总入口](../../sections/experiments/README.md)。以下记录按原日期阅读。',
        'docs/results/README.md': '最新入口：[全部消融](../../sections/experiments/ablations.md)、[两seed三组责任信用](../../sections/experiments/credit_evidence.md)、[综合比较](../../sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md)。下方保留原C/D结果索引。',
    }
    for relative, notice in notices.items():
        def prepend(text, notice=notice):
            marker = '<!-- navigation-refresh-20261102 -->'
            if marker in text:
                return text
            title, body = text.split('\n', 1)
            return title + '\n\n' + marker + '\n' + notice + '\n' + body
        edit(relative, prepend)

    def workspace_index(text):
        data = json.loads(text)
        data['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
        data['navigation'].update({
            'experiment_index': 'sections/experiments/README.md',
            'current_status': 'sections/results/20261102_ALL_ABLATIONS_REVIEW_AND_DECISIONS.md',
            'next_experiments': 'sections/planning/20261102_NEXT_EXPERIMENTS_PLAN.md',
            'latest_credit_comparison': 'dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv',
            'housekeeping': AUDIT_REL + '/README.md'})
        data['navigation_note_20261102'] = 'Navigation updated only; old budget/identity fields retain their original historical scope. No artifact relocation.'
        return json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    edit('metadata/CURRENT_WORKSPACE_INDEX.json', workspace_index)
    write_json(audit / 'navigation_changes.json', changes)


if __name__ == '__main__':
    refresh(Path('D:/My_project_li'))
