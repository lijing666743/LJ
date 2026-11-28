"""Check the exported proposal deck against the supplied report's scope."""
from pathlib import Path
from zipfile import ZipFile
import json
import re
import unittest
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'sections/presentations/proposal_revision_20261028'
DECK = WORK / 'output/李静_开题答辩_报告对应修改版.pptx'
NS = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'}


class ProposalAlignmentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ZipFile(DECK) as package:
            names = sorted((n for n in package.namelist()
                            if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)),
                           key=lambda n: int(re.search(r'(\d+)\.xml', n)[1]))
            cls.slides = [etree.fromstring(package.read(n)) for n in names]
            cls.texts = ['\n'.join(''.join(paragraph.xpath('.//a:t/text()', namespaces=NS))
                                   for paragraph in slide.xpath('//a:p', namespaces=NS))
                         for slide in cls.slides]
            cls.notes = '\n'.join(package.read(n).decode('utf-8')
                                  for n in package.namelist()
                                  if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', n))
        cls.all_text = '\n'.join(cls.texts)

    def test_proposal_title_is_consistent(self):
        title = '基于多智能体强化学习的无人机协同卸载研究'
        self.assertIn(title, self.texts[0])
        self.assertIn(title, self.texts[-1])
        self.assertNotIn('动态环境下基于强化学习的无人机协同边缘计算研究', self.all_text)

    def test_report_research_topics_and_methods_are_covered(self):
        for topic in ['协同任务卸载与服务过程', '通信计算资源联合调度',
                      'GATv2', 'GRU', 'QMIX', '七个离散动作分支',
                      '团队奖励', '研究目标与拟创新点', '预计问题与解决措施']:
            self.assertIn(topic, self.all_text)
        self.assertNotIn('Actor', self.all_text)
        self.assertNotIn('Critic', self.all_text)
        self.assertEqual(sum('MAPPO' in text for text in self.texts), 1)
        self.assertIn('拟与 MAPPO', self.texts[16])

    def test_evaluation_scope_and_unfinished_tasks_are_explicit(self):
        for term in ['按时完成吞吐量', '回合末未完成', '仅对按时完成任务',
                     '不计推进与悬停', '独立随机种子']:
            self.assertIn(term, self.all_text)
        self.assertIn('G_T = C_T + X_T + Z_T', self.all_text)

    def test_schedule_matches_report(self):
        for dates in ['2026.04～2026.07', '2026.08～2026.11',
                      '2026.12～2027.05', '2027.06～2027.08',
                      '2027.09～2028.01']:
            self.assertIn(dates, self.texts[21])

    def test_tables_remain_editable_and_notes_trace_sources(self):
        self.assertEqual(len(self.slides), 23)
        for index in [6, 17, 19]:
            self.assertEqual(len(self.slides[index].xpath('//a:tbl', namespaces=NS)), 1)
        for section in ['2.1.1', '2.1.2', '2.2.1', '2.2.2', '3.2', '4.2', '5.2']:
            self.assertIn(section, self.notes)
        self.assertIn('202520662李静开题报告.docx', self.notes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
