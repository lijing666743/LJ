"""Verify editability and source-content coverage of the reconstructed slide."""
from pathlib import Path
from zipfile import ZipFile
import json
import re
import unittest
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'sections/presentations/editable_background_slide_20261028'
PPTX = WORK / 'output/选题背景及意义_可编辑重绘版.pptx'
NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}


class EditableBackgroundChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ZipFile(PPTX) as z:
            cls.names = z.namelist()
            cls.slide = etree.fromstring(z.read('ppt/slides/slide1.xml'))
            cls.presentation = etree.fromstring(z.read('ppt/presentation.xml'))
        cls.text = '\n'.join(''.join(p.xpath('.//a:t/text()', namespaces=NS))
                             for p in cls.slide.xpath('//a:p', namespaces=NS))

    def test_single_slide_with_real_editable_table(self):
        slides = [x for x in self.names if re.fullmatch(r'ppt/slides/slide\d+\.xml', x)]
        self.assertEqual(len(slides), 1)
        self.assertEqual(len(self.slide.xpath('//a:tbl', namespaces=NS)), 1)
        self.assertEqual(len(self.slide.xpath('//a:tbl/a:tr', namespaces=NS)), 4)
        self.assertEqual(len(self.slide.xpath('//a:tbl/a:tr[1]/a:tc', namespaces=NS)), 3)

    def test_only_three_photos_are_raster_images(self):
        pictures = self.slide.xpath('//p:pic', namespaces=NS)
        self.assertEqual(len(pictures), 3)
        for picture in pictures:
            extent = picture.xpath('.//a:xfrm/a:ext', namespaces=NS)[0]
            self.assertLess(int(extent.get('cx')), 335 * 9525)
            self.assertLess(int(extent.get('cy')), 220 * 9525)

    def test_icons_and_arrows_are_native_editable_shapes(self):
        names = self.slide.xpath('//p:sp/p:nvSpPr/p:cNvPr/@name', namespaces=NS)
        for icon in ['traffic', 'rescue', 'environment', 'battery', 'wireless',
                     'deadline', 'drone_cluster', 'communication_cpu', 'growth']:
            self.assertTrue(any(x.startswith('icon-' + icon + '-') for x in names), icon)
        self.assertGreaterEqual(len(self.slide.xpath('//p:sp/p:spPr/a:custGeom', namespaces=NS)), 18)
        arrows = self.slide.xpath('//p:sp/p:spPr/a:prstGeom/@prst', namespaces=NS)
        self.assertEqual(arrows.count('downArrow'), 3)
        self.assertIn('rightArrow', arrows)

    def test_text_content_is_retained_as_text(self):
        required = ['选题背景及意义', '多无人机协同边缘计算的应用场景', '研究问题与意义',
                    '智慧交通', '应急救援', '环境监测', '多无人机协同巡检',
                    '实时处理视频/图像数据', '要求低时延、高可靠', '协同感知与目标识别',
                    '大量数据实时传输与处理', '需要灵活调度计算资源', '区域巡航与数据采集',
                    '多节点协同处理与分析', '受机载算力和能量限制', '协同卸载需求',
                    '联合调度需求', '研究意义', '提高任务按时完成率', '降低处理时延与能耗',
                    '增强系统适应性']
        for phrase in required:
            self.assertIn(phrase, self.text)

    def test_dimensions_and_all_objects_stay_inside_slide(self):
        size = self.presentation.xpath('//p:sldSz', namespaces=NS)[0]
        width, height = int(size.get('cx')), int(size.get('cy'))
        self.assertEqual((width, height), (15925800, 8953500))
        for xf in self.slide.xpath('//p:sp/p:spPr/a:xfrm|//p:pic/p:spPr/a:xfrm|//p:graphicFrame/p:xfrm', namespaces=NS):
            offset, extent = xf[0], xf[1]
            left, top = int(offset.get('x')), int(offset.get('y'))
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(left + int(extent.get('cx')), width + 9525)
            self.assertLessEqual(top + int(extent.get('cy')), height + 9525)


if __name__ == '__main__':
    unittest.main(verbosity=2)
