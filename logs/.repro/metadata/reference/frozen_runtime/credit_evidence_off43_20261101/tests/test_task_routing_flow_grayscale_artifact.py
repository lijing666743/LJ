"""Acceptance checks for the native, editable task-routing Visio figure.

Run with ``python -X utf8 tests/test_task_routing_flow_grayscale_artifact.py``.
Set TASK_ROUTING_FLOW_VSDX to validate an alternate saved copy. These offline
checks complement the final visual review in Microsoft Visio.
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import posixpath
import re
import unittest
from urllib.parse import unquote
from zipfile import ZipFile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = (
    ROOT / "plots/task_routing_flow_grayscale_20261029"
    / "任务路由与执行流程_灰度可编辑版.vsdx"
)
ARTIFACT = Path(os.environ.get("TASK_ROUTING_FLOW_VSDX", str(DEFAULT_ARTIFACT)))
NS = {"v": "http://schemas.microsoft.com/office/visio/2012/main"}
EXPECTED_NODES = Counter({
    "任务到达": 1,
    "路由决策": 1,
    "本地计算等待": 1,
    "本地计算": 1,
    "传输等待": 1,
    "无线传输": 1,
    "远端计算等待": 1,
    "远端计算": 1,
    "任务完成": 2,
})
EXPECTED_LABELS = Counter({"本地执行": 1, "远端执行": 1})
EXPECTED_EDGES = Counter({
    ("任务到达", "路由决策"): 1,
    ("路由决策", "本地计算等待"): 1,
    ("本地计算等待", "本地计算"): 1,
    ("本地计算", "任务完成"): 1,
    ("路由决策", "传输等待"): 1,
    ("传输等待", "无线传输"): 1,
    ("无线传输", "远端计算等待"): 1,
    ("远端计算等待", "远端计算"): 1,
    ("远端计算", "任务完成"): 1,
})


def text_of(shape: ET.Element) -> str:
    """Extract only this shape's own editable text, normalizing line breaks."""
    node = shape.find("v:Text", NS)
    return "" if node is None else re.sub(r"\s+", "", "".join(node.itertext()))


def colors_of(cell: ET.Element) -> list[tuple[int, int, int]]:
    colors = []
    value = cell.get("V", "")
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
        colors.append(tuple(int(value[index:index + 2], 16) for index in (1, 3, 5)))
    for color in re.finditer(
        r"\bRGB\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",
        cell.get("F", ""), re.IGNORECASE,
    ):
        colors.append(tuple(map(int, color.groups())))
    return colors


class TaskRoutingGrayscaleVisioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARTIFACT.is_file():
            raise FileNotFoundError(f"Visio deliverable has not been saved: {ARTIFACT}")
        with ZipFile(ARTIFACT) as package:
            if (bad_part := package.testzip()) is not None:
                raise AssertionError(f"Corrupt ZIP member: {bad_part}")
            cls.parts = {name: package.read(name) for name in package.namelist()}
        cls.xml_parts = {
            name: ET.fromstring(data)
            for name, data in cls.parts.items()
            if name.endswith((".xml", ".rels"))
        }
        cls.pages = {
            name: page for name, page in cls.xml_parts.items()
            if re.fullmatch(r"visio/pages/page\d+\.xml", name)
        }
        cls.shapes = {
            shape.get("ID"): shape for page in cls.pages.values()
            for shape in page.findall(".//v:Shape", NS)
        }
        cls.texts = {identifier: text_of(shape) for identifier, shape in cls.shapes.items()
                     if text_of(shape)}
        cls.connections = [
            connection for page in cls.pages.values()
            for connection in page.findall(".//v:Connect", NS)
        ]

    def test_opc_package_xml_and_relationships_are_complete(self):
        for required in ("[Content_Types].xml", "_rels/.rels", "visio/document.xml",
                         "visio/pages/pages.xml"):
            self.assertIn(required, self.xml_parts)
        self.assertEqual(len(self.pages), 1)
        for part, root in self.xml_parts.items():
            if not part.endswith(".rels"):
                continue
            base = "" if part == "_rels/.rels" else part.split("/_rels/")[0]
            for relation in root:
                if relation.get("TargetMode") == "External":
                    continue
                target = unquote(relation.get("Target", "")).replace("\\", "/")
                resolved = posixpath.normpath(
                    target.lstrip("/") if target.startswith("/")
                    else posixpath.join(base, target)
                )
                self.assertIn(resolved, self.parts, f"Broken relationship in {part}")

    def test_all_content_is_native_and_editable_without_inserted_images(self):
        self.assertGreaterEqual(len(self.shapes), 22)
        self.assertEqual(len(self.texts), 12)
        self.assertFalse(any(name.startswith("visio/media/") for name in self.parts))
        self.assertFalse(any(root.findall(".//v:ForeignData", NS)
                             for root in self.xml_parts.values()))
        for shape in self.shapes.values():
            self.assertNotEqual(shape.get("Type"), "Foreign")
        for shape_id in self.texts:
            self.assertIsNotNone(self.shapes[shape_id].find("v:Text", NS))

    def test_exactly_ten_nodes_and_two_branch_labels_preserve_source_text(self):
        expected = EXPECTED_NODES + EXPECTED_LABELS
        self.assertEqual(Counter(self.texts.values()), expected)
        nodes = [text for text in self.texts.values() if text not in EXPECTED_LABELS]
        self.assertEqual(Counter(nodes), EXPECTED_NODES)
        self.assertEqual(len(nodes), 10)

    def test_workflow_has_no_number_badges_or_added_step_prefixes(self):
        for text in self.texts.values():
            self.assertFalse(re.search(r"[①-⑳]|^\d+[.、)）]?", text), text)

    def test_grayscale_colors_and_white_canvas(self):
        color_cells = {"LineColor", "FillForegnd", "FillBkgnd", "Color",
                       "ShdwForegnd", "ShdwBkgnd", "TextBkgnd"}
        checked = 0
        whites = 0
        for shape in self.shapes.values():
            for cell in shape.findall(".//v:Cell", NS):
                if cell.get("N") not in color_cells:
                    continue
                for color in colors_of(cell):
                    checked += 1
                    self.assertEqual(len(set(color)), 1,
                                     f"Non-gray color {color} on shape {shape.get('ID')}")
                    if cell.get("N") == "FillForegnd" and color == (255, 255, 255):
                        whites += 1
        self.assertGreater(checked, 20)
        self.assertGreater(whites, 0, "The native canvas should include a white fill")

    def test_fonts_are_simsun_for_chinese_and_times_for_latin(self):
        document = self.xml_parts["visio/document.xml"]
        face_elements = document.findall(".//v:FaceName", NS)
        names = {face.get("NameU", face.get("Name", "")) for face in face_elements}
        faces = {face.get("ID"): face.get("NameU", face.get("Name", ""))
                 for face in face_elements if face.get("ID") is not None}
        self.assertIn("Times New Roman", names)
        self.assertTrue(names.intersection({"宋体", "SimSun"}))
        for identifier, text in self.texts.items():
            rows = self.shapes[identifier].findall("v:Section[@N='Character']/v:Row", NS)
            self.assertTrue(rows, f"Missing explicit font settings for {text}")
            for row in rows:
                row_fonts = {}
                for cell in row.findall("v:Cell", NS):
                    if cell.get("N") not in {"Font", "AsianFont"}:
                        continue
                    formula = re.search(r'FONT\("([^"]+)"\)', cell.get("F", ""))
                    row_fonts[cell.get("N")] = (
                        formula.group(1) if formula
                        else faces.get(cell.get("V"), cell.get("V", ""))
                    )
                self.assertEqual(row_fonts.get("Font"), "Times New Roman", text)
                self.assertIn(row_fonts.get("AsianFont"), {"宋体", "SimSun"}, text)

    def test_nine_directional_connectors_match_both_execution_paths(self):
        self.assertEqual(len(self.connections), 18)
        endpoints = {}
        for connection in self.connections:
            connector = connection.get("FromSheet")
            target = connection.get("ToSheet")
            cell = connection.get("FromCell")
            self.assertIn(connector, self.shapes)
            self.assertIn(target, self.shapes)
            self.assertNotEqual(connector, target)
            self.assertIn(cell, {"BeginX", "EndX"})
            self.assertNotIn(cell, endpoints.setdefault(connector, {}))
            endpoints[connector][cell] = target
        self.assertEqual(len(endpoints), 9)
        actual_edges = Counter()
        in_degrees = Counter()
        out_degrees = Counter()
        for connector, endpoint in endpoints.items():
            self.assertEqual(set(endpoint), {"BeginX", "EndX"})
            source, target = endpoint["BeginX"], endpoint["EndX"]
            self.assertIn(source, self.texts)
            self.assertIn(target, self.texts)
            self.assertNotIn(self.texts[source], EXPECTED_LABELS)
            self.assertNotIn(self.texts[target], EXPECTED_LABELS)
            actual_edges[self.texts[source], self.texts[target]] += 1
            in_degrees[target] += 1
            out_degrees[source] += 1
            cells = {cell.get("N"): cell for cell in self.shapes[connector].findall("v:Cell", NS)}
            self.assertGreater(int(float(cells["EndArrow"].get("V"))), 0)
            self.assertEqual(int(float(cells.get("BeginArrow", ET.Element("Cell", V="0")).get("V"))), 0)
        self.assertEqual(actual_edges, EXPECTED_EDGES)
        for identifier, text in self.texts.items():
            if text == "任务完成":
                self.assertEqual(in_degrees[identifier], 1)
                self.assertEqual(out_degrees[identifier], 0)
            elif text == "路由决策":
                self.assertEqual(in_degrees[identifier], 1)
                self.assertEqual(out_degrees[identifier], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
