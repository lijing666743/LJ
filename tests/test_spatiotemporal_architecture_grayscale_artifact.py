"""Acceptance checks for the editable grayscale spatiotemporal framework.

Run with ``python -X utf8 tests/test_spatiotemporal_architecture_grayscale_artifact.py``.
Set SPATIOTEMPORAL_FLOW_VSDX to inspect another saved copy of this artifact.
The checks cover the saved Visio structure; the exported page also requires
visual inspection before delivery.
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
    ROOT / "plots/spatiotemporal_architecture_grayscale_20261029"
    / "时空特征提取与卸载调度框架_灰度可编辑版.vsdx"
)
ARTIFACT = Path(os.environ.get("SPATIOTEMPORAL_FLOW_VSDX", str(DEFAULT_ARTIFACT)))
NS = {"v": "http://schemas.microsoft.com/office/visio/2012/main"}
MODULES = (
    "ObservationModule", "TopologyModule", "FeatureModule", "SchedulingModule",
)
EXPECTED_TEXT = Counter({
    "局部观测与历史信息": 1,
    "动态邻域构图": 1,
    "时空特征提取": 1,
    "卸载与资源调度": 1,
    "本地任务与队列": 1,
    "可用资源与剩余能量": 1,
    "邻居公开信息": 1,
    "历史链路统计": 1,
    "基于有效邻居关系构建时变拓扑图": 1,
    "当前无人机": 1,
    "邻居节点": 1,
    "空间聚合与时序建模": 1,
    "GATv2邻域信息聚合": 1,
    "GRU时序信息建模": 1,
    "融合邻域关联与历史变化构建面向任务决策的时空表征": 1,
    "卸载选择": 1,
    "通信调度": 1,
    "计算调度": 1,
})


def text_of(shape: ET.Element) -> str:
    node = shape.find("v:Text", NS)
    return "" if node is None else re.sub(r"\s+", "", "".join(node.itertext()))


def name_of(shape: ET.Element) -> str:
    return shape.get("NameU", shape.get("Name", ""))


def cells_of(shape: ET.Element) -> dict[str, ET.Element]:
    return {cell.get("N"): cell for cell in shape.findall("v:Cell", NS)}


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


class SpatiotemporalGrayscaleVisioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARTIFACT.is_file():
            raise FileNotFoundError(f"Visio deliverable has not been saved: {ARTIFACT}")
        with ZipFile(ARTIFACT) as package:
            if (bad_part := package.testzip()) is not None:
                raise AssertionError(f"Corrupt ZIP member: {bad_part}")
            cls.parts = {name: package.read(name) for name in package.namelist()}
        cls.xml_parts = {
            name: ET.fromstring(data) for name, data in cls.parts.items()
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
        cls.texts = {
            identifier: text_of(shape) for identifier, shape in cls.shapes.items()
            if text_of(shape)
        }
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

    def test_four_modules_and_all_content_are_native_editable_objects(self):
        self.assertGreaterEqual(len(self.shapes), 35)
        self.assertFalse(any(name.startswith("visio/media/") for name in self.parts))
        self.assertFalse(any(root.findall(".//v:ForeignData", NS)
                             for root in self.xml_parts.values()))
        groups = {name_of(shape): shape for shape in self.shapes.values()
                  if shape.get("Type") == "Group"}
        for module in MODULES:
            self.assertIn(module, groups)
            self.assertTrue(groups[module].findall("v:Shapes/v:Shape", NS))
        for shape in self.shapes.values():
            self.assertNotEqual(shape.get("Type"), "Foreign")

    def test_all_source_labels_are_preserved_exactly(self):
        self.assertEqual(Counter(self.texts.values()), EXPECTED_TEXT)
        self.assertIn("GATv2邻域信息聚合", self.texts.values())

    def test_no_step_numbers_are_added(self):
        for text in self.texts.values():
            self.assertFalse(re.search(r"[①-⑳]|^\d+[.、)）]?", text), text)

    def test_all_explicit_colors_are_gray_with_white_background(self):
        color_cells = {"LineColor", "FillForegnd", "FillBkgnd", "Color",
                       "ShdwForegnd", "ShdwBkgnd", "TextBkgnd"}
        checked = 0
        whites = 0
        for shape in self.shapes.values():
            for cell in shape.findall("v:Cell", NS) + shape.findall("v:Section/v:Row/v:Cell", NS):
                if cell.get("N") not in color_cells:
                    continue
                for color in colors_of(cell):
                    checked += 1
                    self.assertEqual(len(set(color)), 1,
                                     f"Non-gray color {color} on shape {shape.get('ID')}")
                    if cell.get("N") == "FillForegnd" and color == (255, 255, 255):
                        whites += 1
        self.assertGreater(checked, 30)
        self.assertGreater(whites, 0)

    def test_every_text_uses_simsun_and_times_new_roman(self):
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

    def test_neighbor_graph_is_five_native_circles_and_six_undirected_edges(self):
        named = {name_of(shape): shape for shape in self.shapes.values()}
        node_names = {"GraphCurrent", "GraphNeighborA", "GraphNeighborB",
                      "GraphNeighborC", "GraphNeighborD"}
        for node_name in node_names:
            self.assertIn(node_name, named)
            node = named[node_name]
            cells = cells_of(node)
            self.assertAlmostEqual(float(cells["Width"].get("V")),
                                   float(cells["Height"].get("V")), places=5)
            self.assertTrue(any(row.get("T") == "Ellipse"
                                for row in node.findall("v:Section/v:Row", NS)), node_name)
        edges = [shape for name, shape in named.items() if name.startswith("GraphEdge")]
        self.assertEqual(len(edges), 6)
        for edge in edges:
            cells = cells_of(edge)
            self.assertIn("BeginX", cells)
            self.assertIn("EndX", cells)
            for arrow in ("BeginArrow", "EndArrow"):
                self.assertEqual(int(float(cells.get(arrow, ET.Element("Cell", V="0")).get("V"))), 0)

    def test_four_glued_directional_connections_match_the_framework(self):
        self.assertEqual(len(self.connections), 8)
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
        self.assertEqual(len(endpoints), 4)
        actual_edges = Counter()
        for connector, endpoint in endpoints.items():
            self.assertEqual(set(endpoint), {"BeginX", "EndX"})
            source, target = endpoint["BeginX"], endpoint["EndX"]
            source_label = name_of(self.shapes[source])
            target_label = name_of(self.shapes[target])
            if source_label not in MODULES:
                source_label = self.texts.get(source, "")
            if target_label not in MODULES:
                target_label = self.texts.get(target, "")
            actual_edges[source_label, target_label] += 1
            cells = cells_of(self.shapes[connector])
            self.assertGreater(int(float(cells["EndArrow"].get("V"))), 0)
            self.assertEqual(int(float(cells.get("BeginArrow", ET.Element("Cell", V="0")).get("V"))), 0)
        self.assertEqual(actual_edges, Counter({
            ("ObservationModule", "TopologyModule"): 1,
            ("TopologyModule", "FeatureModule"): 1,
            ("FeatureModule", "SchedulingModule"): 1,
            ("GATv2邻域信息聚合", "GRU时序信息建模"): 1,
        }))


if __name__ == "__main__":
    unittest.main(verbosity=2)
