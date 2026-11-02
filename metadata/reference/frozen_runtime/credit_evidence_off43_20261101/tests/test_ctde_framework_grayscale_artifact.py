"""Offline acceptance checks for the editable grayscale CTDE framework.

Run with ``python -X utf8 tests/test_ctde_framework_grayscale_artifact.py``.
Set CTDE_FRAMEWORK_VSDX to validate another saved copy of the same figure.
These structural checks complement visual inspection of the Visio export.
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
    ROOT / "plots/ctde_framework_grayscale_20261029"
    / "多智能体集中训练与分散执行框架_灰度可编辑版.vsdx"
)
ARTIFACT = Path(os.environ.get("CTDE_FRAMEWORK_VSDX", str(DEFAULT_ARTIFACT)))
NS = {"v": "http://schemas.microsoft.com/office/visio/2012/main"}
EXPECTED_TEXT = Counter({
    "动态异构无人机环境": 1,
    "任务·队列链路·能量": 1,
    "局部观测oi(t)本地状态与邻居信息": 1,
    "智能体N": 1,
    "智能体2": 1,
    "智能体1": 1,
    "依据观测历史决策": 1,
    "动作提案ai(t)卸载·通信·计算": 1,
    "约束处理与实际服务": 1,
    "集中训练全局状态st·团队奖励rt·交互样本": 1,
    "策略更新（训练时）": 1,
})
EXPECTED_EDGES = Counter({
    ("EnvironmentModule", "LocalObservation", False): 1,
    ("LocalObservation", "AgentN", False): 1,
    ("Agent1", "ActionProposal", False): 1,
    ("ActionProposal", "EnvironmentModule", False): 1,
    ("EnvironmentModule", "CentralizedTraining", True): 1,
    ("CentralizedTraining", "AgentN", True): 1,
})


def text_of(shape: ET.Element) -> str:
    node = shape.find("v:Text", NS)
    return "" if node is None else re.sub(r"\s+", "", "".join(node.itertext()))


def name_of(shape: ET.Element) -> str:
    return shape.get("NameU", shape.get("Name", ""))


def cells_of(shape: ET.Element) -> dict[str, ET.Element]:
    return {cell.get("N"): cell for cell in shape.findall("v:Cell", NS)}


def character_rows(shape: ET.Element) -> dict[str, dict[str, ET.Element]]:
    return {
        row.get("IX", "0"): {cell.get("N"): cell for cell in row.findall("v:Cell", NS)}
        for row in shape.findall("v:Section[@N='Character']/v:Row", NS)
    }


def effective_character_rows(shape: ET.Element) -> dict[str, dict[str, ET.Element]]:
    rows = character_rows(shape)
    base = rows.get("0", {})
    return {index: {**base, **row} for index, row in rows.items()}


def character_sequence(shape: ET.Element) -> list[tuple[str, str]]:
    """Pair each editable character with its native Visio Character row."""
    text = shape.find("v:Text", NS)
    if text is None:
        return []
    sequence = [(char, "0") for char in text.text or ""]
    current = "0"
    for child in text:
        if child.tag.rsplit("}", 1)[-1] == "cp":
            current = child.get("IX", "0")
        sequence.extend((char, current) for char in child.text or "")
        sequence.extend((char, current) for char in child.tail or "")
    return sequence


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


class CTDEGrayscaleVisioTests(unittest.TestCase):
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

    def test_native_editability_and_nested_agent_card_groups(self):
        self.assertFalse(any(name.startswith("visio/media/") for name in self.parts))
        self.assertFalse(any(root.findall(".//v:ForeignData", NS)
                             for root in self.xml_parts.values()))
        groups = {name_of(shape): shape for shape in self.shapes.values()
                  if shape.get("Type") == "Group"}
        for required in ("EnvironmentModule", "AgentStack", "AgentN", "Agent2", "Agent1"):
            self.assertIn(required, groups)
            self.assertTrue(groups[required].findall("v:Shapes/v:Shape", NS))
        agent_stack_children = {name_of(shape) for shape in groups["AgentStack"].findall("v:Shapes/v:Shape", NS)}
        self.assertTrue({"AgentN", "Agent2", "Agent1"}.issubset(agent_stack_children))
        for shape in self.shapes.values():
            self.assertNotEqual(shape.get("Type"), "Foreign")
        self.assertEqual(len(self.texts), 11)

    def test_exact_source_text_and_agent_identities_are_preserved(self):
        self.assertEqual(Counter(self.texts.values()), EXPECTED_TEXT)
        for identity in ("智能体N", "智能体2", "智能体1"):
            self.assertIn(identity, self.texts.values())

    def test_no_workflow_numbers_are_added(self):
        for text in self.texts.values():
            self.assertFalse(re.search(r"[①-⑳]|^\d+[.、)）]?", text), text)

    def test_grayscale_colors_and_white_canvas(self):
        color_cells = {"LineColor", "FillForegnd", "FillBkgnd", "Color",
                       "ShdwForegnd", "ShdwBkgnd", "TextBkgnd"}
        checked = 0
        whites = 0
        for shape in self.shapes.values():
            cells = shape.findall("v:Cell", NS) + shape.findall("v:Section/v:Row/v:Cell", NS)
            for cell in cells:
                if cell.get("N") not in color_cells:
                    continue
                for color in colors_of(cell):
                    checked += 1
                    self.assertEqual(len(set(color)), 1,
                                     f"Non-gray color {color} on shape {shape.get('ID')}")
                    if cell.get("N") == "FillForegnd" and color == (255, 255, 255):
                        whites += 1
        self.assertGreater(checked, 20)
        self.assertGreater(whites, 0)

    def test_chinese_and_latin_fonts_are_simsun_and_times(self):
        document = self.xml_parts["visio/document.xml"]
        face_elements = document.findall(".//v:FaceName", NS)
        names = {face.get("NameU", face.get("Name", "")) for face in face_elements}
        faces = {face.get("ID"): face.get("NameU", face.get("Name", ""))
                 for face in face_elements if face.get("ID") is not None}
        self.assertIn("Times New Roman", names)
        self.assertTrue(names.intersection({"宋体", "SimSun"}))
        for identifier, text in self.texts.items():
            rows = effective_character_rows(self.shapes[identifier])
            self.assertTrue(rows, f"Missing explicit font settings for {text}")
            for row in rows.values():
                row_fonts = {}
                for cell_name in ("Font", "AsianFont"):
                    cell = row.get(cell_name)
                    self.assertIsNotNone(cell, f"Missing {cell_name} for {text}")
                    formula = re.search(r'FONT\("([^"]+)"\)', cell.get("F", ""))
                    row_fonts[cell_name] = (
                        formula.group(1) if formula
                        else faces.get(cell.get("V"), cell.get("V", ""))
                    )
                self.assertEqual(row_fonts["Font"], "Times New Roman", text)
                self.assertIn(row_fonts["AsianFont"], {"宋体", "SimSun"}, text)

    def test_math_indices_are_native_subscripts_and_letters_are_italic(self):
        named = {name_of(shape): shape for shape in self.shapes.values()}
        for shape_name, token, subscript_index in (
            ("LocalObservation", "oi(t)", 1),
            ("ActionProposal", "ai(t)", 1),
            ("CentralizedTraining", "st", 1),
            ("CentralizedTraining", "rt", 1),
        ):
            with self.subTest(shape=shape_name, token=token):
                self.assertIn(shape_name, named)
                shape = named[shape_name]
                sequence = character_sequence(shape)
                text = "".join(char for char, _ in sequence)
                start = text.find(token)
                self.assertGreaterEqual(start, 0)
                rows = effective_character_rows(shape)
                index_row = rows[sequence[start + subscript_index][1]]
                self.assertEqual(int(float(index_row["Pos"].get("V"))), 2,
                                 "Mathematical index must be a native Visio subscript")
                for offset, letter in enumerate(token):
                    if not letter.isalpha():
                        continue
                    row = rows[sequence[start + offset][1]]
                    self.assertTrue(int(float(row["Style"].get("V"))) & 2,
                                    f"Mathematical letter {letter!r} should be italic")

    def test_six_directed_glued_edges_preserve_execution_and_training_paths(self):
        self.assertEqual(len(self.connections), 12)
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
        self.assertEqual(len(endpoints), 6)
        actual_edges = Counter()
        for connector, endpoint in endpoints.items():
            self.assertEqual(set(endpoint), {"BeginX", "EndX"})
            source = name_of(self.shapes[endpoint["BeginX"]])
            target = name_of(self.shapes[endpoint["EndX"]])
            cells = cells_of(self.shapes[connector])
            line_pattern = int(float(cells.get("LinePattern", ET.Element("Cell", V="1")).get("V")))
            self.assertGreater(line_pattern, 0)
            actual_edges[source, target, line_pattern != 1] += 1
            self.assertGreater(int(float(cells["EndArrow"].get("V"))), 0)
            self.assertEqual(int(float(cells.get("BeginArrow", ET.Element("Cell", V="0")).get("V"))), 0)
        self.assertEqual(actual_edges, EXPECTED_EDGES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
