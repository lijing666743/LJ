"""Acceptance checks for the editable grayscale agent/environment loop.

Run with ``python -X utf8 tests/test_agent_environment_loop_grayscale_artifact.py``.
Set AGENT_ENVIRONMENT_LOOP_VSDX to validate another saved copy. The structural
checks complement visual inspection of the exported page.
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
    ROOT / "plots/agent_environment_loop_grayscale_20261029"
    / "无人机智能体与协同计算环境交互_灰度可编辑版.vsdx"
)
ARTIFACT = Path(os.environ.get("AGENT_ENVIRONMENT_LOOP_VSDX", str(DEFAULT_ARTIFACT)))
NS = {"v": "http://schemas.microsoft.com/office/visio/2012/main"}
EXPECTED_TEXT = {
    "UAVAgent": "无人机智能体依据局部观测历史决策",
    "CooperativeEnvironment": "协同计算环境任务服务、结算与状态更新",
    "NextObservationLabel": "下一观测oi(t+1)",
    "RewardLabel": "奖励rt（训练时）",
    "ActionProposalLabel": "动作提案ai(t)约束处理后执行",
}
EXPECTED_EDGES = Counter({
    ("NextObservationFeedback", "CooperativeEnvironment", "UAVAgent", False): 1,
    ("RewardFeedback", "CooperativeEnvironment", "UAVAgent", True): 1,
    ("ActionExecution", "UAVAgent", "CooperativeEnvironment", False): 1,
})


def text_of(shape: ET.Element) -> str:
    node = shape.find("v:Text", NS)
    return "" if node is None else re.sub(r"\s+", "", "".join(node.itertext()))


def name_of(shape: ET.Element) -> str:
    return shape.get("NameU", shape.get("Name", ""))


def cells_of(shape: ET.Element) -> dict[str, ET.Element]:
    return {cell.get("N"): cell for cell in shape.findall("v:Cell", NS)}


def effective_character_rows(shape: ET.Element) -> dict[str, dict[str, ET.Element]]:
    rows = {
        row.get("IX", "0"): {cell.get("N"): cell for cell in row.findall("v:Cell", NS)}
        for row in shape.findall("v:Section[@N='Character']/v:Row", NS)
    }
    base = rows.get("0", {})
    return {index: {**base, **row} for index, row in rows.items()}


def character_sequence(shape: ET.Element) -> list[tuple[str, str]]:
    """Pair each editable character with its native Character row index."""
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


class AgentEnvironmentGrayscaleVisioTests(unittest.TestCase):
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
        cls.named_shapes = {name_of(shape): shape for shape in cls.shapes.values()}
        cls.texts = {
            name_of(shape): text_of(shape) for shape in cls.shapes.values() if text_of(shape)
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

    def test_nine_native_objects_remain_editable_without_inserted_images(self):
        self.assertEqual(len(self.shapes), 9)
        self.assertEqual(len(self.named_shapes), 9)
        self.assertFalse(any(name.startswith("visio/media/") for name in self.parts))
        self.assertFalse(any(root.findall(".//v:ForeignData", NS)
                             for root in self.xml_parts.values()))
        for shape in self.shapes.values():
            self.assertNotIn(shape.get("Type"), {"Foreign", "Group"})
        self.assertEqual(set(self.named_shapes),
                         set(EXPECTED_TEXT) | {"Canvas", "NextObservationFeedback",
                                               "RewardFeedback", "ActionExecution"})

    def test_source_text_and_mathematical_symbols_are_preserved_exactly(self):
        self.assertEqual(self.texts, EXPECTED_TEXT)

    def test_no_workflow_step_numbers_are_added(self):
        for text in self.texts.values():
            self.assertFalse(re.search(r"[①-⑳]|^\d+[.、)）]?", text), text)

    def test_gray_strokes_and_fills_on_a_native_white_canvas(self):
        color_cells = {"LineColor", "FillForegnd", "FillBkgnd", "Color",
                       "ShdwForegnd", "ShdwBkgnd", "TextBkgnd"}
        checked = 0
        for shape in self.shapes.values():
            cells = shape.findall("v:Cell", NS) + shape.findall("v:Section/v:Row/v:Cell", NS)
            for cell in cells:
                if cell.get("N") not in color_cells:
                    continue
                for color in colors_of(cell):
                    checked += 1
                    self.assertEqual(len(set(color)), 1,
                                     f"Non-gray color {color} on shape {shape.get('ID')}")
        self.assertGreater(checked, 15)
        canvas = cells_of(self.named_shapes["Canvas"])
        self.assertIn((255, 255, 255), colors_of(canvas["FillForegnd"]))
        self.assertEqual(int(float(canvas["FillPattern"].get("V"))), 1)

    def test_all_text_uses_simsun_and_times_new_roman(self):
        document = self.xml_parts["visio/document.xml"]
        face_elements = document.findall(".//v:FaceName", NS)
        names = {face.get("NameU", face.get("Name", "")) for face in face_elements}
        faces = {face.get("ID"): face.get("NameU", face.get("Name", ""))
                 for face in face_elements if face.get("ID") is not None}
        self.assertIn("Times New Roman", names)
        self.assertTrue(names.intersection({"宋体", "SimSun"}))
        for shape_name, text in self.texts.items():
            rows = effective_character_rows(self.named_shapes[shape_name])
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

    def test_math_letters_are_italic_with_native_subscript_indices(self):
        for shape_name, token in (("NextObservationLabel", "oi(t+1)"),
                                  ("RewardLabel", "rt"),
                                  ("ActionProposalLabel", "ai(t)")):
            with self.subTest(shape=shape_name, token=token):
                shape = self.named_shapes[shape_name]
                sequence = character_sequence(shape)
                text = "".join(char for char, _ in sequence)
                start = text.find(token)
                self.assertGreaterEqual(start, 0)
                rows = effective_character_rows(shape)
                index_row = rows[sequence[start + 1][1]]
                self.assertEqual(int(float(index_row["Pos"].get("V"))), 2,
                                 "Mathematical index must be a native editable subscript")
                for offset, letter in enumerate(token):
                    if not letter.isalpha():
                        continue
                    row = rows[sequence[start + offset][1]]
                    self.assertTrue(int(float(row["Style"].get("V"))) & 2,
                                    f"Mathematical letter {letter!r} should be italic")

    def test_three_glued_edges_preserve_observation_action_and_training_reward(self):
        self.assertEqual(len(self.connections), 6)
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
        self.assertEqual(len(endpoints), 3)
        actual_edges = Counter()
        for connector, endpoint in endpoints.items():
            self.assertEqual(set(endpoint), {"BeginX", "EndX"})
            name = name_of(self.shapes[connector])
            source = name_of(self.shapes[endpoint["BeginX"]])
            target = name_of(self.shapes[endpoint["EndX"]])
            cells = cells_of(self.shapes[connector])
            line_pattern = int(float(cells.get("LinePattern", ET.Element("Cell", V="1")).get("V")))
            self.assertGreater(line_pattern, 0)
            actual_edges[name, source, target, line_pattern != 1] += 1
            self.assertGreater(int(float(cells["EndArrow"].get("V"))), 0)
            self.assertEqual(int(float(cells.get("BeginArrow", ET.Element("Cell", V="0")).get("V"))), 0)
        self.assertEqual(actual_edges, EXPECTED_EDGES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
