"""Offline acceptance checks for the editable grayscale UAV service diagram.

Run with the standard library:
    python tests/test_uav_flow_grayscale_artifact.py

Set UAV_FLOW_VSDX to validate another saved copy of the same deliverable.
These checks complement, and do not replace, opening and inspecting the page
in Microsoft Visio.
"""

from __future__ import annotations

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
    ROOT
    / "plots"
    / "uav_service_flow_grayscale_20261029"
    / "多无人机协同卸载与服务流程_灰度可编辑版.vsdx"
)
ARTIFACT = Path(os.environ.get("UAV_FLOW_VSDX", str(DEFAULT_ARTIFACT)))
VISIO_NS = "http://schemas.microsoft.com/office/visio/2012/main"
NS = {"v": VISIO_NS}


def compact_text(value: str) -> str:
    """Ignore line breaks and spacing when checking the figure's meaning."""
    return re.sub(r"\s+", "", value)


def shape_text(shape: ET.Element) -> str:
    """Read a shape's own editable text, excluding text of child shapes."""
    element = shape.find("v:Text", NS)
    return "" if element is None else "".join(element.itertext()).strip()


def explicit_colors(cell: ET.Element) -> list[tuple[int, int, int]]:
    """Extract literal colors from visible ShapeSheet cells only."""
    colors = []
    value = cell.get("V", "")
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        colors.append(tuple(int(value[i : i + 2], 16) for i in (1, 3, 5)))
    formula = cell.get("F", "")
    for match in re.finditer(
        r"\bRGB\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",
        formula,
        re.IGNORECASE,
    ):
        colors.append(tuple(map(int, match.groups())))
    return colors


class GrayscaleVisioArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARTIFACT.is_file():
            raise FileNotFoundError(f"Visio deliverable has not been saved: {ARTIFACT}")
        with ZipFile(ARTIFACT) as package:
            bad_part = package.testzip()
            if bad_part is not None:
                raise AssertionError(f"Corrupt ZIP member: {bad_part}")
            cls.parts = {name: package.read(name) for name in package.namelist()}
        cls.xml_parts = {
            name: ET.fromstring(data)
            for name, data in cls.parts.items()
            if name.endswith((".xml", ".rels"))
        }
        cls.pages = {
            name: root
            for name, root in cls.xml_parts.items()
            if re.fullmatch(r"visio/pages/page\d+\.xml", name)
        }
        cls.texts = [
            shape_text(shape)
            for page in cls.pages.values()
            for shape in page.findall(".//v:Shape", NS)
            if shape_text(shape)
        ]
        cls.all_text = compact_text("\n".join(cls.texts))

    def test_complete_opc_package_and_relationship_targets(self):
        for required in (
            "[Content_Types].xml",
            "_rels/.rels",
            "visio/document.xml",
            "visio/pages/pages.xml",
        ):
            self.assertIn(required, self.xml_parts)
        self.assertEqual(len(self.pages), 1, "The figure should occupy one Visio page")
        for part_name, root in self.xml_parts.items():
            if not part_name.endswith(".rels"):
                continue
            base = "" if part_name == "_rels/.rels" else part_name.split("/_rels/")[0]
            for relationship in root:
                if relationship.get("TargetMode") == "External":
                    continue
                target = unquote(relationship.get("Target", "")).replace("\\", "/")
                resolved = (
                    posixpath.normpath(target.lstrip("/"))
                    if target.startswith("/")
                    else posixpath.normpath(posixpath.join(base, target))
                )
                self.assertIn(resolved, self.parts, f"Broken relationship in {part_name}")

    def test_diagram_is_native_editable_visio_content(self):
        shapes = [
            shape
            for page in self.pages.values()
            for shape in page.findall(".//v:Shape", NS)
        ]
        self.assertGreaterEqual(len(shapes), 35)
        self.assertGreaterEqual(len(self.texts), 25)
        self.assertTrue(
            any(page.findall(".//v:Connect", NS) for page in self.pages.values()),
            "The process must contain native glued connections",
        )
        self.assertFalse(
            any(root.findall(".//v:ForeignData", NS) for root in self.xml_parts.values()),
            "A native diagram must not be a flattened inserted image",
        )
        self.assertFalse(
            any(name.startswith("visio/media/") for name in self.parts),
            "The UAV icons and diagram must remain native shapes",
        )

    def test_visible_explicit_colors_are_grayscale(self):
        checked = 0
        color_cells = {
            "LineColor", "FillForegnd", "FillBkgnd", "Color",
            "ShdwForegnd", "ShdwBkgnd", "TextBkgnd",
        }
        for part_name, page in self.pages.items():
            for shape in page.findall(".//v:Shape", NS):
                for cell in shape.findall(".//v:Cell", NS):
                    if cell.get("N") not in color_cells:
                        continue
                    for channels in explicit_colors(cell):
                        checked += 1
                        self.assertEqual(
                            len(set(channels)), 1,
                            f"Chromatic color {channels} in {part_name}, shape {shape.get('ID')}",
                        )
        self.assertGreater(checked, 20, "Expected explicit gray colors on native shapes")

    def test_chinese_and_latin_fonts_are_simsun_and_times(self):
        document = self.xml_parts["visio/document.xml"]
        face_elements = document.findall(".//v:FaceName", NS)
        face_names = {face.get("NameU", face.get("Name", "")) for face in face_elements}
        faces = {
            face.get("ID"): face.get("NameU", face.get("Name", ""))
            for face in face_elements
            if face.get("ID") is not None
        }
        self.assertIn("Times New Roman", face_names)
        self.assertTrue(any(name in {"宋体", "SimSun"} for name in face_names))
        for page in self.pages.values():
            for shape in page.findall(".//v:Shape", NS):
                text = shape_text(shape)
                if not text:
                    continue
                rows = shape.findall("v:Section[@N='Character']/v:Row", NS)
                self.assertTrue(rows, f"Missing explicit font settings for {text!r}")
                latin_fonts = []
                chinese_fonts = []
                for row in rows:
                    for cell in row.findall("v:Cell", NS):
                        if cell.get("N") not in {"Font", "AsianFont"}:
                            continue
                        formula_name = re.search(r'FONT\("([^"]+)"\)', cell.get("F", ""))
                        name = (
                            formula_name.group(1) if formula_name
                            else faces.get(cell.get("V"), cell.get("V", ""))
                        )
                        if cell.get("N") == "Font":
                            latin_fonts.append(name)
                        else:
                            chinese_fonts.append(name)
                if re.search(r"[A-Za-z0-9]", text):
                    self.assertTrue(latin_fonts, f"Missing Latin font for {text!r}")
                    self.assertTrue(all(name == "Times New Roman" for name in latin_fonts), text)
                if re.search(r"[\u3400-\u9fff]", text):
                    self.assertTrue(chinese_fonts, f"Missing Chinese font for {text!r}")
                    self.assertTrue(all(name in {"宋体", "SimSun"} for name in chinese_fonts), text)

    def test_workflow_number_badges_are_removed(self):
        for text in self.texts:
            self.assertIsNone(
                re.fullmatch(r"[1-6①②③④⑤⑥]", compact_text(text)),
                f"A workflow step number remains: {text!r}",
            )
            self.assertFalse(re.search(r"[①②③④⑤⑥]", text), text)

    def test_routing_lifecycle_and_outcome_meaning_is_preserved(self):
        for token in (
            "UAV1", "UAV2", "UAV3", "UAV4", "Local", "Remote", "Defer",
            "本地", "未绑定", "已绑定", "传输中", "等待计算",
            "计算中", "按时完成", "超时", "回合末未完成",
        ):
            with self.subTest(token=token):
                self.assertIn(token, self.all_text)
        self.assertTrue(
            any(token in self.all_text for token in ("远端", "远程")),
            "The distinction between local and remote execution must remain explicit",
        )

    def test_all_glued_connector_endpoints_reference_existing_shapes(self):
        connection_count = 0
        for page in self.pages.values():
            ids = {shape.get("ID") for shape in page.findall(".//v:Shape", NS)}
            by_connector = {}
            for connection in page.findall(".//v:Connect", NS):
                connection_count += 1
                source = connection.get("FromSheet")
                target = connection.get("ToSheet")
                self.assertIn(source, ids)
                self.assertIn(target, ids)
                self.assertNotEqual(source, target)
                by_connector.setdefault(source, set()).add(connection.get("FromCell"))
            self.assertTrue(by_connector)
            for source, cells in by_connector.items():
                self.assertTrue(
                    {"BeginX", "EndX"}.issubset(cells),
                    f"Connector {source} has an unglued endpoint: {cells}",
                )
        self.assertGreaterEqual(connection_count, 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
