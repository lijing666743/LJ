"""Regress the merged chart against actual saved counts, not reconstructed pixels."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from src.analysis import event_q_combined_20261103 as figure
from matplotlib import pyplot as plt


EXPECTED = {
    "D": [43, 352, 329, 384, 354, 395, 418, 423, 430, 425],
    "D−Event": [293, 358, 379, 390, 392, 409, 394, 393, 425, 410],
    "D-Shared": [81, 374, 368, 378, 386, 386, 413, 415, 438, 430],
    "Shared−Event": [0, 151, 323, 336, 317, 348, 366, 376, 388, 410],
}


@pytest.fixture(scope="module")
def saved():
    return figure.load_verified_rows()


def test_raw_records_match_all_forty_original_counts(saved):
    rows, proof = saved
    for variant, counts in EXPECTED.items():
        selected = figure.base.select_curve(rows, variant)
        assert [int(r["completed"]) for r in selected] == counts
    assert proof["raw_method_scene_records"] == 800
    assert proof["raw_learned_policy_scene_records"] == 200
    assert len(proof["input_sha256"]) == 41


def test_single_axis_retains_true_coordinates_zero_and_equal_endpoints(saved):
    rows, _ = saved
    fig, _ = figure.combined_figure(rows)
    try:
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert len(ax.lines) == 4 and len(ax.collections) == 0
        for line, (variant, _, _, _) in zip(ax.lines, figure.SERIES):
            np.testing.assert_array_equal(line.get_xdata(), np.arange(4, 41, 4))
            np.testing.assert_allclose(line.get_ydata(), np.array(EXPECTED[variant]) / 605 * 100, rtol=0, atol=1e-12)
        assert ax.lines[3].get_ydata()[0] == 0
        assert ax.lines[1].get_xdata()[-1] == ax.lines[3].get_xdata()[-1] == 40
        assert ax.lines[1].get_ydata()[-1] == ax.lines[3].get_ydata()[-1]
        assert tuple(ax.get_ylim()) == (0, 100)
        figure.base.check_layout(fig)
    finally:
        plt.close(fig)


def test_vector_has_four_unique_saved_series_with_distinct_markers(saved):
    rows, _ = saved
    fig, _ = figure.combined_figure(rows)
    try:
        assert len({line.get_marker() for line in fig.axes[0].lines}) == 4
        assert [line.get_linestyle() for line in fig.axes[0].lines] == ["-", "--", "-", "--"]
        root = ET.fromstring(figure.encode(fig, "svg"))
        ids = [item.attrib["id"] for item in root.iter() if "id" in item.attrib]
        assert len(ids) == len(set(ids))
        assert sum(item.startswith("saved-curve-") for item in ids) == 4
    finally:
        plt.close(fig)


def test_explanation_preserves_reversal_and_no_invented_early_point(saved):
    rows, _ = saved
    text = figure.report_text(rows)
    assert "| 4000 | 43 | 293 | 81 | 0 |" in text
    assert "| 40000 | 425 | 410 | 430 | 410 |" in text
    assert "4k—24k" in text and "28k" in text
    assert "单训练seed" in text and "不做错位" in text
