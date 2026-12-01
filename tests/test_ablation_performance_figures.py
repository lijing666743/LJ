"""Real saved-result regressions and invalid-input guards; no model execution."""
import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from matplotlib import pyplot as plt

from src.analysis import ablation_performance_figures as figures


@pytest.fixture(scope="module")
def saved():
    data, _ = figures.load_sources()
    return data


def test_saved_regression_uses_real_step_counts_and_40k_endpoint(saved):
    dual = figures.select_curve(saved["curves"], "D")
    shared = figures.select_curve(saved["curves"], "D-Shared")
    assert [int(r["completed"]) for r in dual] == [43, 352, 329, 384, 354, 395, 418, 423, 430, 425]
    assert [int(r["completed"]) for r in shared] == [81, 374, 368, 378, 386, 386, 413, 415, 438, 430]
    assert int(shared[-1]["training_steps"]) == 40000
    assert int(shared[-1]["completed"]) < int(shared[-2]["completed"])


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "wrong_seed", "wrong_denominator"])
def test_incompatible_checkpoints_cannot_be_silently_filtered(saved, invalid):
    rows = copy.deepcopy(saved["curves"])
    target = next(r for r in rows if r["variant"] == "D")
    if invalid == "missing":
        rows.remove(target)
    elif invalid == "duplicate":
        rows.append(copy.deepcopy(target))
    elif invalid == "wrong_seed":
        target["training_seed"] = "43"
    else:
        target["generated"] = "606"
    with pytest.raises(ValueError):
        figures.select_curve(rows, "D")


def test_integer_ids_never_pass_through_float():
    assert figures.integer("15990336029280568123") == 15990336029280568123
    for value in ("42.0", "4e4", "nan", "-1"):
        with pytest.raises(ValueError):
            figures.integer(value)


def test_zero_completion_metrics_stay_undefined(saved):
    row = copy.deepcopy(next(r for r in saved["curves"] if r["variant"] == "Shared−Event" and r["training_steps"] == "4000"))
    assert row["completed"] == "0" and row["energy_per_completed_task_j"] == ""
    figures.validate_metrics(row)
    row["energy_per_completed_task_j"] = "0"
    with pytest.raises(ValueError, match="undefined"):
        figures.validate_metrics(row)


def test_cross_seed_credit_comparisons_retain_mixed_results(saved):
    final = figures.validate_credit(saved["credit6"], saved["scenes"])
    for seed, off_difference, uniform_difference in ((42, 50, 72), (43, 51, 2)):
        on = int(final[f"responsibility{seed}"]["completed"])
        assert on - int(final[f"off{seed}"]["completed"]) == off_difference
        assert on - int(final[f"uniform{seed}"]["completed"]) == uniform_difference
    assert float(final["responsibility43"]["completed_task_weighted_e2e_delay_s"]) > float(final["uniform43"]["completed_task_weighted_e2e_delay_s"])


def test_mean_of_scene_delays_is_not_a_pooled_metric(saved):
    rows = copy.deepcopy(saved["credit6"])
    scenes = [r for r in saved["scenes"] if r["variant"] == "responsibility42"]
    wrong = sum(float(r["completed_task_e2e_delay_s"]) for r in scenes) / len(scenes)
    target = next(r for r in rows if r["variant"] == "responsibility42")
    assert abs(wrong - float(target["completed_task_weighted_e2e_delay_s"])) > 1e-6
    target["completed_task_weighted_e2e_delay_s"] = str(wrong)
    with pytest.raises(ValueError, match="Pooled"):
        figures.validate_credit(rows, saved["scenes"])


def test_equal_task_counts_cannot_replace_scene_pairing(saved):
    scenes = copy.deepcopy(saved["scenes"])
    scenes[-1]["external_trace_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exogenous identity"):
        figures.validate_credit(saved["credit6"], scenes)


def test_altered_source_is_rejected_before_plotting(tmp_path):
    # Explicit invalid unit-test bytes; never exported as research data.
    relative, _ = figures.PINNED["curves"]
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"explicit invalid unit fixture, not an experiment\n")
    with pytest.raises(ValueError, match="scientific CSV changed"):
        figures.load_sources(tmp_path)


def test_plot_artists_use_original_rates_and_exact_unit_conversion(saved):
    figures.setup_style()
    fig, _ = figures.backbone_figure(saved)
    try:
        assert len(fig.axes) == 3
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), np.array([43, 352, 329, 384, 354, 395, 418, 423, 430, 425]) / 605 * 100)
        assert fig.axes[1].lines[0].get_ydata()[-1] == pytest.approx(.42911026902012334)
        assert fig.axes[2].lines[0].get_ydata()[-1] == pytest.approx(415.4823529411765)
        assert len(fig.axes[0].lines[0].get_xdata()) == 10
        assert len(figures.check_layout(fig)) > 20
    finally:
        plt.close(fig)


def test_event_zero_is_plotted_and_early_reversal_is_preserved(saved):
    fig, _ = figures.event_figure(saved)
    try:
        assert fig.axes[1].lines[1].get_ydata()[0] == 0
        on, off = (line.get_ydata() for line in fig.axes[0].lines)
        assert all(off[i] > on[i] for i in range(6))
        assert all(on[i] > off[i] for i in range(6, 10))
        figures.check_layout(fig)
    finally:
        plt.close(fig)


def test_different_existing_outputs_cannot_be_overwritten(tmp_path):
    path = tmp_path / "explicit_unit_fixture.txt"
    figures.write_exact(path, b"original unit fixture")
    figures.write_exact(path, b"original unit fixture")
    with pytest.raises(FileExistsError):
        figures.write_exact(path, b"replacement unit fixture")
    assert path.read_bytes() == b"original unit fixture"


def test_vector_export_keeps_each_series_id_unique(saved):
    fig, _ = figures.backbone_figure(saved)
    try:
        document = ET.fromstring(figures.encoded_figure(fig, "svg"))
        identities = [element.attrib["id"] for element in document.iter() if "id" in element.attrib]
        assert len(identities) == len(set(identities))
        assert sum(identity.startswith("saved-curve-") for identity in identities) == 6
    finally:
        plt.close(fig)
