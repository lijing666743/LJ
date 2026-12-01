"""Render three supplementary ablation groups from saved frozen evaluations."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone

from . import ablation_performance_figures as base
from .ablation_review_20261030_data import validate_frozen_records
from .event_q_combined_20261103 import SERIES as EVENT_SERIES
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = base.ROOT
OUT = ROOT / "plots/ablations/performance_20261104/main"
LOG = ROOT / "logs/analysis/ablation_supplements_20261104"
TX = "D−TX-Pair"
RESPONSIBILITY = "D−Responsibility"
GROUPS = (
    ("03_event_q_energy_delay", "Event-Q ablation across backbones", EVENT_SERIES, (1, 2)),
    ("04_tx_pair_learning", "TX paired auxiliary loss | Dual-path backbone",
     (("D", "TX pair ON", "o", "-"), (TX, "TX pair OFF", "s", "--")), (0, 1, 2)),
    ("05_dual_responsibility_learning", "Responsibility TD auxiliary loss | Dual-path backbone",
     (("D", "Responsibility TD ON", "o", "-"), (RESPONSIBILITY, "Responsibility TD OFF", "s", "--")), (0, 1, 2)),
)
COLORS = {**base.COLORS, TX: "#007C7A", RESPONSIBILITY: "#007C7A"}
TITLES = ("On-time completion", "Energy per completion", "Completion-weighted delay")


def verified_curves() -> tuple[dict, dict, int]:
    """Recompute the saved metrics and bind each checkpoint to its JSONL hash."""
    relative, expected = base.PINNED["curves"]
    payload = base.file_bytes(ROOT / relative)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Saved checkpoint CSV hash mismatch")
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    inputs = {relative: expected}
    curves = {}
    count = 0
    variants = dict.fromkeys(variant for _, _, series, _ in GROUPS for variant, *_ in series)
    for variant in variants:
        curves[variant] = base.select_curve(rows, variant)
        for row in curves[variant]:
            source = (ROOT / row["source_records"]).resolve()
            if not source.is_relative_to(ROOT):
                raise ValueError("Source record escapes project root")
            raw = base.file_bytes(source)
            records = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
            summary = validate_frozen_records(records)
            for key in ("generated", "completed", "total_energy_j", *base.METRICS):
                actual = float(row[key]) if row[key] else None
                wanted = summary[key]
                if not (actual == wanted or (actual is not None and wanted is not None
                        and math.isclose(actual, wanted, rel_tol=0, abs_tol=1e-10))):
                    raise ValueError(f"Raw records disagree for {variant}, {row['training_steps']}, {key}")
            inputs[source.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
            count += len(records)
    return curves, inputs, count


def build_figure(title, series, metrics, curves):
    fig, axes = plt.subplots(1, len(metrics), figsize=(12.4, 4.9), squeeze=False)
    fig.subplots_adjust(left=.073, right=.985, bottom=.22, top=.74, wspace=.38)
    panels = []
    for panel_index, (ax, metric_index) in enumerate(zip(axes[0], metrics)):
        metric, factor = base.METRICS[metric_index], base.FACTORS[metric_index]
        traces = []
        for variant, label, marker, style in series:
            rows = curves[variant]
            steps = [int(row["training_steps"]) for row in rows]
            values = [float(row[metric]) * factor if row[metric] else None for row in rows]
            color = COLORS[variant]
            line, = ax.plot([step / 1000 for step in steps], values, label=label,
                            color=color, linestyle=style, marker=marker, markersize=5,
                            markerfacecolor=color if style == "-" else "white", linewidth=1.8,
                            clip_on=False)
            line.set_gid(f"saved-curve-{variant.replace('−', 'minus-')}-{metric}")
            traces.append({"variant": variant, "steps": steps, "values": values,
                           "source_records": [row["source_records"] for row in rows]})
        ax.set_title(f"({chr(97 + panel_index)}) {TITLES[metric_index]}", loc="left", pad=9)
        ax.set_xlabel("Training steps (thousands)")
        ax.set_ylabel(base.Y_LABELS[metric_index])
        ax.set_xlim(3.2, 40.8)
        ax.set_xticks([step / 1000 for step in base.STEPS])
        if metric_index == 0:
            ax.set_ylim(0, 100)
            ax.yaxis.set_major_locator(MultipleLocator(20))
        else:
            ax.margins(y=.12)
        base.decorate_axis(ax)
        panels.append({"metric": metric, "scale": factor, "y_limits": list(ax.get_ylim()), "traces": traces})
    fig.suptitle(title, y=.98, fontsize=14, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.53, .92), ncol=2, frameon=False, handlelength=2.5)
    detail = ("Shared OFF at 4k: 0 completions, both displayed metrics undefined."
              if len(series) == 4 else "Energy and delay use local y-ranges. Points are saved frozen evaluations.")
    fig.text(.073, .05, "Training seed 42 | N=4 | 5 development scenarios | 605 tasks/checkpoint | 500 slots/scenario\n"
             + detail, fontsize=9, color="#4B5563", linespacing=1.65)
    base.check_layout(fig)
    return fig, panels


def export(fig, suffix):
    stream = io.BytesIO()
    metadata = {"Creator": "LJ saved evaluation plots"}
    if suffix == "pdf":
        metadata["CreationDate"] = datetime(2026, 11, 4, tzinfo=timezone.utc)
        metadata["ModDate"] = None
    elif suffix == "svg":
        metadata["Date"] = "2026-11-04"
    else:
        metadata = {"Software": "LJ saved evaluation plots"}
    fig.savefig(stream, format=suffix, dpi=450, facecolor="white", metadata=metadata)
    return stream.getvalue()


def main() -> None:
    curves, inputs, raw_count = verified_curves()
    unchanged = base.verify_existing_provenance()
    base.setup_style()
    plt.rcParams["svg.hashsalt"] = "ablation-supplements-20261104"
    outputs, figures = {}, {}
    for name, title, series, metrics in GROUPS:
        fig, figures[name] = build_figure(title, series, metrics, curves)
        for suffix in ("png", "svg", "pdf"):
            outputs[OUT / f"{name}.{suffix}"] = export(fig, suffix)
        plt.close(fig)
    for path, payload in outputs.items():
        if path.exists() and base.file_bytes(path) != payload:
            raise FileExistsError(f"Preserve existing artifact: {path}")
    for path, expected in inputs.items():
        if base.sha256(ROOT / path) != expected:
            raise ValueError(f"Input changed while preparing figures: {path}")
    for path, payload in outputs.items():
        base.write_exact(path, payload)
    manifest = {"training_seed": 42, "evaluation_seeds": list(range(1042, 1047)),
                "generated_per_checkpoint": 605, "unique_variant_step_points": sum(map(len, curves.values())),
                "raw_method_scene_records": raw_count, "scientific_inputs_unchanged": unchanged,
                "input_sha256": inputs, "figures": figures,
                "output_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(payload).hexdigest()
                                  for path, payload in outputs.items()}}
    base.write_exact(LOG / "figure_data.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"groups": len(figures), "exports": len(outputs), "unique_checkpoints": manifest["unique_variant_step_points"],
                      "saved_method_scene_records": raw_count, "verified_prior_inputs": unchanged}))


if __name__ == "__main__":
    main()
