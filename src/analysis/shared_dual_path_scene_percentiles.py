"""Plot accepted per-scene metrics as three seed staircases per panel."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from src.analysis.shared_dual_path_chinese_figures import ACCEPTANCE, ROOT, RUN, SEEDS, SOURCE, SPECS
from src.artifacts import atomic_write_bytes_group

SCENES = SOURCE.with_name("paired_scenes.csv")
OUTPUT = ROOT / "plots" / RUN / "frozen_comparison/chinese_scene_percentiles"
NOTE = ROOT / "sections/results/20261105_SHARED_DUAL_PATH_SCENE_PERCENTILES.md"
STEM = "shared_dual_path_measured_percentiles"
RANKS = tuple(range(0, 101, 5))
SIDES = (("dual", "双路径"), ("shared", "共享"))


def accepted_scenes():
    proof = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    if (proof["status"] != "PASS" or proof["training_seeds"] != list(SEEDS)
            or proof["paired_scene_rows"] != 60 or proof["network_updates"] != 0 or proof["training_calls"] != 0
            or hashlib.sha256(SCENES.read_bytes()).hexdigest() != proof["outputs_sha256"][str(SCENES.relative_to(ROOT))]):
        raise ValueError("Expected the accepted 60 paired scenes")
    with SCENES.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [(int(r["training_seed"]), int(r["scene_seed"])) for r in rows] != [
            (seed, scene) for seed in SEEDS for scene in range(2026103100, 2026103120)]:
        raise ValueError("Unexpected training seeds or development scenes")
    for row in rows:
        generated = int(row["generated_each"])
        for side, _ in SIDES:
            done = int(row[f"{side}_completed"])
            if (not 0 < done <= generated
                    or not math.isclose(float(row[f"{side}_completion_pp"]), 100 * done / generated, abs_tol=1e-12)
                    or not math.isclose(float(row[f"{side}_energy_per_completion_j"]),
                                        float(row[f"{side}_energy_j"]) / done, abs_tol=1e-12)
                    or not math.isfinite(float(row[f"{side}_completed_delay_ms"]))):
                raise ValueError("Direct scene metrics disagree with accepted records")
    return rows


def measured_values(rows, side, metric, seed):
    return sorted(float(r[f"{side}_{metric}"]) for r in rows if int(r["training_seed"]) == seed)


def draw(rows):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.4), sharex=True, sharey="col")
    fig.subplots_adjust(left=.11, right=.982, bottom=.165, top=.785, hspace=.28, wspace=.28)
    fig.suptitle("双路径与共享结构的逐场景实测性能", y=.974, fontsize=23, weight="bold", color="#16263A")
    fig.text(.5, .918, "固定 40,000 步模型  ·  同一批 20 个开发场景  ·  每条曲线对应一个训练种子",
             ha="center", fontsize=11, color="#445569")
    for row_index, (side, name) in enumerate(SIDES):
        row_axes = axes[row_index]
        pos = row_axes[0].get_position()
        fig.text(.032, (pos.y0 + pos.y1) / 2, name, ha="center", va="center", rotation=90,
                 fontsize=15, weight="bold", color="#16263A")
        for axis, spec in zip(row_axes, SPECS, strict=True):
            _, title, ylabel, key, *_ = spec
            if row_index == 0:
                axis.set_title(title.removesuffix("对照"), fontsize=13, weight="bold", pad=10)
            axis.set_ylabel(ylabel, fontsize=10.5)
            axis.set(xlim=(0, 100), xticks=range(0, 101, 20))
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            if key == "completion_pp":
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            axis.tick_params(labelsize=9.5, labelbottom=True, labelleft=True)
            axis.grid(axis="y", color="#DCE4EC", linewidth=.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.axvline(50, color="#727D88", linestyle=":", linewidth=1, zorder=1)
            for seed, color, style in zip(SEEDS, ("#0072B2", "#D55E00", "#009E73"), ("-", "--", "-."), strict=True):
                values = measured_values(rows, side, key, seed)
                if len(values) != 20:
                    raise ValueError("Expected 20 accepted scene values for each staircase")
                plotted, = axis.step(RANKS, [values[0], *values], where="pre", color=color,
                                     linestyle=style, linewidth=1.8, label=f"训练种子 {seed}")
                if list(plotted.get_ydata())[1:] != values or tuple(plotted.get_xdata()) != RANKS:
                    raise ValueError("Plotted staircase differs from the accepted scene values")
            if row_index == 1:
                axis.set_xlabel("场景百分位", labelpad=6, fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .895), ncol=3, frameon=False, fontsize=11)
    fig.text(.5, .093, "横轴把每个模型的 20 个场景按该指标从低到高排列，50% 虚线对应第 10 个实测值。",
             ha="center", fontsize=10, color="#445569")
    fig.text(.5, .054, "纵轴是实测值。完成率越高越好，单位完成能耗和时延越低越好，后两项需结合完成率解读。",
             ha="center", fontsize=10, color="#445569")
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from PIL import Image

    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                               "svg.fonttype": "path", "svg.hashsalt": "shared-dual-path-scene-percentiles"})
    rows = accepted_scenes()
    fig = draw(rows)
    artifacts = []
    for extension in ("png", "svg"):
        with io.BytesIO() as stream:
            fig.savefig(stream, format=extension, dpi=235, metadata={"Date": None} if extension == "svg" else None)
            data = stream.getvalue()
            if extension == "png":
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
            artifacts.append((OUTPUT / f"{STEM}.{extension}", data))
    plt.close(fig)
    relative = "../../" + (OUTPUT / STEM).relative_to(ROOT).as_posix()
    p50 = [measured_values(rows, side, "completion_pp", 42)[9] for side, _ in SIDES]
    note = (
        "# 双路径与共享的逐场景实测性能阶梯图\n\n"
        f"![逐场景实测性能]({relative}.png)\n\n"
        "上排为双路径，下排为共享。每个小图中的三条曲线分别对应训练种子 42、43、44。"
        "两个结构采用相同 20 个开发场景和固定 40k 模型，每列使用相同纵轴刻度。\n\n"
        "横轴为场景百分位，先对同一模型的 20 个场景按当前指标从低到高排序，再取对应位置的实测值。"
        f"例如 50% 处取第 10 个实测值，种子 42 的完成率为双路径 {p50[0]:.2f}%、共享 {p50[1]:.2f}%。"
        "不同曲线在同一百分位可能对应不同场景。\n\n"
        "三列纵轴分别为任务完成率（%）、单位完成任务能耗（J/个）和完成任务端到端时延（毫秒）。"
        "场景百分位与按任务数汇总的指标口径不同。单位完成能耗和时延需结合完成率解读。\n\n"
        f"[PNG]({relative}.png) · [SVG]({relative}.svg) · "
        "[60 条配对场景 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/paired_scenes.csv)"
        " · [六模型实测汇总](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/model_summary.csv)"
        " · [绘图脚本](../../src/analysis/shared_dual_path_scene_percentiles.py)\n"
    )
    artifacts.append((NOTE, note.encode("utf-8")))
    atomic_write_bytes_group(artifacts, group_name="Chinese direct-metric scene percentiles")
    print("PASS: 60 accepted pairs, 360 measured values, 18 direct-metric staircases.")


if __name__ == "__main__":
    main()
