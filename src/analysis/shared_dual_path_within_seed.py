"""Overlay D and Shared measured staircases for each fixed training seed."""
from __future__ import annotations

import io
from pathlib import Path

from src.analysis.shared_dual_path_chinese_figures import ROOT, RUN, SEEDS, SOURCE, SPECS, accepted_rows
from src.analysis.shared_dual_path_scene_percentiles import RANKS, SCENES, SIDES, accepted_scenes, measured_values
from src.artifacts import atomic_write_bytes_group

OUTPUT = ROOT / "plots" / RUN / "frozen_comparison/within_seed"
NOTE = ROOT / "sections/results/20261105_SHARED_DUAL_PATH_WITHIN_SEED.md"
STYLES = (("#D55E00", "-"), ("#0072B2", "--"))


def metric_limits(rows):
    limits = {}
    for _, _, _, key, *_ in SPECS:
        values = [float(row[f"{side}_{key}"]) for row in rows for side, _ in SIDES]
        low, high = min(values), max(values)
        padding = .065 * (high - low)
        limits[key] = max(0, low - padding), min(100, high + padding) if key == "completion_pp" else high + padding
    return limits


def draw(rows, summaries, seed, limits):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.6))
    fig.subplots_adjust(left=.077, right=.975, bottom=.29, top=.74, wspace=.31)
    fig.suptitle(f"训练种子 {seed} 的双路径与共享对照", y=.966, fontsize=23, weight="bold", color="#16263A")
    fig.text(.5, .883, "固定 40,000 步模型  ·  同一批 20 个开发场景  ·  每条曲线包含 20 个实测场景值",
             ha="center", fontsize=11, color="#445569")
    for axis, spec in zip(axes, SPECS, strict=True):
        _, title, ylabel, key, _, digits, _ = spec
        axis.set(title=title.removesuffix("对照"), xlabel="场景百分位", ylabel=ylabel,
                 xlim=(0, 100), xticks=range(0, 101, 20), ylim=limits[key])
        axis.title.set_weight("bold")
        axis.title.set_fontsize(13)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if key == "completion_pp":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.grid(axis="y", color="#DCE4EC", linewidth=.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.axvline(50, color="#727D88", linestyle=":", linewidth=1, zorder=1)
        for (side, label), (color, style) in zip(SIDES, STYLES, strict=True):
            values = measured_values(rows, side, key, seed)
            if len(values) != 20:
                raise ValueError(f"Unexpected scene coverage: seed{seed} {side}")
            line, = axis.step(RANKS, [values[0], *values], where="pre", color=color, linestyle=style,
                              linewidth=2.2, label=label)
            if tuple(line.get_xdata()) != RANKS or list(line.get_ydata())[1:] != values:
                raise ValueError(f"Plotted values disagree with accepted data: seed{seed} {side} {key}")
        d, s = (row[key] for row in summaries if row["training_seed"] == seed)
        unit = {"completion_pp": "%", "energy_per_completion_j": " J/个", "completed_delay_ms": " 毫秒"}[key]
        pos = axis.get_position()
        fig.text((pos.x0 + pos.x1) / 2, .174, f"20 场景汇总   双路径 {d:.{digits}f}{unit}   共享 {s:.{digits}f}{unit}",
                 ha="center", fontsize=10, color="#16263A", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .854), ncol=2, frameon=False, fontsize=11)
    fig.text(.5, .106, "横轴为每个模型的场景实测值由低到高排序的位置，50% 虚线对应第 10 个值。",
             ha="center", fontsize=10, color="#445569")
    fig.text(.5, .057, "纵轴为实际指标。相同百分位可能来自不同场景，图下的全场景汇总与曲线读数采用不同口径。",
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
                               "svg.fonttype": "path", "svg.hashsalt": "shared-dual-path-within-seed"})
    rows, summaries = accepted_scenes(), accepted_rows()
    limits = metric_limits(rows)
    artifacts = []
    note = [
        "# 每个训练种子的双路径与共享对照", "",
        "每张图只比较同一训练种子下的两个固定 40k 模型。三张图使用同样的 20 个开发场景，"
        "每项指标的纵轴刻度在三张图之间一致。橙色实线为双路径，蓝色虚线为共享。", "",
        "横轴是场景百分位。每条曲线把该模型的 20 个实测值从低到高排序，50% 取第 10 个值。"
        "相同百分位可能来自不同场景。纵轴分别为任务完成率（%）、单位完成能耗（J/个）和完成加权端到端时延（毫秒）。", "",
    ]
    for seed in SEEDS:
        fig = draw(rows, summaries, seed, limits)
        stem = OUTPUT / f"seed_{seed}_dual_path_vs_shared"
        for suffix in ("png", "svg"):
            with io.BytesIO() as stream:
                fig.savefig(stream, format=suffix, dpi=235, metadata={"Date": None} if suffix == "svg" else None)
                data = stream.getvalue()
                if suffix == "png":
                    with Image.open(io.BytesIO(data)) as image:
                        image.verify()
                artifacts.append((stem.with_suffix(f".{suffix}"), data))
        plt.close(fig)
        relative = "../../" + stem.relative_to(ROOT).as_posix()
        note.extend([f"## 训练种子 {seed}", "", f"![双路径与共享在种子 {seed} 的实测对照]({relative}.png)", "",
                     f"[高清 PNG]({relative}.png) · [矢量 SVG]({relative}.svg)", ""])
    note.extend([
        "图下的完成率为总完成数除以总生成数，能耗为总执行能耗除以总完成数，时延按各场景完成数加权。"
        "能耗和时延会随实际完成任务集合变化。", "",
        f"[逐场景实测 CSV](../../{SCENES.relative_to(ROOT).as_posix()}) · "
        f"[六模型汇总 CSV](../../{SOURCE.relative_to(ROOT).as_posix()}) · "
        "[绘图脚本](../../src/analysis/shared_dual_path_within_seed.py)", "",
    ])
    artifacts.append((NOTE, "\n".join(note).encode("utf-8")))
    atomic_write_bytes_group(artifacts, group_name="Within-seed D and Shared staircase plots")
    print("PASS: three seed comparisons, 360 accepted scene values and 18 pooled summaries.")


if __name__ == "__main__":
    main()
