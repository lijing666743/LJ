"""Draw three direct-metric line panels for the accepted D/Shared models."""
from __future__ import annotations

import io
from pathlib import Path

from src.analysis.shared_dual_path_chinese_figures import ROOT, RUN, SEEDS, SPECS, accepted_rows
from src.artifacts import atomic_write_bytes_group

OUTPUT = ROOT / "plots" / RUN / "frozen_comparison/chinese_seed_lines"
NOTE = ROOT / "sections/results/20261105_SHARED_DUAL_PATH_SEED_LINES.md"
STYLE = (
    ((68.5, 77), (70, 72, 74, 76), "%",
     "完成任务数占生成任务数的比例，越高越好。",
     "种子 42 共享更高，43 和 44 双路径更高。"),
    ((.412, .482), (.42, .44, .46, .48), "",
     "总执行能耗除以完成任务数，越低越省。",
     "三个种子中，共享的单位完成能耗均较低。"),
    ((355, 395), (360, 370, 380, 390), "",
     "按各场景完成数加权的时延，越低越短。",
     "三个种子中，双路径的完成加权时延均较低。"),
)


def draw(rows):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.7))
    fig.subplots_adjust(left=.065, right=.98, bottom=.28, top=.73, wspace=.32)
    fig.suptitle("双路径与共享结构的三训练种子性能对照", y=.965, fontsize=23, weight="bold", color="#16263A")
    fig.text(.5, .878, "固定 40,000 步模型  ·  20 个共同开发场景  ·  每个模型面对 2,373 个任务",
             ha="center", fontsize=12, color="#445569")
    for index, (ax, spec, style) in enumerate(zip(axes, SPECS, STYLE, strict=True)):
        _, title, ylabel, key, _, decimals, _ = spec
        limits, ticks, suffix, definition, reading = style
        series = ([row[key] for row in rows[::2]], [row[key] for row in rows[1::2]])
        for values, other, color, name, marker, linestyle in (
            (series[0], series[1], "#D55E00", "双路径", "o", "-"),
            (series[1], series[0], "#0072B2", "共享", "s", "--"),
        ):
            if not all(limits[0] < value < limits[1] for value in values):
                raise ValueError(f"Measured value falls outside the panel limits: {key}")
            plotted, = ax.plot(SEEDS, values, color=color, marker=marker, linestyle=linestyle,
                               linewidth=2.2, markersize=7, label=name)
            if tuple(plotted.get_xdata()) != SEEDS or list(plotted.get_ydata()) != values:
                raise ValueError(f"Plotted points differ from accepted metrics: {key}")
            for seed, value, counterpart in zip(SEEDS, values, other, strict=True):
                higher = value > counterpart
                ax.annotate(f"{value:.{decimals}f}{suffix}", (seed, value), xytext=(0, 9 if higher else -10),
                            textcoords="offset points", ha="center", va="bottom" if higher else "top",
                            color=color, fontsize=11)
        ax.set_title(f"（{chr(97 + index)}）{title.removesuffix('对照')}", fontsize=13, weight="bold", pad=11)
        ax.set(xlabel="训练随机种子", ylabel=ylabel, xticks=SEEDS, xlim=(41.72, 44.28),
               ylim=limits, yticks=ticks)
        if suffix:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", color="#DCE4EC", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=11)
        center = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(center, .17, definition, ha="center", fontsize=10, color="#445569")
        fig.text(center, .127, reading, ha="center", fontsize=10, weight="bold", color="#16263A")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .851),
               ncol=2, frameon=False, fontsize=11)
    fig.text(.5, .048, "连线用于对照三个独立训练种子。各面板纵轴按实测范围截取，能耗和时延需结合完成率解读。",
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
                               "svg.fonttype": "path", "svg.hashsalt": "shared-dual-path-seed-lines"})
    fig = draw(accepted_rows())
    artifacts = []
    for extension in ("png", "svg"):
        with io.BytesIO() as stream:
            fig.savefig(stream, format=extension, dpi=235, metadata={"Date": None} if extension == "svg" else None)
            data = stream.getvalue()
            if extension == "png":
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
            artifacts.append((OUTPUT / f"shared_dual_path_by_seed.{extension}", data))
    plt.close(fig)
    relative = "../../" + (OUTPUT / "shared_dual_path_by_seed").relative_to(ROOT).as_posix()
    note = (
        "# 双路径与共享结构的中文三联折线图\n\n"
        f"![三训练种子的冻结性能对照]({relative}.png)\n\n"
        "横轴为训练随机种子 42、43、44，连线用于对照三个独立训练的实测点。"
        "纵轴依次为任务完成率（%）、单位完成任务能耗（J/个）和完成数加权端到端时延（毫秒）。"
        "各面板按实测范围截取纵轴，六个模型均使用固定 40k 检查点及相同 20 个开发场景。\n\n"
        "此前的阶梯图纵轴为差值不超过横轴阈值的场景累计占比。"
        "本图左侧直接显示完成任务数除以生成任务数的百分比。"
        "例如 Shared42 完成 1,784 个、生成 2,373 个，对应 75.18%。\n\n"
        "单位完成能耗使用总 CPU 与传输能耗除以完成数，时延按各场景完成数加权。"
        "能耗和时延会随完成任务集合变化。D43/44 为分段训练，Shared43/44 为一次性 40k 训练。\n\n"
        f"[PNG]({relative}.png) · [SVG]({relative}.svg) · "
        "[实测数据 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/model_summary.csv)"
        " · [绘图脚本](../../src/analysis/shared_dual_path_seed_lines.py)\n"
    )
    artifacts.append((NOTE, note.encode("utf-8")))
    atomic_write_bytes_group(artifacts, group_name="Chinese per-seed frozen line comparison")
    print("PASS: three panels, six series, eighteen accepted values, PNG and SVG exported.")


if __name__ == "__main__":
    main()
