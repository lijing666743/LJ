"""Localize the accepted per-scene D/Shared empirical distributions."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from src.analysis.shared_dual_path_chinese_figures import ACCEPTANCE, ROOT, RUN, SEEDS, SOURCE
from src.analysis.shared_on44_evaluation_report import METRICS, draw_figure
from src.artifacts import atomic_write_bytes_group

SCENES = SOURCE.with_name("paired_scenes.csv")
OUTPUT = ROOT / "plots" / RUN / "frozen_comparison/chinese_ecdf"
NOTE = ROOT / "sections/results/20261105_SHARED_DUAL_PATH_CHINESE_ECDF.md"
LABELS = (
    ("任务完成率差", "完成率差（百分点）", "正值表示共享完成率更高"),
    ("单位完成任务能耗差", "单位完成能耗差（焦耳/个）", "负值表示共享单位完成能耗更低"),
    ("完成加权端到端时延差", "完成加权时延差（毫秒）", "负值表示共享完成加权时延更短"),
)


def accepted_scenes():
    proof = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    if (proof["status"] != "PASS" or proof["training_seeds"] != list(SEEDS)
            or proof["paired_scene_rows"] != 60 or proof["network_updates"] != 0 or proof["training_calls"] != 0
            or hashlib.sha256(SCENES.read_bytes()).hexdigest() != proof["outputs_sha256"][str(SCENES.relative_to(ROOT))]):
        raise ValueError("Expected the accepted 60 paired scenes")
    with SCENES.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    identities = [(int(row["training_seed"]), int(row["scene_seed"])) for row in source]
    if identities != [(seed, scene) for seed in SEEDS for scene in range(2026103100, 2026103120)]:
        raise ValueError("Unexpected training seeds or development scenes")
    rows = []
    for original in source:
        row = {"training_seed": int(original["training_seed"])}
        for key, _, _ in METRICS:
            delta = float(original[f"delta_{key}"])
            recomputed = float(original[f"shared_{key}"]) - float(original[f"dual_{key}"])
            if not math.isclose(delta, recomputed, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Paired scene delta disagrees with original metrics: {key}")
            row[f"delta_{key}"] = delta
        rows.append(row)
    return rows


def localize(rows):
    from matplotlib.ticker import PercentFormatter

    figure = draw_figure(rows)
    figure.set_layout_engine(None)
    figure.set_size_inches(15.2, 5.65)
    figure.subplots_adjust(left=.078, right=.985, bottom=.315, top=.745, wspace=.23)
    figure.suptitle("共享与双路径的逐场景性能差值分布", y=.966, fontsize=22, weight="bold", color="#16263A")
    figure.text(.5, .889, "固定 40,000 步模型  ·  训练种子 42、43、44  ·  每个种子配对 20 个共同开发场景",
                ha="center", fontsize=11, color="#445569")
    for axis, (key, _, _), (title, xlabel, reading) in zip(figure.axes, METRICS, LABELS, strict=True):
        axis.get_legend().remove()
        axis.set_title(title, fontsize=13, weight="bold", pad=11)
        axis.set_xlabel(xlabel, labelpad=8, fontsize=12)
        axis.set_yticks(range(0, 101, 20))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.tick_params(labelsize=10)
        for line, seed in zip(axis.lines[1:], SEEDS, strict=True):
            values = sorted(row[f"delta_{key}"] for row in rows if row["training_seed"] == seed)
            if (list(line.get_xdata()) != [values[0], *values]
                    or list(line.get_ydata()) != list(range(0, 101, 5)) or line.get_drawstyle() != "steps-post"):
                raise ValueError(f"Staircase differs from accepted paired data: {key} seed{seed}")
            line.set_label(f"训练种子 {seed}")
        center = (axis.get_position().x0 + axis.get_position().x1) / 2
        figure.text(center, .168, reading, ha="center", fontsize=10, color="#16263A")
    figure.axes[0].set_ylabel("配对场景累计占比", fontsize=12)
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(.5, .857), ncol=3, frameon=False, fontsize=11)
    figure.text(.5, .10, "横轴是同一场景下的共享指标减双路径指标，竖虚线表示差值为零。",
                ha="center", fontsize=10, color="#445569")
    figure.text(.5, .055, "纵轴表示差值不超过当前横坐标的场景占比。每个场景贡献 5 个百分点，重合的台阶合并。",
                ha="center", fontsize=10, color="#445569")
    return figure


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from PIL import Image

    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    rows = accepted_scenes()
    fig = localize(rows)
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "shared-dual-path-chinese-ecdf"})
    artifacts = []
    for extension in ("png", "svg"):
        with io.BytesIO() as stream:
            fig.savefig(stream, format=extension, dpi=235, metadata={"Date": None} if extension == "svg" else None)
            data = stream.getvalue()
            if extension == "png":
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
            artifacts.append((OUTPUT / f"shared_dual_path_chinese_ecdf.{extension}", data))
    plt.close(fig)
    relative = "../../" + (OUTPUT / "shared_dual_path_chinese_ecdf").relative_to(ROOT).as_posix()
    seed42 = [row["delta_completion_pp"] for row in rows if row["training_seed"] == 42]
    lower = sum(value < 0 for value in seed42)
    ties = seed42.count(0)
    example = (f"左图训练种子 42 在零差值处为 {(lower + ties) / len(seed42):.0%}，"
               f"对应 {lower} 个场景共享完成率更低、{ties} 个场景持平。")
    note = (
        "# 共享与双路径的中文阶梯对照图\n\n"
        f"![逐场景性能差值分布]({relative}.png)\n\n"
        "横轴为同一场景的共享值减双路径值，三图依次以百分点、焦耳/个、毫秒表示。"
        "纵轴为同一训练种子下差值不超过横轴数值的场景累计占比。"
        f"{example}\n\n"
        "每条曲线使用固定 40k 模型的 20 个已验收配对场景，各场景在曲线中权重相同。"
        "单位完成能耗和时延随实际完成任务集合变化。整体任务完成率按任务数汇总，可查六模型实测汇总。\n\n"
        f"[PNG]({relative}.png) · [SVG]({relative}.svg) · "
        "[60 条配对场景 CSV](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/paired_scenes.csv)"
        " · [六模型实测汇总](../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/model_summary.csv)"
        " · [绘图脚本](../../src/analysis/shared_dual_path_chinese_ecdf.py)\n"
    )
    artifacts.append((NOTE, note.encode("utf-8")))
    atomic_write_bytes_group(artifacts, group_name="Chinese paired-scene stair-step distributions")
    print("PASS: 60 accepted paired scenes, 180 exact deltas, nine empirical staircase curves.")


if __name__ == "__main__":
    main()
