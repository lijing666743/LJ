"""Render Chinese grouped comparisons from the accepted six-model freeze."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from src.artifacts import atomic_write_bytes_group

ROOT = Path(__file__).resolve().parents[2]
RUN = "credit_evidence/20261104_shared_on44"
SOURCE = ROOT / "dashboard_logs" / RUN / "frozen_comparison/model_summary.csv"
ACCEPTANCE = ROOT / "metadata/audits" / RUN / "04_frozen_comparison_validation.json"
OUTPUT = ROOT / "plots" / RUN / "frozen_comparison/chinese_by_seed"
NOTE = ROOT / "sections/results/20261105_SHARED_DUAL_PATH_CHINESE_FIGURES.md"
SEEDS = (42, 43, 44)
SPECS = (
    ("01_completion", "任务完成率对照", "任务完成率（%）", "completion_pp", 100, 2,
     "纵轴为完成任务数占生成任务数的百分比，越高越好。"),
    ("02_energy_per_completion", "单位完成任务能耗对照", "单位完成任务能耗（J/个）", "energy_per_completion_j", .55, 4,
     "纵轴为总执行能耗除以完成任务数，单位是焦耳/个，越低越省。"),
    ("03_completion_weighted_delay", "完成任务端到端时延对照", "完成数加权时延（毫秒）", "completed_delay_ms", 450, 2,
     "纵轴为已完成任务的平均端到端时延，按各场景完成数加权，越低越短。"),
)


def accepted_rows():
    proof = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    source_key = str(SOURCE.relative_to(ROOT))
    if (proof["status"] != "PASS" or proof["training_seeds"] != list(SEEDS)
            or proof["new_frozen_episodes"] != 20 or proof["reused_frozen_episodes"] != 100
            or proof["paired_scene_rows"] != 60 or proof["network_updates"] != 0 or proof["training_calls"] != 0
            or hashlib.sha256(SOURCE.read_bytes()).hexdigest() != proof["outputs_sha256"][source_key]):
        raise ValueError("The accepted frozen summary or its source hash differs")
    rows = proof["model_summary"]
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        if list(csv.DictReader(stream)) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError("Frozen summary CSV differs from its acceptance record")
    expected = [(seed, f"{method}{seed}") for seed in SEEDS for method in ("D", "Shared")]
    if [(r["training_seed"], r["policy"]) for r in rows] != expected:
        raise ValueError("Expected exactly one accepted row for each model and training seed")
    for row in rows:
        if row["scenes"] != 20 or row["generated"] != 2373 or not 0 < row["completed"] <= row["generated"]:
            raise ValueError("Invalid accepted scene coverage or denominator")
        values = (100 * row["completed"] / row["generated"], row["total_energy_j"] / row["completed"],
                  1000 * row["completed_task_weighted_e2e_delay_s"])
        if not all(math.isclose(row[spec[3]], value, rel_tol=1e-12) for spec, value in zip(SPECS, values, strict=True)):
            raise ValueError("Accepted plotting values disagree with their definitions")
    return rows


def captions(rows):
    completion = [s["completed"] - d["completed"] for d, s in zip(rows[::2], rows[1::2], strict=True)]
    energy = [s["energy_per_completion_j"] - d["energy_per_completion_j"]
              for d, s in zip(rows[::2], rows[1::2], strict=True)]
    delay = [s["completed_delay_ms"] - d["completed_delay_ms"]
             for d, s in zip(rows[::2], rows[1::2], strict=True)]
    return (
        "完成数差（共享减双路径，种子 42、43、44）为 " + "、".join(f"{n:+d}" for n in completion) + " 个。",
        "共享减双路径（种子 42、43、44）为 " + "、".join(f"{n:+.4f}" for n in energy) + " J/个。",
        "共享减双路径（种子 42、43、44）为 " + "、".join(f"{n:+.2f}" for n in delay) + " 毫秒。",
    )


def render(rows, spec, reading):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator

    stem, title, ylabel, key, ymax, decimals, definition = spec
    fig, ax = plt.subplots(figsize=(9.1, 6.0))
    fig.subplots_adjust(left=.13, right=.965, bottom=.31, top=.77)
    fig.text(.13, .93, title, fontsize=20, weight="bold", color="#16263A")
    fig.text(.13, .875, "固定 40,000 步模型   |   20 个共同开发场景   |   每个模型面对 2,373 个任务",
             fontsize=10, color="#445569")
    for series, color, name, offset in (
        (rows[::2], "#D55E00", "双路径", -.18), (rows[1::2], "#0072B2", "共享", .18),
    ):
        values = [r[key] for r in series]
        if any(not 0 <= value < ymax for value in values):
            raise ValueError(f"Values outside the figure axis limits: {stem}")
        bars = ax.bar([i + offset for i in range(len(SEEDS))], values, width=.32, color=color, label=name)
        if [bar.get_height() for bar in bars] != values:
            raise ValueError(f"Rendered bars differ from the frozen metrics: {stem}")
        ax.bar_label(bars, labels=[f"{value:.{decimals}f}" for value in values], padding=4,
                     color="#16263A", fontsize=10)
    ax.set(xlabel="训练随机种子", ylabel=ylabel, xticks=range(len(SEEDS)), xticklabels=SEEDS, ylim=(0, ymax))
    ax.yaxis.set_major_locator(MultipleLocator({"01_completion": 20, "02_energy_per_completion": .1,
                                               "03_completion_weighted_delay": 100}[stem]))
    ax.grid(axis="y", color="#E0E6ED", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
    fig.text(.13, .191, "横轴为训练随机种子。每组两根柱使用同一批评估场景。", fontsize=10, color="#445569")
    fig.text(.13, .143, definition, fontsize=10, color="#445569")
    fig.text(.13, .095, reading.replace("-", "−"), fontsize=10, weight="bold", color="#16263A")
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from PIL import Image

    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                               "svg.fonttype": "path", "svg.hashsalt": "shared-dual-path-chinese"})
    rows = accepted_rows()
    artifacts = []
    note = [
        "# 双路径与共享的三训练种子性能对照", "",
        "每对固定 40k 模型使用相同的 20 个开发场景，每个模型面对 2,373 个生成任务。"
        "柱顶数字保留显示精度，柱高取验收汇总的原值。[六模型原始汇总 CSV]"
        "(../../dashboard_logs/credit_evidence/20261104_shared_on44/frozen_comparison/model_summary.csv)", "",
    ]
    for spec, reading in zip(SPECS, captions(rows), strict=True):
        stem, title, *_, definition = spec
        fig = render(rows, spec, reading)
        for suffix in ("png", "svg"):
            with io.BytesIO() as buffer:
                fig.savefig(buffer, format=suffix, dpi=230, metadata={"Date": None} if suffix == "svg" else None)
                data = buffer.getvalue()
                if suffix == "png":
                    with Image.open(io.BytesIO(data)) as png:
                        png.verify()
                artifacts.append((OUTPUT / f"{stem}.{suffix}", data))
        plt.close(fig)
        relative = "../../" + (OUTPUT / stem).relative_to(ROOT).as_posix()
        note.extend([f"## {title}", "", f"![{title}]({relative}.png)", "",
                     f"横轴为训练随机种子 42、43、44。{definition}{reading}", "",
                     f"[PNG]({relative}.png) · [SVG]({relative}.svg)", ""])
    note.extend([
        "两种模型完成的任务集合可能不同，能耗和时延与完成数一起解读。"
        "D43/44 为分段训练，Shared43/44 为一次性 40k 训练。[冻结比较验收]"
        "(../../metadata/audits/credit_evidence/20261104_shared_on44/04_frozen_comparison_validation.json)"
        " · [绘图脚本](../../src/analysis/shared_dual_path_chinese_figures.py)", "",
    ])
    artifacts.append((NOTE, "\n".join(note).encode("utf-8")))
    atomic_write_bytes_group(artifacts, group_name="Chinese frozen comparisons")
    print("PASS: 6 accepted models, 18 unchanged metric values, 3 Chinese PNG and SVG pairs.")


if __name__ == "__main__":
    main()
