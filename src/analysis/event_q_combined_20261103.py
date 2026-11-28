"""Combine four saved Event-Q learning curves on one axis; execute no models."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from . import ablation_performance_figures as base
from .ablation_review_20261030_data import validate_frozen_records
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[2]
STEM = "02_event_q_combined"
OUT = Path("plots/ablations/performance_20261103/main")
LOG = Path("logs/analysis/event_q_combined_20261103")
REPORT = Path("sections/results/20261103_EVENT_Q_COMBINED.md")
SERIES = (
    ("D", "Dual-path | Event-Q ON", "o", "-"),
    ("D−Event", "Dual-path | Event-Q OFF", "s", "--"),
    ("D-Shared", "Shared | Event-Q ON", "^", "-"),
    ("Shared−Event", "Shared | Event-Q OFF", "D", "--"),
)


def load_verified_rows(root: Path = ROOT) -> tuple[list[dict], dict]:
    """Check each plotted count against its original frozen five-scene JSONL."""
    relative, expected = base.PINNED["curves"]
    raw = base.file_bytes(root / relative)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Saved source CSV changed; do not redraw")
    all_rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    rows, inputs, raw_records = [], {relative: expected}, 0
    for variant, _, _, _ in SERIES:
        for row in base.select_curve(all_rows, variant):
            source = (root / row["source_records"]).resolve()
            if not source.is_relative_to(root):
                raise ValueError("Source record escapes workspace")
            payload = base.file_bytes(source)
            records = [json.loads(line) for line in payload.decode("utf-8-sig").splitlines() if line.strip()]
            summary = validate_frozen_records(records)
            for field in ("generated", "completed", "completion_ratio", "total_energy_j",
                          "energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s"):
                actual = None if row[field] == "" else float(row[field])
                wanted = summary[field]
                if not ((actual is None and wanted is None) or
                        (actual is not None and wanted is not None and math.isclose(actual, wanted, rel_tol=0, abs_tol=1e-10))):
                    raise ValueError(f"Raw JSONL disagrees: {variant}/{row['training_steps']}/{field}")
            inputs[source.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
            rows.append(row)
            raw_records += len(records)
    if len(rows) != 40 or raw_records != 800:
        raise ValueError("Expected four ten-point series from 800 saved method-scene records")
    return rows, {"input_sha256": inputs, "plotted_checkpoints": 40, "raw_method_scene_records": raw_records,
                  "raw_learned_policy_scene_records": 200, "source_csv": relative}


def combined_figure(rows: list[dict]) -> tuple:
    base.setup_style()
    plt.rcParams["svg.hashsalt"] = "event-q-combined-20261103"
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    fig.subplots_adjust(left=.105, right=.97, bottom=.215, top=.73)
    traces = []
    for variant, label, marker, linestyle in SERIES:
        trace = base.curve_trace(ax, rows, variant, "completion_ratio", 100., label, marker, linestyle)
        traces.append(trace)
    ax.set_xticks([step / 1000 for step in base.STEPS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("On-time completion (%)")
    ax.yaxis.set_major_locator(MultipleLocator(20))
    base.decorate_axis(ax)
    fig.suptitle("Event-Q ablation across backbones", y=.975, fontsize=14, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.53, .925),
               ncol=2, frameon=False, handlelength=2.4, columnspacing=1.7, labelspacing=.8)
    fig.text(.105, .055,
        "Training seed 42 | N=4 | 5 development scenarios | 605 tasks/checkpoint\n"
        "10 saved checkpoints/curve | 500 slots/scenario | No smoothing",
        fontsize=9, color="#4B5563", linespacing=1.7)
    return fig, {"kind": "four_saved_learning_curves_one_axis", "training_seed": 42,
        "scene_seeds": list(range(1042, 1047)), "slots_per_scene": 500, "generated_per_checkpoint": 605,
        "x_unit": "thousands of real training steps", "y_unit": "percent",
        "y_limits": [0, 100], "traces": traces, "uncertainty": "single training seed; no uncertainty bands"}


def encode(fig, suffix: str) -> bytes:
    buffer = io.BytesIO()
    if suffix == "pdf":
        metadata = {"Creator": "LJ saved-data figure renderer", "CreationDate": datetime(2026, 11, 3, tzinfo=timezone.utc), "ModDate": None}
    elif suffix == "svg":
        metadata = {"Creator": "LJ saved-data figure renderer", "Date": "2026-11-03"}
    else:
        metadata = {"Software": "LJ saved-data figure renderer"}
    fig.savefig(buffer, format=suffix, dpi=450, facecolor="white", metadata=metadata)
    return buffer.getvalue()


def report_text(rows: list[dict]) -> str:
    table = ["| 真实训练步 | 双路径ON完成数 | 双路径OFF完成数 | 共享ON完成数 | 共享OFF完成数 |",
             "|---:|---:|---:|---:|---:|"]
    lookup = {(r["variant"], int(r["training_steps"])): r for r in rows}
    for step in base.STEPS:
        table.append("| " + " | ".join([str(step)] + [lookup[(v, step)]["completed"] for v, _, _, _ in SERIES]) + " |")
    relative, expected = base.PINNED["curves"]
    lines = ["# Event-Q四曲线同轴比较（2026-11-03）", "",
        "根据用户要求，将原先双路径/共享两个子图合并到同一个坐标轴。原分面图保留为历史版本，本次优先阅读合并版；数据、实验身份和冻结评估记录完全沿用，不新增训练或模型评估。", "",
        " · ".join(f"[{ext.upper()}](../../{(OUT / (STEM+'.'+ext)).as_posix()})" for ext in ("png", "svg", "pdf")), "",
        f"![Event-Q四曲线同轴图](../../{(OUT / (STEM+'.png')).as_posix()})", "",
        "## 中文解说", "",
        "横轴为4k、8k……40k真实训练步，纵轴为按时完成率。四条线分别对应双路径事件Q开启/关闭、共享事件Q开启/关闭；每条恰好10个已保存的冻结评估点。四组均为训练seed42、N=4，同五个开发场景1042—1046，每场景500时隙、每点605任务，因而可以合在同一坐标轴阅读。", "",
        "橙色实线圆点表示双路径ON，紫色虚线空方块表示双路径OFF；蓝色实线三角表示共享ON，浅蓝虚线空菱形表示共享OFF。颜色、线型和标记共同区分四组，保持真实坐标，不为避免重叠而移动任何数据点。", "",
        "**双路径：**OFF在4k—24k六个检查点完成率高于ON，28k后ON较高。40k时ON/OFF分别完成425/410个任务，对应70.25%/67.77%，ON多15个任务、约2.48个百分点。因此只能描述阶段差异，不能说开启事件Q全程更快。", "",
        "**共享结构：**ON在十个保存点均高于OFF；40k完成430/410个任务，对应71.07%/67.77%，ON多20个任务、约3.31个百分点。Shared−Event在4k的真实完成数为0，仍保留为0；没有删掉该点或补成非零。", "",
        "**四组一起看：**共享ON和双路径ON在后期较接近，40k为430与425，差5个任务；两个OFF在40k恰好都是410，图中终点重合反映真实相同数值，不做错位。D与Shared在36k后分别由430→425、438→430，回落均保留，不以更高的中间点代替终点。", "",
        "**结论边界：**这是单训练seed、开发场景下的描述性比较，没有统计显著性或稳定优越结论。开关只改变事件Q辅助优化，不是整个Route关闭。合图不会增加样本量，也不能替代多训练seed重复；原能耗与时延的取舍仍见原完整终点表。", "",
        "## 每个标记对应的真实完成数", "", "以下每个计数的生成分母均为605；图中只做计数/605×100的单位转换，无平滑、补点或新模型运行。", "", "\n".join(table), "",
        "## 数据与复现", "", f"[原汇总CSV](../../{relative})，固定SHA256 `{expected}`。四组40个检查点逐项回核各自原始JSONL，涉及800条方法×场景记录，其中学习策略200条；其余为同次保存的固定策略记录，不混入所画完成率。", "",
        "[逐点来源及SHA256](../../logs/analysis/event_q_combined_20261103/figure_data.json) · [生成回执](../../logs/analysis/event_q_combined_20261103/render_receipt.json) · [校验](../../metadata/audits/figure_rendering/20261103_event_q_combined/validation.json)", "",
        "[绘图源码](../../src/analysis/event_q_combined_20261103.py)，在仓库根目录运行 `D:/Miniconda/python.exe -m src.analysis.event_q_combined_20261103`。已有输出核对一致时只读返回；不同文件不覆盖。PNG为450dpi，SVG/PDF为矢量，未自动接入冻结论文章节。", "",
        "沿用项目现有Event-Q四组配色与Arial字体；技能引用的共享风格库此前未在指定路径找到，不声称已通过该库认证。图仅基于真实数据渲染。", ""]
    return "\n".join(lines)


def main(root: Path = ROOT) -> None:
    rows, provenance = load_verified_rows(root)
    unchanged = base.verify_existing_provenance(root)
    receipt_path = root / LOG / "render_receipt.json"
    identity = {"renderer": base.sha256(Path(__file__)), "shared_renderer": base.sha256(root / "src/analysis/ablation_performance_figures.py")}
    if receipt_path.exists():
        saved = json.loads(base.file_bytes(receipt_path))
        if saved["script_sha256"] != identity or saved["input_sha256"] != provenance["input_sha256"]:
            raise ValueError("Existing figure identity changed; preserve it for review")
        for path, expected in saved["output_sha256"].items():
            if base.sha256(root / path) != expected:
                raise ValueError("Existing output changed; do not overwrite")
        print(json.dumps({"status": "PASS_EXISTING_OUTPUTS_READ_ONLY", "curves": 4, "points": 40}))
        return
    fig, contract = combined_figure(rows)
    layout = base.check_layout(fig)
    outputs = {OUT / f"{STEM}.{ext}": encode(fig, ext) for ext in ("png", "svg", "pdf")}
    plt.close(fig)
    outputs[REPORT] = report_text(rows).encode("utf-8")
    manifest = {**provenance, "figure": contract, "script_sha256": identity, "new_training_steps": 0, "models_loaded": 0, "new_model_evaluations": 0}
    outputs[LOG / "figure_data.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    outputs[LOG / "layout_checks.json"] = (json.dumps(layout, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for path, payload in outputs.items():
        if (root / path).exists() and base.file_bytes(root / path) != payload:
            raise FileExistsError(f"Preserve existing output: {path}")
    if base.verify_existing_provenance(root) != unchanged:
        raise ValueError("Scientific provenance changed")
    for path, payload in outputs.items():
        base.write_exact(root / path, payload)
    receipt = {"status": "PASS_RAW_RECORDS_AND_EXPORTS_VISUAL_REVIEW_REQUIRED", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": identity, **provenance, "unchanged_existing_scientific_inputs": unchanged,
        "output_sha256": {p.as_posix(): hashlib.sha256(b).hexdigest() for p, b in outputs.items()},
        "new_training_steps": 0, "models_loaded": 0, "new_model_evaluations": 0}
    base.write_exact(receipt_path, (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"status": receipt["status"], "curves": 4, "points": 40, "exports": 3, "scientific_inputs_unchanged": unchanged}))


if __name__ == "__main__":
    main()
