"""Render the two retained learning figures from immutable saved evaluations.

No training, environment, checkpoint, optimizer, or model code is imported.
Run from the repository: python -m src.analysis.ablation_performance_figures
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("plots/ablations/performance_20261102/main")
AUDIT = Path("logs/analysis/ablation_performance_20261102")
REPORT = Path("sections/results/20261102_ABLATION_PERFORMANCE_FIGURES.md")
PLAN = Path("sections/planning/20261102_ABLATION_PERFORMANCE_FIGURE_PLAN.md")
PINNED = {
    "curves": ("dashboard_logs/ablations/review_20261102/verified_development_checkpoints.csv", "e5a19145d8dbf70f35e2898109d4bd47b236205b01f84d0719af15fd23e8095c"),
    "final9": ("dashboard_logs/ablations/review_20261102/development_final40k.csv", "bfb802364287709202bc2d150ab7c8f2a4c985ffe8f54a8514fc36a421cca2f4"),
    "credit6": ("dashboard_logs/credit_evidence/20261031_off43/Shared_ON_OFF_Uniform_seed42_43_final_40000.csv", "4ffdb7a3b15a058d5142bc396c90cd4e17d91f20303f22a4e69e0f3ea7df608d"),
    "scenes": ("dashboard_logs/ablations/review_20261102/shared_credit_per_scene.csv", "cf0a2dbef198ad50b1cb12208bba0bf12053975161c7417fda66ec3f197d8b82"),
}
STEPS = tuple(range(4000, 40001, 4000))
SCENES = tuple(range(2026103100, 2026103120))
CREDIT_IDS = tuple(f"{mode}{seed}" for seed in (42, 43) for mode in ("responsibility", "off", "uniform"))
# Retain the repository's existing method colors, rather than recoloring old IDs.
COLORS = {"D": "#D55E00", "D-Shared": "#0072B2", "D−Event": "#AA4499", "Shared−Event": "#56B4E9",
          "responsibility": "#0072B2", "off": "#67747E", "uniform": "#E69F00"}
METRICS = ("completion_ratio", "energy_per_completed_task_j", "completed_task_weighted_e2e_delay_s")
FACTORS = (100.0, 1.0, 1000.0)
Y_LABELS = ("On-time completion (%)", "Execution energy (J/completion)", "Completion-weighted E2E delay (ms)")
STEMS = ("01_backbone_learning", "02_event_q_learning")


def file_bytes(path: Path) -> bytes:
    """Read Windows long paths without changing their public relative identity."""
    path = path.resolve()
    return (Path("\\\\?\\" + str(path)) if len(str(path)) > 240 else path).read_bytes()


def sha256(path: Path) -> str:
    return hashlib.sha256(file_bytes(path)).hexdigest()


def integer(value: str) -> int:
    """Never round training/scene IDs through floating point."""
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"Expected an exact nonnegative integer: {value!r}")
    return int(value)


def number(value: str, *, nullable: bool = False) -> float | None:
    if value == "" and nullable:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite saved metric")
    return result


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-10)


def validate_metrics(row: dict) -> None:
    generated, completed = integer(row["generated"]), integer(row["completed"])
    if generated <= 0 or completed > generated:
        raise ValueError("Invalid task denominator")
    if not close(number(row["completion_ratio"]), completed / generated):
        raise ValueError("Completion ratio does not match saved counts")
    energy = number(row["total_energy_j"])
    if energy < 0:
        raise ValueError("Negative execution energy")
    per_completion = number(row["energy_per_completed_task_j"], nullable=True)
    delay = number(row["completed_task_weighted_e2e_delay_s"], nullable=True)
    if completed == 0:
        if per_completion is not None or delay is not None:
            raise ValueError("Zero completions must keep undefined metrics empty")
    elif per_completion is None or delay is None or delay < 0 or not close(per_completion, energy / completed):
        raise ValueError("Energy/completion or delay identity mismatch")


def select_curve(rows: list[dict], variant: str) -> list[dict]:
    selected = sorted((r for r in rows if r["variant"] == variant), key=lambda r: integer(r["training_steps"]))
    if tuple(integer(r["training_steps"]) for r in selected) != STEPS:
        raise ValueError(f"Missing, duplicate, or unsupported checkpoint: {variant}")
    for row in selected:
        validate_metrics(row)
        if integer(row["training_seed"]) != 42 or integer(row["generated"]) != 605 or row["evaluation_set"] != "development_1042_1046":
            raise ValueError("Do not mix seed sets or development denominators")
    return selected


def validate_credit(final_rows: list[dict], scene_rows: list[dict]) -> dict[str, dict]:
    if len(final_rows) != 6 or {r["variant"] for r in final_rows} != set(CREDIT_IDS) or len(scene_rows) != 120:
        raise ValueError("Expected six final models and 120 saved scene records")
    final = {r["variant"]: r for r in final_rows}
    scene_identity = {}
    for identity in CREDIT_IDS:
        row = final[identity]
        validate_metrics(row)
        part = sorted((s for s in scene_rows if s["variant"] == identity), key=lambda s: integer(s["evaluation_seed"]))
        if tuple(integer(s["evaluation_seed"]) for s in part) != SCENES or integer(row["evaluation_scenes"]) != 20:
            raise ValueError("Scene coverage or duplicate record mismatch")
        done, generated, energy, weighted_delay = 0, 0, 0.0, 0.0
        for scene in part:
            if integer(scene["training_seed"]) != int(identity[-2:]):
                raise ValueError("Training seed identity mismatch")
            gen, count = integer(scene["generated"]), integer(scene["completed"])
            if gen != count + integer(scene["expired"]) + integer(scene["truncated"]):
                raise ValueError("Scene task conservation mismatch")
            if not close(number(scene["completion_ratio"]), count / gen):
                raise ValueError("Scene completion count mismatch")
            joules = number(scene["total_energy_j"])
            if not close(joules, number(scene["cpu_energy_j"]) + number(scene["tx_energy_j"])):
                raise ValueError("Execution energy must be CPU plus TX")
            key = integer(scene["evaluation_seed"])
            exogenous = (gen, scene["external_trace_sha256"])
            if not re.fullmatch(r"[0-9a-f]{64}", exogenous[1]) or scene_identity.setdefault(key, exogenous) != exogenous:
                raise ValueError("Common scene exogenous identity mismatch")
            done += count
            generated += gen
            energy += joules
            if count:
                weighted_delay += count * number(scene["completed_task_e2e_delay_s"])
        if generated != 2373 or generated != integer(row["generated"]) or done != integer(row["completed"]):
            raise ValueError("Pooled task counts mismatch")
        for key, value in (("total_energy_j", energy), ("energy_per_completed_task_j", energy / done),
                           ("completed_task_weighted_e2e_delay_s", weighted_delay / done)):
            if not close(number(row[key]), value):
                raise ValueError(f"Pooled {key} mismatch; do not average scene ratios")
        for key in ("expired", "truncated"):
            if integer(row[key]) != sum(integer(s[key]) for s in part):
                raise ValueError("Pooled task outcome mismatch")
    return final


def load_sources(root: Path = ROOT) -> tuple[dict, dict]:
    data, hashes = {}, {}
    for key, (relative, expected) in PINNED.items():
        raw = file_bytes(root / relative)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Saved scientific CSV changed; inspect instead of redrawing: {relative}")
        hashes[relative] = actual
        data[key] = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if len(data["curves"]) != 76 or len(data["final9"]) != 9:
        raise ValueError("Development table coverage changed")
    # Preserve every row, including zero completion; do not filter early points.
    for row in data["curves"]:
        validate_metrics(row)
    for variant in ("D", "D-Shared", "D−Event", "Shared−Event"):
        select_curve(data["curves"], variant)
    for row in data["final9"]:
        validate_metrics(row)
        matches = [r for r in data["curves"] if r["variant"] == row["variant"] and integer(r["training_steps"]) == 40000]
        if len(matches) != 1 or matches[0] != row:
            raise ValueError("Final40k table does not exactly match its checkpoint row")
    data["credit"] = validate_credit(data["credit6"], data["scenes"])
    return data, hashes


def verify_existing_provenance(root: Path = ROOT) -> int:
    receipt = root / "logs/analysis/ablation_review_20261102/data_validation.json"
    saved = json.loads(file_bytes(receipt))
    for relative, expected in saved["source_sha256"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Earlier raw-data/config/receipt provenance changed: {relative}")
    return len(saved["source_sha256"])


def setup_style() -> None:
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "axes.unicode_minus": False, "svg.fonttype": "none", "svg.hashsalt": "ablation-performance-20261102",
        "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white"})


def decorate_axis(ax) -> None:
    ax.grid(axis="y", color="#DEE4EA", linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.7)


def curve_trace(ax, rows: list[dict], variant: str, metric: str, scale: float, label: str, marker: str, linestyle: str) -> dict:
    selected = select_curve(rows, variant)
    x = [integer(r["training_steps"]) / 1000 for r in selected]
    y = [None if r[metric] == "" else number(r[metric]) * scale for r in selected]
    artist, = ax.plot(x, y, color=COLORS[variant], marker=marker, markersize=5,
        markeredgewidth=.9, markerfacecolor="white" if linestyle == "--" else COLORS[variant],
        linewidth=1.8, linestyle=linestyle, label=label, clip_on=False)
    artist.set_gid("saved-curve-" + variant.replace("−", "minus-") + "-" + metric)
    ax.set_xlim(3.2, 40.8)
    ax.set_xticks([4, 8, 16, 24, 32, 40])
    ax.set_xlabel("Training steps (thousands)")
    return {"variant": variant, "training_seed": 42, "metric": metric, "scale": scale,
        "x_training_steps": list(STEPS), "display_y": y, "source_records": [r["source_records"] for r in selected]}


def backbone_figure(data: dict) -> tuple:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.65))
    fig.subplots_adjust(left=.067, right=.985, bottom=.235, top=.78, wspace=.39)
    panels = []
    for i, (ax, metric, scale, title) in enumerate(zip(axes, METRICS, FACTORS,
            ("(a) Completion rate", "(b) Energy per completion", "(c) Completion-weighted delay"))):
        traces = [curve_trace(ax, data["curves"], v, metric, scale, label, marker, "-")
            for v, label, marker in (("D", "D (dual path)", "o"), ("D-Shared", "D-Shared", "s"))]
        ax.set_title(title, loc="left", pad=11)
        ax.set_ylabel(Y_LABELS[i])
        ax.set_ylim(*((0, 100), (.38, .69), (300, 660))[i])
        decorate_axis(ax)
        panels.append({"metric": metric, "traces": traces, "y_limits": list(ax.get_ylim())})
    axes[0].yaxis.set_major_locator(MultipleLocator(20))
    axes[1].yaxis.set_major_locator(MultipleLocator(.05))
    fig.suptitle("Backbone comparison", y=.98, fontsize=14, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, .925), ncol=2, frameon=False)
    fig.text(.067, .055, "Training seed 42 | N=4 | 5 development scenarios | 605 generated tasks/checkpoint | 500 slots/scenario\n"
             "Saved frozen evaluations only; no smoothing. Energy and delay use local y-ranges.", fontsize=9, color="#4B5563", linespacing=1.7)
    return fig, {"name": STEMS[0], "kind": "learning_curves", "panels": panels, "generated_per_checkpoint": 605, "training_seeds": [42]}


def event_figure(data: dict) -> tuple:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.65), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.235, top=.79, wspace=.18)
    panels = []
    for ax, title, on, off in ((axes[0], "(a) Dual-path backbone", "D", "D−Event"),
                                (axes[1], "(b) Shared backbone", "D-Shared", "Shared−Event")):
        traces = [curve_trace(ax, data["curves"], v, "completion_ratio", 100, label, marker, linestyle)
            for v, label, marker, linestyle in ((on, "Event-Q ON", "o", "-"), (off, "Event-Q OFF", "s", "--"))]
        ax.set_title(title, loc="left", pad=11)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=2)
        decorate_axis(ax)
        panels.append({"metric": "completion_ratio", "traces": traces, "y_limits": list(ax.get_ylim())})
    axes[0].set_ylabel(Y_LABELS[0])
    fig.suptitle("Event-Q auxiliary supervision", y=.98, fontsize=14, fontweight="bold")
    fig.text(.075, .055, "Training seed 42 | N=4 | 5 development scenarios | 605 generated tasks/checkpoint | 500 slots/scenario\n"
             "Only the event-Q auxiliary loss is disabled; this is not a whole-Route ablation.", fontsize=9, color="#4B5563", linespacing=1.7)
    return fig, {"name": STEMS[1], "kind": "learning_curves", "panels": panels, "generated_per_checkpoint": 605, "training_seeds": [42]}


def check_layout(fig) -> list[dict]:
    """Fail on visible text outside the exported canvas; retain artist evidence."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    checks = []
    for item in fig.findobj(matplotlib.text.Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        extent = item.get_window_extent(renderer)
        # Locators can contain ticks outside an axis; they are clipped by the axis.
        if item.axes and item in item.axes.get_yticklabels() + item.axes.get_xticklabels():
            if extent.x1 < item.axes.bbox.x0 - 75 or extent.x0 > item.axes.bbox.x1 + 75:
                continue
        if extent.x0 < bounds.x0 - 1 or extent.y0 < bounds.y0 - 1 or extent.x1 > bounds.x1 + 1 or extent.y1 > bounds.y1 + 1:
            raise ValueError(f"Text leaves figure canvas: {item.get_text()}")
        checks.append({"text": item.get_text(), "bbox_pixels": [round(x, 2) for x in extent.bounds]})
    return checks


def encoded_figure(fig, suffix: str) -> bytes:
    stream = io.BytesIO()
    metadata = {"Creator": "LJ saved-evaluation figure renderer"}
    if suffix == "pdf":
        metadata.update({"CreationDate": datetime(2026, 11, 2, tzinfo=timezone.utc), "ModDate": None})
    elif suffix == "svg":
        metadata["Date"] = "2026-11-02"
    else:
        metadata = {"Software": "LJ saved-evaluation figure renderer"}
    fig.savefig(stream, format=suffix, dpi=450, facecolor="white", metadata=metadata)
    return stream.getvalue()


def write_exact(path: Path, payload: bytes) -> None:
    if path.exists():
        if file_bytes(path) != payload:
            raise FileExistsError(f"Refusing to replace a different existing artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def markdown_table(rows: list[dict], *, credit: bool = False) -> str:
    lines = ["| 配置 | 完成数/生成数 | 完成率（%） | 总执行能耗（J） | J/完成 | 完成数加权时延（ms） |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        name = row["variant"]
        if credit:
            name = {"responsibility": "Shared责任ON", "off": "Shared责任OFF", "uniform": "Shared均分TD"}[name[:-2]] + "，seed" + name[-2:]
        lines.append(f"| {name} | {row['completed']}/{row['generated']} | {number(row['completion_ratio'])*100:.2f} | "
            f"{number(row['total_energy_j']):.2f} | {number(row['energy_per_completed_task_j']):.4f} | "
            f"{number(row['completed_task_weighted_e2e_delay_s'])*1000:.2f} |")
    return "\n".join(lines)


def make_report(data: dict) -> str:
    lines = ["# 消融实验性能图首批交付（2026-11-02）", "",
        "按[绘图计划](../planning/20261102_ABLATION_PERFORMANCE_FIGURE_PLAN.md)及用户随后要求不保留终点点图的反馈，本批保留2组真实学习折线图、共5个子图，每组提供PNG/SVG/PDF。原F3点图导出已撤下，责任信用六模型结果改用表格与文字说明，不能补成学习曲线。未追加附录图、新训练或模型评估，也未恢复此前撤回的旧图。论文主方法仍待确定，本页不自动接入或修改冻结章节。", "",
        "所有点来自已保存的真实冻结评估；76个开发检查点、120条信用逐场景记录以及470份既有原始数据/配置/验收输入摘要已回核。未加载checkpoint，不补点、不平滑、不增加0步成绩、不挑最高中间点。", "",
        "## 图与图注", ""]
    captions = [
        ("F1 结构学习过程", "双路径D与共享D-Shared，训练seed42。横轴为真实训练步4k—40k，每条10个冻结点；N=4，每场景500时隙，同5个开发场景、每点605任务。三个子图分别为按时完成率、总CPU＋TX执行能耗/完成数、完成数加权端到端时延（ms）。不加单seed训练误差带；能耗和时延采用标明的局部纵轴。保留36k至40k回落：D为430→425，Shared为438→430。只支持当前结构候选比较，不证明共享结构普遍优越、等价或已经收敛。"),
        ("F2 事件Q辅助监督", "双路径与共享结构分别比较事件Q辅助优化ON/OFF。训练seed42，4k—40k各10点，场景和605分母与F1相同。关闭的仅为事件Q辅助损失，不是整个Route。双路径OFF在4k—24k较高，28k起ON较高；共享ON十点均较高。不得据终点写成事件Q全程加快学习。"),
    ]
    for stem, (title, caption) in zip(STEMS, captions):
        lines.extend([f"### {title}", "", " · ".join(f"[{ext.upper()}](../../{(OUTPUT / (stem+'.'+ext)).as_posix()})" for ext in ("png", "svg", "pdf")), "",
            f"![{title}](../../{(OUTPUT / (stem+'.png')).as_posix()})", "", caption, ""])
        if stem == STEMS[0]:
            lines.extend([
                "**子图(a)完成率解说：**两种结构在4k至8k之间均明显提高，后续仍有波动。固定40k时，D完成425/605（70.25%），Shared完成430/605（71.07%），共享多5个任务、约0.83个百分点。36k的成绩更高，但终点统一使用40k，不以最高中间点替代。", "",
                "**子图(b)单位完成能耗解说：**D由4k的0.4717降至40k的0.4291 J/完成；Shared由0.6507降至0.4245 J/完成，中间存在回升。终点共享数值略低；分母是各自完成数，不表示对同一批任务的能耗必然更低，也不包含飞行和训练GPU电耗。", "",
                "**子图(c)时延解说：**D由628.37ms变为415.48ms；Shared早期先上升、后段回落，40k为402.14ms，比D低约13.34ms。Shared并不是从4k开始持续下降；统计只覆盖完成任务，任务集合差异限制了因果解释。", "",
                "**整图判断：**共享结构在当前seed的40k三个指标上略有优势，值得继续作为候选比较；单训练seed不能证明稳定优势或收敛。", ""])
        else:
            lines.extend([
                "**子图(a)双路径解说：**关闭事件Q的组在4k—24k六个检查点完成率高于原D，28k后原D较高。40k时开启/关闭为425/410完成，即70.25%/67.77%，开启多15个任务、约2.48个百分点。结果表现为阶段差异，不能说事件Q全程更快。", "",
                "**子图(b)共享解说：**开启事件Q在十个保存点的完成率均高于关闭组。40k开启/关闭为430/410完成，即71.07%/67.77%，开启多20个任务、约3.31个百分点。关闭组4k真实完成数为0，图中保留该点，没有补成非零或删除。", "",
                "**整图判断：**当前seed的后期结果支持暂留事件Q辅助监督，但其早期作用依赖结构。没有关闭整个Route，也没有多seed稳定性证明；能耗和时延的终点取舍见下表。", ""])
    lines.extend(["## T1 全部九配置固定40k终点", "", "训练seed42、旧5个开发场景，每组605任务；双路径变体以D为参照，共享变体以D-Shared为参照。只显示四舍五入数值，源CSV未修改。", "", markdown_table(data["final9"]), "",
        "## 责任信用：改用六模型终点表与文字说明", "", "依用户反馈撤下原F3点图。本组只有最终40k的共同评估结果，没有各模型4k—36k的完整冻结性能轨迹，不画伪趋势线。这套数据每模型2373任务，不与上表合并分母或排名；20场景已参与方法选择，不能重命名为未见最终测试集。", "", markdown_table([data["credit"][k] for k in CREDIT_IDS], credit=True), "",
        "**结果解说：**责任ON相对OFF，在训练seed42、43分别多完成50、51个任务；相对均分TD分别多72、2个，特定责任标签优势尚未稳定复现。ON相对OFF的完成数加权时延分别高约2.20、6.58ms；seed43相对均分高约17.02ms，不能只谈完成率提高。Uniform保留个体辅助TD优化，不能称为OFF。两训练seed只作描述性证据，不标显著或等价。", "",
        "## 口径与来源", "", "完成率由总完成数/总生成数计算。J/完成使用全部任务执行的总CPU＋TX能耗/总按时完成数；不是逐场景比值的简单平均，也不是只计算完成任务自身能耗。时延只统计完成任务，按完成数加权，源秒数乘1000显示为ms。完成集合不同，总能耗和平均时延不能单独证明对同一批任务更快、更省电。", "",
        "完整开发表中的Shared−Event 4k为零完成；完成率0有效，单位完成能耗和时延保持空值。本批F2只使用该点真实完成率0。", "",
        "固定来源CSV（不再复制同一份CSV）：", ""])
    lines.extend(f"- [{Path(relative).name}](../../{relative})，SHA256 `{expected}`" for relative, expected in PINNED.values())
    lines.extend(["", "[可复现脚本](../../src/analysis/ablation_performance_figures.py) · [逐点绘图记录](../../logs/analysis/ablation_performance_20261102/figure_data.json) · [导出回执](../../logs/analysis/ablation_performance_20261102/render_receipt.json)", "",
        "重现命令：在仓库根目录运行 `D:/Miniconda/python.exe -m src.analysis.ablation_performance_figures`。脚本先核对固定SHA256、场景配对及汇总口径，再导出；已有交付核对一致时只读返回，不覆盖不同产物。", "",
        "配色沿用仓库已有D/Shared/Event/信用组身份，英文轴标签使用Arial，PNG为450dpi，SVG/PDF为矢量。未找到技能引用的共享风格库，因此未声称通过该库样式认证；使用已读的本地技能、现有项目配色及真实视觉检查。", "",
        "这2组折线图及终点表属于当前开发证据，不是最终未见测试或科研创新已成立的证明。附录、C/D背景图、压力/规模实验均未执行。", ""])
    return "\n".join(lines)


def main(root: Path = ROOT) -> None:
    data, hashes = load_sources(root)
    provenance_count = verify_existing_provenance(root)
    receipt_path = root / AUDIT / "render_receipt.json"
    script_hash = sha256(Path(__file__))
    if receipt_path.exists():
        previous = json.loads(file_bytes(receipt_path))
        if previous["script_sha256"] != script_hash or previous["source_sha256"] != hashes:
            raise ValueError("Renderer/source identity changed; preserve existing figures for review")
        for relative, expected in previous["output_sha256"].items():
            if sha256(root / relative) != expected:
                raise ValueError("An existing figure was changed; do not overwrite it")
        print(json.dumps({"status": "PASS_EXISTING_OUTPUTS_READ_ONLY", "figures": 2, "exports": 6}))
        return
    setup_style()
    payloads, contracts, layout = {}, [], {}
    for builder in (backbone_figure, event_figure):
        fig, contract = builder(data)
        layout[contract["name"]] = check_layout(fig)
        for suffix in ("png", "svg", "pdf"):
            payloads[OUTPUT / f"{contract['name']}.{suffix}"] = encoded_figure(fig, suffix)
        contracts.append(contract)
        plt.close(fig)
    figure_data = {"source_sha256": hashes, "figures": contracts, "units": dict(zip(METRICS, ("percent", "J/completion", "ms"))),
        "smoothing": "none", "interpolation": "straight segments between saved checkpoints only; no added samples",
        "uncertainty": "individual training seeds, no inferred bands or tests", "new_training_steps": 0,
        "models_loaded": 0, "new_model_evaluation_episodes": 0, "font": "Arial", "colors": COLORS}
    payloads[AUDIT / "figure_data.json"] = (json.dumps(figure_data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    payloads[AUDIT / "layout_checks.json"] = (json.dumps(layout, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    payloads[REPORT] = make_report(data).encode("utf-8")
    # Preflight every destination before writing any final asset.
    for relative, payload in payloads.items():
        if (root / relative).exists() and file_bytes(root / relative) != payload:
            raise FileExistsError(f"Preserve existing output: {relative}")
    if verify_existing_provenance(root) != provenance_count:
        raise ValueError("Scientific provenance changed while preparing figures")
    for relative, payload in payloads.items():
        write_exact(root / relative, payload)
    receipt = {"status": "PASS_DATA_AND_EXPORT_CHECKS_VISUAL_REVIEW_REQUIRED", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "src/analysis/ablation_performance_figures.py", "script_sha256": script_hash,
        "source_sha256": hashes, "unchanged_existing_scientific_inputs": provenance_count,
        "figure_groups": 2, "subpanels": 5, "exported_figure_files": 6, "dpi_png": 450,
        "output_sha256": {p.as_posix(): hashlib.sha256(b).hexdigest() for p, b in payloads.items()},
        "new_training_steps": 0, "models_loaded": 0, "new_model_evaluation_episodes": 0}
    write_exact(receipt_path, (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"status": receipt["status"], "figures": 2, "exports": 6, "raw_scientific_inputs_unchanged": provenance_count}))


if __name__ == "__main__":
    main()
