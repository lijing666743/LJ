"""Plot verified saved ablations, with no model or environment execution."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "dashboard_logs/ablations/review_20261030"
OUT = ROOT / "plots/ablations/review_20261030"
AUDIT = ROOT / "logs/analysis/ablation_review_20261030"
ORDER = ["D", "D-Shared", "D-LR", "D−Event", "Shared−Event", "D−TX-Pair",
         "D−Responsibility", "Shared−Responsibility"]
COLORS = {"D": "#D55E00", "D-Shared": "#0072B2", "D-LR": "#009E73",
          "D−Event": "#AA4499", "Shared−Event": "#56B4E9", "D−TX-Pair": "#6655AA",
          "D−Responsibility": "#448833", "Shared−Responsibility": "#CC79A7",
          "C": "#67747E", "C-Shared": "#0072B2"}
LABELS = {"D": "D（原双路径）", "D-Shared": "D-Shared（共享）", "D-LR": "D-LR（提高编码器LR）",
          **{x: x for x in ORDER[3:]}}
REFERENCES = {x: ("D-Shared" if x.startswith("Shared−") else "D") for x in ORDER[1:]}
INPUT_NAMES = ("final40k.csv", "full_verified_checkpoints.csv", "per_scene40k.csv",
    "component_effects.csv", "interactions.csv", "cancelled_C_partial.csv",
    "historical_AB_summary_only.csv", "baseline_seed_sensitivity.csv", "frozen_cpu_idle_diagnostic.csv")
METRICS = {"completion_ratio", "completed", "generated", "total_energy_j", "energy_per_completed_task_j",
           "completed_task_weighted_e2e_delay_s", "training_steps", "evaluation_seed", "training_seed"}
OUTPUTS = []


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as stream:
        result = list(csv.DictReader(stream))
    for row in result:
        for field in METRICS & row.keys():
            row[field] = None if row[field] == "" else float(row[field])
    return result


def style():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 11,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, name, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "svg", "pdf"):
        path = OUT / f"{name}.{suffix}"
        fig.savefig(path, dpi=180, facecolor="white")
        paths.append(path.relative_to(ROOT).as_posix())
    OUTPUTS.append({"name": name, "caption": caption, "paths": paths})
    plt.close(fig)


def axis_grid(ax, axis="x"):
    ax.grid(axis=axis, color="#E4E9ED", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)


def overview(final):
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), sharey=True)
    y = np.arange(len(ORDER))
    specs = [("completion_ratio", "完成率（%，越高越好）", 100, (0, 100)),
        ("total_energy_j", "总CPU＋TX执行能耗（J）", 1, (0, 207)),
        ("energy_per_completed_task_j", "总能耗 / 总完成数（J/完成，越低越好）", 1, (.409, .460)),
        ("completed_task_weighted_e2e_delay_s", "完成数加权时延（s，越低越好）", 1, (.391, .443))]
    for ax, (field, title, scale, limits) in zip(axes.flat, specs):
        values = [final[v][field] * scale for v in ORDER]
        if field in {"completion_ratio", "total_energy_j"}:
            ax.barh(y, values, color=[COLORS[v] for v in ORDER], height=.57, alpha=.9, zorder=3)
        else:
            for i, (v, value) in enumerate(zip(ORDER, values)):
                ax.scatter(value, i, color=COLORS[v], s=73, marker="D" if v.startswith("Shared") else "o", zorder=3)
        ax.axvline(final["D"][field] * scale, color="#666666", linestyle=":", linewidth=1)
        offset = (limits[1] - limits[0]) * .018
        for i, (v, value) in enumerate(zip(ORDER, values)):
            label = (f"{value:.2f}% ({int(final[v]['completed'])}/605)" if field == "completion_ratio" else
                f"{value:.3f}" if field == "total_energy_j" else f"{value:.6f}")
            ax.text(value + offset, i, label, va="center", fontsize=9.5)
        ax.set(yticks=y, yticklabels=[LABELS[v] for v in ORDER], xlim=limits, title=title)
        axis_grid(ax)
        ax.tick_params(axis="y", labelsize=10)
    axes[0, 0].invert_yaxis()
    fig.suptitle("图1  固定40k终点：原D与七个训练消融变体", fontsize=17, y=.97)
    fig.text(.09, .035, "训练seed42；五个相同开发场景1042–1046，合计605任务；无误差棒。虚线为原D。\n"
        "下排为点图，横轴采用局部刻度。总能耗需与完成数一起读，不能把少完成任务造成的低总能耗单独当优势。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.20, right=.975, top=.885, bottom=.14, wspace=.30, hspace=.38)
    save(fig, "01_fixed40k_overview", "相同40k、单训练seed终点对比；非统计显著性或总体最优证明。")


def matched_effects(final):
    comparisons = [("双路径 − 共享结构", "D", "D-Shared"),
        ("原legacy LR − 提高编码器LR", "D", "D-LR"),
        ("事件Q开启 − 关闭（双路径）", "D", "D−Event"),
        ("事件Q开启 − 关闭（共享）", "D-Shared", "Shared−Event"),
        ("TX成对监督开启 − 关闭（双路径）", "D", "D−TX-Pair"),
        ("责任TD开启 − 关闭（双路径）", "D", "D−Responsibility"),
        ("责任TD开启 − 关闭（共享）", "D-Shared", "Shared−Responsibility")]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.6), sharey=True)
    y = np.arange(len(comparisons))
    fields = [("completed", "完成数差（参照 − 对照；正值有利于参照）", "tasks"),
              ("energy_per_completed_task_j", "J/完成差（参照 − 对照；负值有利于参照）", "energy")]
    for ax, (field, title, kind) in zip(axes, fields):
        values = [final[a][field] - final[b][field] for _, a, b in comparisons]
        colors = ["#00856A" if (x >= 0 if kind == "tasks" else x <= 0) else "#C66B32" for x in values]
        ax.barh(y, values, color=colors, height=.55, zorder=3)
        ax.axvline(0, color="#555555", linewidth=.9)
        for i, value in enumerate(values):
            label = f"{value:+.0f}任务  ({value/605*100:+.2f}pp)" if kind == "tasks" else f"{value:+.6f}"
            off = 1.0 if kind == "tasks" else .00065
            # The long negative task label belongs in the empty positive area,
            # rather than extending into the y-axis comparison label.
            label_x = off if kind == "tasks" and value < 0 else value + math.copysign(off, value)
            label_ha = "left" if kind == "tasks" or value >= 0 else "right"
            ax.text(label_x, i, label, va="center", ha=label_ha, fontsize=10)
        ax.set(yticks=y, yticklabels=[x[0] for x in comparisons], title=title)
        ax.set_xlim((-13, 47) if kind == "tasks" else (-.033, .019))
        axis_grid(ax)
    axes[0].invert_yaxis()
    fig.suptitle("图2  用匹配参照判断贡献与代价", fontsize=17, y=.96)
    fig.text(.07, .05, "所有差值方向均写在左侧；前两行是结构/优化控制，不是单个损失开关。\n"
        "Shared−Event和Shared−Responsibility的参照为D-Shared；其余损失开关参照原D。pp为完成率百分点。\n"
        "绿色表示当前指标有利于左侧参照，橙色表示不利；单seed描述，不据此直接删除模块。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.32, right=.975, top=.84, bottom=.21, wspace=.38)
    save(fig, "02_matched_component_effects", "匹配参照的完成任务数和单位完成能耗差，避免把共享off与原D混比。")


def interactions(final):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.8), sharey=True)
    for ax, off_d, off_s, name in [(axes[0], "D−Event", "Shared−Event", "Route事件Q"),
                                   (axes[1], "D−Responsibility", "Shared−Responsibility", "责任TD")]:
        for architecture, on, off in [("双路径", "D", off_d), ("共享", "D-Shared", off_s)]:
            values = [final[off]["completed"], final[on]["completed"]]
            ax.plot([0, 1], values, color=COLORS[on], marker="o" if on == "D" else "s",
                markerfacecolor="white" if on == "D-Shared" else COLORS[on],
                linewidth=2.4, markersize=9, label=architecture, zorder=3)
            for x, value in enumerate(values):
                offset = (-18 if on == "D" else 12) if values[0] == 410 else (9 if on == "D-Shared" else -18)
                ax.annotate(str(int(value)), (x, value), xytext=(0, offset), textcoords="offset points",
                            ha="center", color=COLORS[on], fontsize=12)
        dual = final["D"]["completed"] - final[off_d]["completed"]
        shared = final["D-Shared"]["completed"] - final[off_s]["completed"]
        ax.set(title=f"{name}：双路径与共享的匹配四格", xticks=[0, 1], xticklabels=["监督关闭", "监督开启"],
               xlim=(-.2, 1.2), ylim=(401, 438), ylabel="完成任务数 / 605")
        ax.text(.5, .92, f"开启收益：双路径 +{dual:.0f}，共享 +{shared:.0f}\n收益差（双路径 − 共享）= {dual-shared:+.0f}",
                transform=ax.transAxes, va="top", ha="center", fontsize=11)
        axis_grid(ax, "y")
        ax.legend(loc="lower right", frameon=False)
    fig.suptitle("图3  两组交互：当前均未呈现双路径的更强正协同", fontsize=16, y=.965)
    fig.text(.08, .045, "固定40k、seed42；纵轴为局部刻度。横轴是实验开关，连线不是训练曲线。\n"
        "责任TD四格现已完整；收益差−12只描述本seed，不能称显著反协同。结构容量、记忆和原优化分工差异仍存在。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.08, right=.97, top=.84, bottom=.20, wspace=.21)
    save(fig, "03_structure_credit_interactions", "事件Q交互差−5、责任TD交互差−12；四格描述，不是纯参数隔离因果结论。")


def scene_differences(scenes):
    variants = ORDER[1:]
    lookup = {(r["variant"], int(r["evaluation_seed"])): r for r in scenes}
    seeds = list(range(1042, 1047))
    values = np.array([[lookup[v, s]["completed"] - lookup[REFERENCES[v], s]["completed"] for s in seeds] for v in variants])
    sums = values.sum(axis=1)
    vmax = max(1, int(np.abs(values).max()))
    fig = plt.figure(figsize=(14.7, 7.3))
    grid = fig.add_gridspec(1, 2, width_ratios=[4.4, 1.3], wspace=.15)
    ax, total = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    image = ax.imshow(values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(variants)):
        for j in range(len(seeds)):
            ax.text(j, i, f"{int(values[i,j]):+d}", ha="center", va="center", fontsize=13,
                color="white" if abs(values[i,j]) > vmax*.62 else "#222222")
    labels = [f"{v} − {REFERENCES[v]}" for v in variants]
    ax.set(yticks=range(len(variants)), yticklabels=labels, xticks=range(5),
        xticklabels=[str(x) for x in seeds], xlabel="开发评估场景seed（不是训练重复）", title="逐场景完成数差：对照 − 匹配参照")
    total.barh(range(len(variants)), sums, color=["#00856A" if x >= 0 else "#C66B32" for x in sums], height=.6)
    total.axvline(0, color="#777777", linewidth=.8)
    for i, value in enumerate(sums):
        total.text(value + math.copysign(1.2, value), i, f"{int(value):+d}", va="center",
            ha="left" if value >= 0 else "right", fontsize=11)
    total.set(ylim=ax.get_ylim(), yticks=[], xlim=(-45, 13), title="五场景合计", xlabel="任务数差")
    axis_grid(total)
    colorbar = fig.colorbar(image, ax=ax, fraction=.025, pad=.035)
    colorbar.set_label("任务数差：蓝色为对照完成更多")
    fig.suptitle("图4  总分背后的场景差异：增益并非每个场景都同向", fontsize=16, y=.97)
    fig.text(.07, .04, "每一列使用相同外部任务/信道轨迹；每行采用对应的结构匹配参照。\n"
        "例如共享责任TD开启−关闭的逐场景收益为−2、+5、−7、+10、+9，合计+15。五场景分解不等于跨训练seed稳定性。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.28, right=.965, top=.86, bottom=.22)
    save(fig, "04_per_scene_differences", "固定五开发场景的异质性分解；不能把合计正收益写成所有场景稳定有益。")


def learning_curves(rows):
    groups = [("结构与优化控制", ["D", "D-Shared", "D-LR"]),
        ("Route事件Q：早期取舍与固定40k终点", ["D", "D-Shared", "D−Event", "Shared−Event"]),
        ("双路径的TX与责任辅助监督", ["D", "D−TX-Pair", "D−Responsibility"]),
        ("责任四格：共享off只有40k单点", ["D", "D−Responsibility", "D-Shared", "Shared−Responsibility"])]
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.5), sharey=True)
    for ax, (title, variants) in zip(axes.flat, groups):
        for v in variants:
            points = sorted((r for r in rows if r["variant"] == v), key=lambda r: r["training_steps"])
            x, y = [r["training_steps"]/1000 for r in points], [r["completion_ratio"]*100 for r in points]
            if len(points) == 1:
                assert v == "Shared−Responsibility" and x == [40.0]
                ax.scatter(x, y, color=COLORS[v], marker="*", s=180, edgecolor="white", linewidth=.6, label=v, zorder=6)
            else:
                ax.plot(x, y, color=COLORS[v], marker="o" if v == "D" else "s", markersize=4.5,
                        linewidth=1.9, linestyle="-" if v in {"D", "D-Shared"} else "--", label=v)
        ax.axvline(40, color="#777777", linestyle=":", linewidth=.8)
        ax.set(title=title, xlabel="累计真实训练步数（千步）", ylabel="冻结任务完成率（%）",
            xlim=(3, 41), ylim=(0, 100), xticks=list(range(4, 41, 4)))
        axis_grid(ax, "both")
        ax.legend(loc="lower right", fontsize=9, framealpha=.94)
    fig.suptitle("图5  已有冻结过程曲线：不以最好中间点替代40k", fontsize=17, y=.97)
    fig.text(.085, .038, "训练seed42；每个点均来自已有五场景冻结评估，605任务。直线仅连接相邻点，无平滑、无误差棒。\n"
        "Shared−Responsibility按授权只评估最终40k，以星标显示；没有4k—36k曲线。D−Event早期领先原D、后期落后，不概括为全程加速。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.145, hspace=.34, wspace=.20)
    save(fig, "05_verified_checkpoint_curves", "单seed已有冻结曲线及新Shared责任off终点；缺失点没有插值或补造。")


def partial_and_historical(partial, history):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.7), sharey=True)
    for ax, data, variants, title in [(axes[0], partial, ["C", "C-Shared"], "C-Shared：用户取消，仅4k和8k已验收"),
        (axes[1], history, ["A", "B"], "历史A/B：只有退役时保留的摘要")]:
        for i, v in enumerate(variants):
            rows = sorted((r for r in data if r["variant"] == v), key=lambda r: r["training_steps"])
            color = ["#67747E", "#0072B2"][i]
            x, y = [r["training_steps"]/1000 for r in rows], [r["completion_ratio"]*100 for r in rows]
            ax.plot(x, y, color=color, marker="o" if i == 0 else "s", linewidth=2, label=v)
            for step, value, row in zip(x, y, rows):
                peers = [r["completion_ratio"]*100 for r in data if r["training_steps"]/1000 == step]
                offset = 11 if value == max(peers) else -19
                ax.annotate(str(int(row["completed"])), (step, value), xytext=(0, offset),
                    textcoords="offset points", ha="center", color=color, fontsize=10)
        ax.set(title=title, xlabel="累计训练步数（千步）", ylabel="完成率（%）", ylim=(0, 100), xticks=[4, 8] if ax is axes[0] else [4, 8, 12, 16])
        ax.legend(frameon=False, loc="lower right")
        axis_grid(ax, "both")
    fig.suptitle("图6  单列未完成与退役证据，不混入40k主表", fontsize=16, y=.97)
    fig.text(.075, .045, "C-Shared在15k取消；没有已验收的12k或40k冻结成绩。历史A/B原模型与原始逐场景日志已退役，右图仅保留摘要。\n"
        "点旁数字为完成数/605的分子。两部分均不能替代完整D系列的固定40k结论。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.075, right=.975, top=.85, bottom=.21, wspace=.20)
    save(fig, "06_partial_and_historical", "部分结果和历史汇总各自保留来源层级，不能宣称完整训练消融。")


def diagnostic_context(sensitivity, diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.7))
    seeds = [int(r["training_seed"]) for r in sensitivity]
    values = [r["completed"] for r in sensitivity]
    axes[0].scatter(seeds, values, s=95, color=COLORS["D"], zorder=3)
    for seed, value in zip(seeds, values):
        axes[0].annotate(f"{int(value)}/605", (seed, value), xytext=(0, 11), textcoords="offset points", ha="center")
    axes[0].set(title="原D三个训练seed：仅作变异背景", xlabel="独立训练seed", ylabel="固定40k完成数", xticks=seeds, xlim=(41.5, 44.5), ylim=(390, 441))
    axes[0].text(.5, .12, "已观测范围：409—425，相差16任务\n不是其他消融的误差棒或显著性阈值", transform=axes[0].transAxes, ha="center", color="#45505B")
    y = np.arange(len(diagnostics))
    for i, row in enumerate(diagnostics):
        start, end = float(row["control_completed"]), float(row["intervention_completed"])
        color = COLORS["D"] if row["method"] == "D" else "#67747E"
        axes[1].plot([start, end], [i, i], color=color, linewidth=2.2)
        axes[1].scatter([start], [i], facecolor="white", edgecolor=color, s=70, zorder=3)
        axes[1].scatter([end], [i], color=color, marker="s", s=55, zorder=4)
        axes[1].text(max(start, end)+2, i, f"{int(start)}→{int(end)} ({int(end-start):+d})", va="center", fontsize=10)
    axes[1].set(yticks=y, yticklabels=[f"{r['method']} seed{int(r['training_seed'])}" for r in diagnostics],
        xlabel="冻结推理完成数 / 605", title="CPU Idle屏蔽诊断：不属于训练消融", xlim=(350, 479))
    axes[1].invert_yaxis()
    axis_grid(axes[0], "y")
    axis_grid(axes[1])
    fig.suptitle("图7  补充证据：训练随机性与冻结行为诊断", fontsize=16, y=.97)
    fig.text(.075, .045, "左侧只有原D具有这三个训练seed；不能给单seed消融套用这些点作置信区间。\n"
        "右侧为已训练40k模型的推理规则干预，参数更新0；不能当作关闭训练组件、也不能并入原方法正式成绩。", fontsize=10, color="#45505B")
    fig.subplots_adjust(left=.08, right=.98, top=.85, bottom=.21, wspace=.30)
    save(fig, "07_seed_and_frozen_diagnostics", "原D训练变异背景及已完成CPU Idle冻结干预，均与训练消融严格区分。")


def main():
    style()
    data_proof = json.loads((AUDIT / "data_validation.json").read_text(encoding="utf-8"))
    if data_proof["status"] != "PASS":
        raise ValueError("Saved-source reconciliation must pass before plotting")
    inputs = {name: sha(TABLES / name) for name in INPUT_NAMES}
    final_rows = read_csv("final40k.csv")
    final = {r["variant"]: r for r in final_rows}
    if set(final) != set(ORDER) or any(r["training_steps"] != 40000 or r["training_seed"] != 42 or r["generated"] != 605 for r in final_rows):
        raise ValueError("Final comparison requires all eight actual 40k seed42 cells")
    overview(final)
    matched_effects(final)
    interactions(final)
    scene_differences(read_csv("per_scene40k.csv"))
    learning_curves(read_csv("full_verified_checkpoints.csv"))
    partial_and_historical(read_csv("cancelled_C_partial.csv"), read_csv("historical_AB_summary_only.csv"))
    diagnostic_context(read_csv("baseline_seed_sensitivity.csv"), read_csv("frozen_cpu_idle_diagnostic.csv"))
    from PIL import Image, ImageOps, ImageDraw
    thumbs = []
    output_hashes = {}
    for output in OUTPUTS:
        for relative in output["paths"]:
            output_hashes[relative] = sha(ROOT / relative)
        with Image.open(ROOT / output["paths"][0]) as im:
            im.load()
            if min(im.size) < 1100:
                raise ValueError("Figure resolution is too small")
            thumb = ImageOps.contain(im.convert("RGB"), (940, 700))
            card = Image.new("RGB", (1000, 770), "white")
            card.paste(thumb, ((1000-thumb.width)//2, 45))
            ImageDraw.Draw(card).text((25, 15), output["name"], fill="#333333")
            thumbs.append(card)
    contact = Image.new("RGB", (2000, math.ceil(len(thumbs)/2)*770), "#E5E7EB")
    for i, thumb in enumerate(thumbs):
        contact.paste(thumb, ((i%2)*1000, (i//2)*770))
    qa = OUT / "qa/figure_contact_sheet.png"
    qa.parent.mkdir(exist_ok=True)
    contact.save(qa)
    if inputs != {name: sha(TABLES/name) for name in INPUT_NAMES}:
        raise ValueError("Source CSV changed during rendering")
    contract = {"status": "PASS", "scope": "Read-only saved-data figures; no model/training/environment calls",
        "figure_count": len(OUTPUTS), "outputs": OUTPUTS, "input_csv_sha256": inputs,
        "output_sha256": output_hashes, "source_script_sha256": sha(__file__),
        "data_reconciliation_sha256": sha(AUDIT / "data_validation.json"),
        "training_seed": 42, "evaluation_scenes": list(range(1042, 1047)),
        "smoothing": "none", "error_bars": "none; one training seed per ablation",
        "missing_data": "Shared responsibility-off only at40k; zero-completion metrics stay undefined",
        "font": "Microsoft YaHei; repository-compatible established palette",
        "unavailable_style_references": "didgm shared style bank not present; current repository style retained",
        "lifecycle": "Research/conversation review; not automatically a manuscript include target",
        "qa_contact_sheet": qa.relative_to(ROOT).as_posix(),
        "regeneration": "D:/Miniconda/python.exe -B -X utf8 src/analysis/ablation_review_20261030_figures.py"}
    (OUT / "figure_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (AUDIT / "figure_validation.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "figures": len(OUTPUTS), "qa": str(qa)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
