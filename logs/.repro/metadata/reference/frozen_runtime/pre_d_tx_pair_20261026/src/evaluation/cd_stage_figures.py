"""Rebuild the current C/D meeting figures from saved frozen evaluations only."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from ..artifacts import _filesystem_path


STEPS = tuple(range(4000, 40001, 4000))
SEEDS = (42, 43, 44)
SCENES = tuple(range(1042, 1047))
METHODS = {"C": "ca_gat_mappo", "D": "c_feature_credit_qmix"}
FIGURES = Path("plots/C_D/stage_report_20261021")
TABLES = Path("dashboard_logs/C_D/stage_report_20261021")
COLORS = {"C": "#2C6093", "D": "#D55E00", "heuristic": "#009E73", "local_only": "#7A8592"}
LABELS = {"C": "C", "D": "D（CFC-QMIX）", "heuristic": "Heuristic", "local_only": "Local"}


def pooled_metrics(records):
    """Pool tasks and energy; completed-task delays use completion weights."""
    if not records:
        raise ValueError("empty episode set")
    rows = [record["metrics"] for record in records]
    for m in rows:
        if m["generated"] != m["completed"] + m["expired"] + m["truncated"]:
            raise ValueError("task conservation failed")
        if not math.isclose(m["total_energy_j"], m["cpu_energy_j"] + m["tx_energy_j"], abs_tol=1e-8):
            raise ValueError("energy conservation failed")
    result = {k: math.fsum(m[k] for m in rows) for k in
              ("generated", "completed", "expired", "truncated", "total_energy_j", "cpu_energy_j", "tx_energy_j")}
    for key in ("generated", "completed", "expired", "truncated"):
        result[key] = int(result[key])
    if result["generated"] <= 0:
        raise ValueError("nonpositive task denominator")
    result["completion_pct"] = 100 * result["completed"] / result["generated"]
    result["energy_per_completed_task_j"] = (result["total_energy_j"] / result["completed"]
                                             if result["completed"] else None)
    result["mean_episode_reward"] = statistics.mean(m["total_reward"] for m in rows)
    result["completed_task_delay_s"] = (math.fsum(m["completed"] * m["completed_task_e2e_delay_s"]
        for m in rows if m["completed"]) / result["completed"] if result["completed"] else None)
    if all("backlog_mean_tasks" in m for m in rows):
        # All production episodes have the same 500-slot horizon. The saved
        # "final" backlog is the LAST SLOT START, not the terminal task count.
        result["backlog_mean_tasks"] = statistics.mean(m["backlog_mean_tasks"] for m in rows)
        result["backlog_max_tasks"] = max(m["backlog_max_tasks"] for m in rows)
        result["last_slot_start_backlog_mean_tasks"] = statistics.mean(m["backlog_final_tasks"] for m in rows)
        for key in ("outage_numerator", "outage_denominator", "executor_rejection", "executor_downgrade"):
            result[key] = sum(m[key] for m in rows)
        result["outage_rate"] = (result["outage_numerator"] / result["outage_denominator"]
                                 if result["outage_denominator"] else None)
    return result


def seed_statistics(rows, field):
    """Uncertainty is over independent training seeds, never scene repeats."""
    seeds = [row["training_seed"] for row in rows]
    if len(rows) < 2 or len(set(seeds)) != len(rows):
        raise ValueError("distinct training seeds required")
    values = [row[field] for row in rows]
    return statistics.mean(values), statistics.stdev(values)


def file_sha(path):
    with _filesystem_path(Path(path)).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_stage_data(root):
    """Verify 60 original checkpoint sets and keep CPU diagnostics separate."""
    root = Path(root)
    source_hashes = {}

    def track(path):
        path = Path(path)
        if not path.is_absolute():
            path = root / path
        source_hashes[str(path.relative_to(root))] = file_sha(path)
        return path

    def read(path):
        return json.loads(_filesystem_path(track(path)).read_text(encoding="utf-8-sig"))

    def one_manifest(folder):
        paths = list((root / folder).rglob("evaluation_manifest.json"))
        if len(paths) != 1:
            raise ValueError(f"ambiguous original evaluation: {folder}")
        return paths[0]

    older = read("metadata/audits/checkpoint_progress/20261013_4k8k12k16k/comparison_summary.json")
    c42_early = {r["checkpoint_steps"]: Path(r["manifest"]) for r in older["source_datasets"]
                if r["method"] == "C" and r["checkpoint_steps"] <= 8000}
    c42_four = read("metadata/audits/checkpoint_progress/20261013_4k8k/C_run.json")
    assert c42_four["checkpoint_steps"] == 4000
    c42_identity = {4000: c42_four["source_checkpoint_sha256"]}
    initial_inventory = read("metadata/audits/checkpoint_progress/20261013_4k8k12k16k/checkpoint_inventory.json")
    c_inventory = next(x for x in initial_inventory["methods"] if x["method"] == "C")
    c42_identity.update({x["training_state"]["collected_environment_transitions"]: x["sha256"] for x in c_inventory["checkpoints"] if x["training_state"]["collected_environment_transitions"] >= 12000})
    # Original 8k FINAL and the later 8k continuation snapshot are distinct
    # files. Pin the original evaluation bytes to the retained historical audit.
    historical_hashes = read("metadata/audits/checkpoint_progress/20261013_4k8k12k16k/inputs_before.json")
    assert file_sha(c42_early[8000]) == historical_hashes["logs\\C\\seed42\\8k\\evaluation\\evaluation_manifest.json"]
    c42_eight = read(c42_early[8000])
    eight_training = read("logs/C/seed42/8k/training/aggregate_metrics.json")
    assert eight_training["training"]["total_environment_transitions"] == 8000
    assert eight_training["seed"] == 42
    assert eight_training["run_id"] == c42_eight["source_checkpoint_metadata"]["run_id"]
    c42_identity[8000] = c42_eight["source_checkpoint_sha256"]
    c42_identity.update({x["step"]: x["sha256"] for x in read("metadata/audits/c32k_progress/20261014_16k32k/checkpoint_inventory.json") if x["step"] >= 20000})
    for step in (36000, 40000):
        source = read(f"metadata/audits/c40k_progress/20261014_32k40k/C_{step//1000}k_run.json")
        assert source["checkpoint_steps"] == step
        c42_identity[step] = source["source_checkpoint_sha256"]
    learned, scene_rows, baseline_reference, external = [], [], {}, {}
    source_runs = []
    baseline_rows = None
    for method in ("C", "D"):
        for seed in SEEDS:
            if method == "D":
                candidates = list((root / f"logs/strong_baselines/development/c_feature_credit_qmix/seed{seed}/40k").rglob("series_manifest.json"))
                if len(candidates) != 1:
                    raise ValueError("missing or duplicate D final series")
                series = read(candidates[0])
                assert series["network_updates"] == 0 and series["primary_report_step"] == 40000
                assert series["evaluation_seeds"] == list(SCENES)
                checkpoints = {c["training_steps"]: c for c in series["checkpoints"]}
                assert set(checkpoints) == set(STEPS)
            elif seed in (43, 44):
                inventory = read(f"metadata/audits/c_seed{seed}_progress/20261015_seed{seed}_4k40k/checkpoint_inventory.json")
                checkpoints = {c["step"]: c for c in inventory}
            for step in STEPS:
                if method == "D":
                    cp = checkpoints[step]
                    manifest_path = (Path(cp["path"]).parents[1] / "checkpoint_progress" /
                        f"step_{step:06d}" / cp["evaluation_run_id"] / "evaluation_manifest.json")
                elif seed != 42:
                    manifest_path = one_manifest(Path(f"logs/C/seed{seed}/checkpoint_progress/20261015_seed{seed}_4k40k/{step//1000}k"))
                elif step <= 8000:
                    manifest_path = c42_early[step]
                else:
                    tag = "20261013_4k8k12k16k" if step <= 16000 else ("20261014_16k32k" if step <= 32000 else "20261014_32k40k")
                    manifest_path = one_manifest(Path(f"logs/C/seed42/checkpoint_progress/{tag}/{step//1000}k"))
                manifest = read(manifest_path)
                assert manifest["evaluation_seeds"] == list(SCENES)
                if method == "D":
                    assert manifest["checkpoint_sha256"] == cp["sha256"]
                    assert manifest["training_steps"] == step and manifest["network_updates"] == 0
                else:
                    assert manifest["evaluation_config_sha256"] == "d2463e1929ea867212edec4774f54b2c5a6dbc9ef957f00dd2978402aec4849a"
                    assert manifest["torch_no_grad"] and manifest["masked_argmax"]
                    if seed in (43, 44):
                        assert manifest["source_checkpoint_sha256"] == checkpoints[step]["sha256"]
                    else:
                        assert manifest["source_checkpoint_sha256"] == c42_identity[step]
                path = track(Path(manifest_path).with_name("episode_metrics.jsonl"))
                records = [json.loads(line) for line in _filesystem_path(path).read_text().splitlines()]
                index = {(r["method_id"], r["evaluation_seed"]): r for r in records}
                expected = {(m, s) for m in (METHODS[method], "local_only", "heuristic", "random") for s in SCENES}
                assert len(records) == 20 and set(index) == expected
                for (m, scene), row in index.items():
                    assert row["episode_horizon"] == 500
                    assert row["evaluation_run_id"] == manifest["evaluation_run_id"]
                    assert row["external_trace_sha256"] == external.setdefault(scene, row["external_trace_sha256"])
                    if m not in METHODS.values():
                        stable = {k: v for k, v in row.items() if k != "evaluation_run_id"}
                        assert stable == baseline_reference.setdefault((m, scene), stable)
                pooled = pooled_metrics([index[METHODS[method], s] for s in SCENES])
                assert pooled["generated"] == 605
                learned.append({"method": method, "training_seed": seed, "training_steps": step, **pooled})
                if step == 40000:
                    assert pooled["completed"] == {"C": {42: 412, 43: 391, 44: 370}, "D": {42: 425, 43: 419, 44: 409}}[method][seed]
                    for scene in SCENES:
                        scene_rows.append({"method": method, "training_seed": seed,
                            "evaluation_seed": scene, **pooled_metrics([index[METHODS[method], scene]])})
                source_runs.append({"method": method, "training_seed": seed, "training_steps": step,
                    "evaluation_run_id": manifest["evaluation_run_id"], "manifest": str(manifest_path), "records": str(path)})
                if baseline_rows is None:
                    baseline_rows = [{"method": m, "training_seed": None, "training_steps": None,
                        **pooled_metrics([index[m, scene] for scene in SCENES])} for m in ("heuristic", "local_only")]
                    for m in ("heuristic", "local_only"):
                        scene_rows.extend({"method": m, "training_seed": None, "evaluation_seed": scene,
                            **pooled_metrics([index[m, scene]])} for scene in SCENES)
    diagnostic = read("metadata/audits/qmix_c_matched/20261021/c_cpu_idle_matched_40k/03_independent_analysis.json")
    assert diagnostic["status"] == "PASS" and diagnostic["network_updates"] == 0
    for source in diagnostic["sources"]:
        assert file_sha(track(source["path"])) == source["sha256"]
    diagnostic_rows = []
    for item in diagnostic["per_seed"]:
        for kind in ("control", "intervention"):
            m = item[kind]
            diagnostic_rows.append({"method": item["method"], "variant": kind,
                "training_seed": item["training_seed"], "completed": m["completed"],
                "generated": m["generated"], "completion_pct": 100*m["completion_ratio"],
                "total_energy_j": m["total_energy_j"], "energy_per_completed_task_j": m["energy_per_completed_task_j"]})
    assert len(learned) == 60 and len(scene_rows) == 40 and len(diagnostic_rows) == 12
    return {"schema": "cd_stage_figure_data.v1", "purpose": "当前阶段组会汇报；冻结开发评估，非最终测试",
        "training_seeds": list(SEEDS), "evaluation_seeds": list(SCENES), "horizon": 500,
        "tasks_per_model": 605, "main_rows": learned, "baselines": baseline_rows,
        "scenes_40k": scene_rows, "cpu_diagnostic_rows": diagnostic_rows,
        "source_runs": source_runs, "source_hashes": source_hashes,
        "transformations": "先汇总五场景计数及能耗，再按三个训练seed求均值/样本SD；不平滑、不选最好点；比值使用合并能耗/合并完成数。",
        "not_claimed": "未进行最终测试；不证明收敛、显著性、路由最优或主方法更换；CPU诊断单列。横轴仅计真实主轨迹交互，不包含额外shadow/标签成本，不代表总仿真成本或墙钟时间相同。"}


def plot_stage_figures(data, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 12,
        "axes.titlesize": 15, "axes.labelsize": 12, "legend.fontsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
        "svg.fonttype": "none", "savefig.facecolor": "white"})
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    exports, specifications = [], []

    def save(fig, name, caption, specification, folder=target):
        folder.mkdir(parents=True, exist_ok=True)
        fig.text(.5, .03, caption, ha="center", va="bottom", fontsize=10, color="#49515D", linespacing=1.6)
        for suffix in ("png", "svg"):
            path = folder / f"{name}.{suffix}"
            fig.savefig(path, dpi=220)
            exports.append(str(path))
        specifications.append({"figure": name, "caption": caption, **specification})
        plt.close(fig)

    def grid(ax):
        ax.grid(axis="y", color="#D9DFE5", linewidth=.7, alpha=.8)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.subplots_adjust(left=.065, right=.98, bottom=.24, top=.82, wspace=.23)
    fig.suptitle("阶段结果 1｜C / D 冻结开发评估进展", y=.97, fontsize=20, fontweight="bold")
    curve_series = []
    for ax, field, title, ylabel in zip(axes,
        ("completion_pct", "total_energy_j"), ("任务完成率", "总执行能耗"), ("完成率（%）", "总能耗（J / 五场景）")):
        for method in ("C", "D"):
            stats = [seed_statistics([r for r in data["main_rows"] if r["method"] == method and r["training_steps"] == step], field) for step in STEPS]
            means, std = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
            x = np.array(STEPS)/1000
            ax.plot(x, means, color=COLORS[method], marker="o" if method == "C" else "s", lw=2.3,
                    markersize=4.5, label=LABELS[method])
            ax.fill_between(x, means-std, means+std, color=COLORS[method], alpha=.13, lw=0)
            curve_series.append({"panel": field, "method": method, "x_k": x.tolist(),
                                 "mean": means.tolist(), "sample_sd": std.tolist()})
        for b in data["baselines"]:
            ax.axhline(b[field], color=COLORS[b["method"]], ls="--" if b["method"] == "heuristic" else ":",
                       lw=1.6, label=LABELS[b["method"]])
        ax.set(xlabel="累计真实训练交互步数（k）", ylabel=ylabel, title=title,
               xlim=(3, 41), xticks=np.array(STEPS)/1000)
        grid(ax)
    axes[0].set_ylim(0, 85)
    axes[1].set_ylim(0, 225)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .91), ncol=4, frameon=False)
    save(fig, "01_frozen_evaluation_progress",
        "训练 seed：42 / 43 / 44；开发场景：1042—1046；每模型 605 项任务，每场景 500 时隙\n实线为三 seed 均值，阴影为样本标准差；固定策略无需训练；每 4k 冻结评估，无平滑\n横轴仅计真实主轨迹交互，不包含额外 shadow / 标签成本，不代表总计算成本或训练耗时相同",
        {"type": "unsmoothed_mean_sample_sd_curves", "series": curve_series})

    def final_panels(rows, groups, labels, name, title, diagnostic=False):
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.8))
        fig.subplots_adjust(left=.055, right=.985, top=.78, bottom=.25, wspace=.27)
        fig.suptitle(title, y=.97, fontsize=20, fontweight="bold")
        if diagnostic:
            fig.text(.5, .89, "补充诊断：只改推理期 CPU Idle 动作；现有模型，参数更新 0", ha="center", fontsize=12, color="#8C492A")
        else:
            fig.text(.5, .89, "固定 40k 主报告点 · 原 C / D 策略 · 每模型 605 项任务", ha="center", fontsize=12, color="#49515D")
        plotted=[]
        offsets=(-.12, 0, .12)
        markers=("o", "s", "^")
        for ax, field, subtitle, limit in zip(axes,
            ("completion_pct", "total_energy_j", "energy_per_completed_task_j"),
            ("完成率（%）", "总能耗（J / 五场景）", "每完成任务能耗（J / 任务）"),
            ((0,100), (0,225), (0,.62))):
            for x, group in enumerate(groups):
                chosen=[r for r in rows if group(r)]
                values=[r[field] for r in chosen]
                if field == "energy_per_completed_task_j":
                    height=math.fsum(r["total_energy_j"] for r in chosen)/sum(r["completed"] for r in chosen)
                    error=None
                else:
                    height=statistics.mean(values)
                    error=statistics.stdev(values) if len(values)>1 else None
                method=chosen[0]["method"]
                ax.bar(x, height, .57, color=COLORS[method], alpha=.8,
                       yerr=error, capsize=4, error_kw={"lw":1.2}, zorder=2)
                if diagnostic and chosen[0]["variant"] == "intervention":
                    ax.patches[-1].set_hatch("//")
                    ax.patches[-1].set_edgecolor("white")
                if len(chosen)>1:
                    for offset, marker, r in zip(offsets, markers, sorted(chosen,key=lambda r:r["training_seed"])):
                        ax.scatter(x+offset, r[field], s=34, marker=marker, color="#17212B", edgecolor="white", lw=.7, zorder=4)
                label=f"{height:.2f}%" if field == "completion_pct" else (f"{height:.4f}" if field.endswith("task_j") else f"{height:.2f}")
                top=max([height+(error or 0), *values])
                ax.text(x, top+(limit[1]-limit[0])*.035, label, ha="center", fontsize=11, fontweight="bold")
                plotted.append({"panel":field,"group":labels[x],"height":height,"sample_sd":error,"seed_values":values})
            ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=limit, title=subtitle)
            ax.tick_params(axis="x",labelsize=11)
            grid(ax)
        first_line = ("原 40k 模型，训练 seed 42 / 43 / 44；斜线柱为推理规则；散点为各 seed，未进行新训练"
                      if diagnostic else
                      "C / D：训练 seed 42 / 43 / 44；散点形状依次为圆 / 方 / 三角；固定策略仅一个固定结果")
        save(fig,name,
            first_line + "\n完成率和总能耗：三 seed 均值 ± 样本标准差；J / 任务：合并能耗 ÷ 合并完成数，不加误差线",
            {"type":"fixed_budget_seed_points_and_pooled_ratios","diagnostic_only":diagnostic,"panels":plotted},
            folder=target/"supplementary" if diagnostic else target)

    final=[r for r in data["main_rows"] if r["training_steps"]==40000]+data["baselines"]
    final_panels(final,[lambda r,m=m:r["method"]==m for m in ("C","D","heuristic","local_only")],
        ["C","D","Heuristic","Local"],"02_fixed_40k_comparison","阶段结果 2｜固定 40k 效果与能耗")

    fig, ax=plt.subplots(figsize=(13.5,7))
    fig.subplots_adjust(left=.075,right=.98,bottom=.24,top=.80)
    fig.suptitle("阶段结果 3｜固定 40k：五个开发场景",y=.97,fontsize=20,fontweight="bold")
    methods=("C","D","heuristic","local_only")
    positions=np.arange(len(SCENES)); width=.18; chart=[]
    for j, method in enumerate(methods):
        means=[];errors=[];generated=[]
        for scene in SCENES:
            rows=[r for r in data["scenes_40k"] if r["method"]==method and r["evaluation_seed"]==scene]
            values=[r["completion_pct"] for r in rows]
            means.append(statistics.mean(values)); errors.append(statistics.stdev(values) if len(values)>1 else 0)
            generated.append(rows[0]["generated"])
        ax.bar(positions+(j-1.5)*width, means, width, yerr=errors if method in ("C", "D") else None, capsize=3,
               color=COLORS[method],label=LABELS[method],alpha=.88,error_kw={"lw":1})
        chart.append({"method":method,"mean_completion_pct":means,"sample_sd":errors,"generated":generated})
    ax.set(xticks=positions,xticklabels=[f"{scene}\n{n} 项任务" for scene,n in zip(SCENES,generated)],
           ylabel="场景任务完成率（%）",ylim=(0,100),xlabel="开发场景（固定外部轨迹）")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=4,frameon=False)
    grid(ax)
    save(fig,"03_fixed_40k_scene_comparison",
        "C / D 为训练 seed 42 / 43 / 44 的场景完成率均值 ± 样本标准差；固定策略无训练 seed 误差线\n五场景任务数不同；总体完成率按总完成数 / 总任务数计算，不对五个百分比简单平均",
        {"type":"scene_categorical_grouped_bars","series":chart})

    fig, axes=plt.subplots(1,3,figsize=(16.5,7.1))
    fig.subplots_adjust(left=.055,right=.985,top=.79,bottom=.28,wspace=.28)
    fig.suptitle("阶段结果 4｜任务结局、时延与队列积压",y=.97,fontsize=20,fontweight="bold")
    fig.text(.5,.89,"原 C / D 固定 40k；训练 seed 42 / 43 / 44；同五场景，每模型 605 项任务",ha="center",fontsize=12,color="#49515D")
    chosen_groups=[[r for r in final if r["method"]==method] for method in methods]
    outcome_colors=("#397EAA","#D8A05D","#B9C0C8")
    bottom=np.zeros(4); outcome_series=[]
    for field,label,color in zip(("completed","expired","truncated"),("完成","过期","时域截断"),outcome_colors):
        values=[100*sum(r[field] for r in rows)/sum(r["generated"] for r in rows) for rows in chosen_groups]
        axes[0].bar(range(4),values,.58,bottom=bottom,label=label,color=color)
        for x,value in enumerate(values):
            if value>=5:axes[0].text(x,bottom[x]+value/2,f"{value:.1f}",ha="center",va="center",fontsize=10,color="white" if field=="completed" else "#202833")
        bottom+=np.array(values);outcome_series.append({"outcome":field,"pct":values})
    axes[0].set(title="全部生成任务的结局（%）",ylim=(0,105))
    axes[0].legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=10,frameon=False)
    quality=[]
    for x,(method,rows) in enumerate(zip(methods,chosen_groups)):
        delay=math.fsum(r["completed_task_delay_s"]*r["completed"] for r in rows)/sum(r["completed"] for r in rows)
        backlog=statistics.mean(r["backlog_mean_tasks"] for r in rows)
        error=statistics.stdev(r["backlog_mean_tasks"] for r in rows) if len(rows)>1 else None
        axes[1].bar(x,delay,.57,color=COLORS[method],alpha=.82)
        axes[2].bar(x,backlog,.57,color=COLORS[method],alpha=.82,yerr=error,capsize=4)
        axes[1].text(x,max([delay,*[r["completed_task_delay_s"] for r in rows]])+.025,f"{delay:.3f}",ha="center",fontsize=11,fontweight="bold")
        axes[2].text(x,backlog+(error or 0)+.35,f"{backlog:.2f}",ha="center",fontsize=11,fontweight="bold")
        if len(rows)>1:
            for offset,marker,r in zip((-.12,0,.12),("o","s","^"),sorted(rows,key=lambda r:r["training_seed"])):
                axes[1].scatter(x+offset,r["completed_task_delay_s"],s=32,marker=marker,color="#17212B",edgecolor="white",lw=.7,zorder=4)
        quality.append({"method":method,"completed_task_weighted_delay_s":delay,
                        "time_average_backlog_tasks":backlog,"backlog_training_seed_sd":error})
    axes[1].set(title="已完成任务端到端时延（s）",ylim=(0,.7))
    axes[2].set(title="时隙起始平均积压（任务）",ylim=(0,14))
    for ax in axes:
        ax.set_xticks(range(4),["C","D","Heuristic","Local"]);grid(ax)
    save(fig,"04_task_outcomes_delay_backlog",
        "任务结局包含全部生成任务；时延仅针对已完成任务、按完成数加权，不能单独据此判断整体更快\n积压为每场景 500 个时隙开始时未完成任务数的均值，再对五场景及训练 seed 平均；误差线为训练 seed 样本 SD\n这些是不同侧面的表现；时域截断指评估结束时仍未终结，不能与截止期过期混为一项",
        {"type":"outcomes_and_conditional_latency_queue_quality","outcomes":outcome_series,"quality":quality})

    fig, axes=plt.subplots(1,2,figsize=(15,6.6))
    fig.subplots_adjust(left=.07,right=.98,bottom=.24,top=.81,wspace=.23)
    fig.suptitle("阶段结果 5｜环境回报与队列负担",y=.97,fontsize=20,fontweight="bold")
    extra_series=[]
    for ax,field,title,ylabel in zip(axes,("mean_episode_reward","backlog_mean_tasks"),
        ("每场景累计环境回报","平均队列积压"),("环境回报（五场景平均）","平均积压（任务）")):
        for method in ("C","D"):
            stats=[seed_statistics([r for r in data["main_rows"] if r["method"]==method and r["training_steps"]==step],field) for step in STEPS]
            means=np.array([s[0] for s in stats]);std=np.array([s[1] for s in stats]);x=np.array(STEPS)/1000
            ax.plot(x,means,color=COLORS[method],marker="o" if method=="C" else "s",lw=2.3,markersize=4.5,label=LABELS[method])
            ax.fill_between(x,means-std,means+std,color=COLORS[method],alpha=.13,lw=0)
            extra_series.append({"field":field,"method":method,"mean":means.tolist(),"sample_sd":std.tolist()})
        for b in data["baselines"]:
            ax.axhline(b[field],color=COLORS[b["method"]],ls="--" if b["method"]=="heuristic" else ":",lw=1.6,label=LABELS[b["method"]])
        ax.set(xlabel="累计真实训练交互步数（k）",ylabel=ylabel,title=title,xticks=np.array(STEPS)/1000,xlim=(3,41));grid(ax)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    save(fig,"05_reward_and_backlog_progress",
        "三训练 seed 42 / 43 / 44：均值 ± 样本标准差；同五个开发场景，每场景 500 时隙；每 4k 冻结评估\n回报为相同环境奖励函数的累计值，不是 PPO / QMIX 训练 loss、分支辅助损失或单个 UAV 的信用奖励；无平滑\n横轴不含额外 shadow / 标签成本，不代表总计算成本或训练耗时相同",
        {"type":"environment_reward_and_queue_progress","series":extra_series})

    final_panels(data["cpu_diagnostic_rows"],
        [lambda r,m=m,k=k:r["method"]==m and r["variant"]==k for m in ("C","D") for k in ("control","intervention")],
        ["原 C","C＋CPU规则","原 D","D＋CPU规则"],"04_cpu_idle_diagnostic",
        "补充诊断｜CPU 推理规则的冻结对照",diagnostic=True)
    return exports,specifications


def run(root=None):
    root=Path(root or Path(__file__).resolve().parents[2]).resolve()
    out=root/FIGURES
    if out.exists():
        raise FileExistsError("stage figure output exists; inspect its manifest before regeneration")
    data=load_stage_data(root)
    targets={"progress.csv":data["main_rows"],
             "fixed_40k.csv":[r for r in data["main_rows"] if r["training_steps"]==40000]+data["baselines"],
             "scenes_40k.csv":data["scenes_40k"],"cpu_diagnostic_40k.csv":data["cpu_diagnostic_rows"]}
    (root/TABLES).mkdir(parents=True,exist_ok=True)
    for filename,rows in targets.items():
        with (root/TABLES/filename).open("x",encoding="utf-8-sig",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    outputs,specifications=plot_stage_figures(data,out)
    with (out/"figure_data.json").open("x",encoding="utf-8") as handle:
        json.dump(data,handle,ensure_ascii=False,indent=2,allow_nan=False)
    assert all(file_sha(root/p)==digest for p,digest in data["source_hashes"].items())
    manifest={"schema":"cd_stage_figure_manifest.v1","purpose":data["purpose"],
        "script":str(Path(__file__).resolve()),"script_sha256":file_sha(__file__),
        "data":str(out/"figure_data.json"),"data_sha256":file_sha(out/"figure_data.json"),
        "source_set_unchanged":True,"source_file_count":len(data["source_hashes"]),
        "original_checkpoint_sets":60,"training_seeds":list(SEEDS),"evaluation_seeds":list(SCENES),
        "new_training_steps":0,"new_evaluation_episodes":0,"network_updates":0,
        "font":"Microsoft YaHei","figures":specifications,
        "outputs":{path:file_sha(path) for path in outputs},
        "tables":{str(root/TABLES/name):file_sha(root/TABLES/name) for name in targets},
        "claim_boundary":data["not_claimed"]}
    with (out/"figure_manifest.json").open("x",encoding="utf-8") as handle:
        json.dump(manifest,handle,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({"status":"completed","figures":outputs,"source_files":len(data["source_hashes"])},ensure_ascii=False))


if __name__=="__main__":
    run()
