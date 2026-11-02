"""Read-only trend-first revision of the verified C/D development figure set."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import zipfile

from ..artifacts import _filesystem_path
from .cd_stage_figures import COLORS, FIGURES, LABELS, SCENES, SEEDS, STEPS, file_sha, pooled_metrics


TARGET = FIGURES / "trend_revision"
TABLE_TARGET = Path("dashboard_logs/C_D/stage_report_20261021/trend_revision")
BASE = FIGURES / "figure_data.json"
COMPONENTS = ("completion_component", "expiration_penalty", "workload_penalty", "energy_penalty")
RATIO_FIELDS = {"energy_per_completed_task_j", "completed_task_delay_s", "outage_pct"}
METRICS = {
    "completion_pct": ("任务完成率（%）↑", 2),
    "mean_episode_reward": ("环境累计回报（每场景均值）↑", 2),
    "total_energy_j": ("总执行能耗（J / 五场景）", 2),
    "energy_per_completed_task_j": ("单位完成能耗（J / 任务）↓", 4),
    "completed_task_delay_s": ("已完成任务端到端时延（s）", 3),
    "backlog_mean_tasks": ("全系统平均积压（任务）↓", 2),
    "expiration_pct": ("任务过期率（%）↓", 2),
    "truncation_pct": ("时域截断率（%）↓", 2),
    "cpu_energy_j": ("CPU执行能耗（J / 五场景）", 2),
    "tx_energy_j": ("TX执行能耗（J / 五场景）", 3),
    "backlog_max_tasks": ("每模型五场景积压峰值（任务）", 2),
    "last_slot_start_backlog_mean_tasks": ("末时隙开始积压（五场景均值）", 2),
    "outage_denominator": ("实际传输尝试数（五场景合计）", 1),
    "outage_pct": ("链路中断率（% / 实际传输尝试）", 3),
    "executor_rejection": ("执行器拒绝次数（五场景合计）", 1),
    "executor_downgrade": ("执行器降级次数（五场景合计）", 1),
    "mean_completion_component": ("完成奖励分量（每场景均值）", 2),
    "mean_expiration_penalty": ("过期惩罚量（每场景均值）", 2),
    "mean_workload_penalty": ("积压惩罚量（每场景均值）", 2),
    "mean_energy_penalty": ("能耗惩罚量（每场景均值）", 4),
}


def close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


def add_saved_metrics(row, records):
    """Keep every previous value; add only rates and saved reward components."""
    result = dict(row)
    result["expiration_pct"] = 100 * row["expired"] / row["generated"]
    result["truncation_pct"] = 100 * row["truncated"] / row["generated"]
    result["outage_pct"] = 100 * row["outage_rate"] if row["outage_rate"] is not None else None
    for key in COMPONENTS:
        result[f"mean_{key}"] = statistics.mean(r["metrics"][key] for r in records)
    expected = result["mean_completion_component"] - math.fsum(
        result[f"mean_{key}"] for key in COMPONENTS[1:])
    if not close(expected, result["mean_episode_reward"]):
        raise ValueError("saved environmental reward components do not conserve")
    return result


def metric_value(rows, field):
    """Preserve the old fixed-budget reductions for ratios and conditional delay."""
    if not rows:
        raise ValueError("empty metric group")
    if field == "energy_per_completed_task_j":
        completed = sum(r["completed"] for r in rows)
        return math.fsum(r["total_energy_j"] for r in rows) / completed if completed else None
    if field == "completed_task_delay_s":
        completed = sum(r["completed"] for r in rows)
        return (math.fsum(r[field] * r["completed"] for r in rows if r["completed"]) / completed
                if completed else None)
    if field == "outage_pct":
        attempts = sum(r["outage_denominator"] for r in rows)
        return 100 * sum(r["outage_numerator"] for r in rows) / attempts if attempts else None
    return statistics.mean(r[field] for r in rows)


def load_verified_data(root):
    root = Path(root)
    base_path = root / BASE
    base = json.loads(base_path.read_text(encoding="utf-8"))
    manifest_path = root / FIGURES / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["data_sha256"] != file_sha(base_path):
        raise ValueError("previously verified base data bytes changed")
    if not all(file_sha(root / p) == digest for p, digest in base["source_hashes"].items()):
        raise ValueError("an original input changed")
    rows, baseline_rows = [], None
    for source in base["source_runs"]:
        saved = next(r for r in base["main_rows"] if
            (r["method"], r["training_seed"], r["training_steps"]) ==
            (source["method"], source["training_seed"], source["training_steps"]))
        raw = [json.loads(line) for line in _filesystem_path(Path(source["records"])).read_text().splitlines()]
        method_id = {"C": "ca_gat_mappo", "D": "c_feature_credit_qmix"}[source["method"]]
        selected = [r for r in raw if r["method_id"] == method_id]
        recomputed = pooled_metrics(selected)
        if any(not close(saved[k], value) for k, value in recomputed.items()):
            raise ValueError("previous figure row differs from original evaluation")
        rows.append(add_saved_metrics(saved, selected))
        if baseline_rows is None:
            baseline_rows = [add_saved_metrics(b, [r for r in raw if r["method_id"] == b["method"]])
                             for b in base["baselines"]]
    return {"base": base, "rows": rows, "baselines": baseline_rows,
        "base_data_path": str(base_path), "base_data_sha256": file_sha(base_path),
        "previous_manifest_path": str(manifest_path), "previous_manifest_sha256": file_sha(manifest_path)}


def curve_values(data, field, method, training_seed=None):
    values = []
    for step in STEPS:
        rows = [r for r in data["rows"] if r["method"] == method and r["training_steps"] == step
                and (training_seed is None or r["training_seed"] == training_seed)]
        expected = set(SEEDS) if training_seed is None else {training_seed}
        if {r["training_seed"] for r in rows} != expected or len(rows) != len(expected):
            raise ValueError("missing or duplicated training seed/checkpoint")
        values.append(metric_value(rows, field))
    return values


def render(data, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 11,
        "axes.titlesize": 13, "axes.labelsize": 11, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "svg.fonttype": "none", "savefig.facecolor": "white"})
    target = Path(target)
    outputs, plots = [], []
    common = "三训练seed 42 / 43 / 44；同五个开发场景，每模型605项任务；40k为固定报告点"
    cost = "横轴仅计真实主轨迹交互；额外shadow / 标签成本另计，不代表总计算成本或训练耗时相同"
    trend_note = "粗线为汇总值，浅色细线为各训练seed实测结果；固定策略无需训练；每4k冻结评估，无平滑"

    def number(value, field):
        return "N/A" if value is None else f"{value:.{METRICS[field][1]}f}"

    def record_line(line, field, method, kind, seed=None, **extra):
        values = [None if y is None or not math.isfinite(float(y)) else float(y)
                  for y in line.get_ydata()]
        return {"field": field, "method": method, "kind": kind, "training_seed": seed,
                "x": [float(x) for x in line.get_xdata()], "y": values, **extra}

    def style(ax, field, trend=True):
        ax.grid(axis="y", color="#DCE3E9", lw=.65, alpha=.85)
        ax.set_axisbelow(True)
        ax.set_title(METRICS[field][0], pad=12)
        if trend:
            ax.set(xlim=(3, 44), xticks=np.array(STEPS)/1000,
                   xlabel="累计真实训练交互步数（k）")
            if field not in ("mean_episode_reward",):
                lo, hi = ax.get_ylim()
                ax.set_ylim(max(0, lo), hi)

    def curve(ax, field, seed=None, endpoint=True):
        captured = []
        x = np.array(STEPS)/1000
        for method in ("C", "D"):
            if seed is None:
                for s in SEEDS:
                    values = curve_values(data, field, method, s)
                    line, = ax.plot(x, values, color=COLORS[method], lw=.9, alpha=.17, zorder=1)
                    captured.append(record_line(line, field, method, "individual_seed", s))
            values = curve_values(data, field, method, seed)
            line, = ax.plot(x, values, color=COLORS[method], lw=2.35,
                marker="o" if method == "C" else "s", markersize=4.5,
                label=LABELS[method], zorder=4)
            captured.append(record_line(line, field, method, "summary", seed))
            if endpoint and values[-1] is not None:
                other = curve_values(data, field, "D" if method == "C" else "C", seed)[-1]
                above = (other is None or values[-1] > other
                         or (values[-1] == other and method == "C"))
                ax.annotate(number(values[-1], field), (40, values[-1]),
                    xytext=(7, 8 if above else -15), textcoords="offset points",
                    color=COLORS[method], fontsize=10, fontweight="bold")
        for b in data["baselines"]:
            value = metric_value([b], field)
            if value is None:
                ax.text(.98, .94, "Local：无传输尝试，N/A", transform=ax.transAxes,
                        ha="right", va="top", fontsize=9, color=COLORS["local_only"])
                continue
            line, = ax.plot(x, [value]*len(x), color=COLORS[b["method"]],
                lw=1.4, ls="--" if b["method"] == "heuristic" else ":",
                label=LABELS[b["method"]], zorder=2)
            captured.append(record_line(line, field, b["method"], "fixed_baseline"))
        style(ax, field)
        all_values = [y for item in captured for y in item["y"] if y is not None]
        if all_values and all(y == 0 for y in all_values):
            ax.set_ylim(-.05, 1)
            ax.text(.5, .55, "已记录值全部为0", transform=ax.transAxes, ha="center", color="#6C7683")
        return captured

    def finish(fig, name, title, caption, spec, directory=target):
        fig.suptitle(title, y=.972, fontsize=19, fontweight="bold")
        fig.text(.5, .025, caption, ha="center", va="bottom", fontsize=9.5,
                 color="#52606D", linespacing=1.5)
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "svg"):
            p = directory / f"{name}.{suffix}"
            fig.savefig(p, dpi=220)
            outputs.append(str(p))
        plots.append({"name": name, "title": title, "caption": caption, **spec})
        plt.close(fig)

    def curves_page(name, title, fields, note="", appendix=False):
        count = len(fields)
        nrows = 2 if count > 2 else 1
        fig, axes = plt.subplots(nrows, 2, figsize=(15.8, 10 if nrows == 2 else 7.2))
        fig.subplots_adjust(left=.07, right=.955, top=.83 if nrows == 1 else .86,
                            bottom=.23 if nrows == 1 else .18, wspace=.27, hspace=.43)
        captured = []
        for ax, field in zip(np.asarray(axes).ravel(), fields):
            captured.extend(curve(ax, field, endpoint=not appendix))
        h, l = np.asarray(axes).ravel()[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5,.92), ncol=4, frameon=False)
        caption = common + "\n" + trend_note + ("\n"+note if note else "") + "\n" + cost
        finish(fig, name, title, caption, {"type":"checkpoint_trends", "series":captured},
               directory=target/"辅助诊断" if appendix else target)

    fields=("completion_pct","mean_episode_reward","total_energy_j",
            "energy_per_completed_task_j","completed_task_delay_s","backlog_mean_tasks")
    fig, axes=plt.subplots(2,3,figsize=(18,10.4))
    fig.subplots_adjust(left=.06,right=.95,top=.845,bottom=.16,wspace=.27,hspace=.43)
    captured=[]
    for ax,field in zip(axes.ravel(),fields):
        captured.extend(curve(ax,field))
        ax.tick_params(labelsize=9)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    finish(fig,"00_core_performance_overview","现阶段核心性能｜已训练模型的冻结开发评估",
        common+"\n"+trend_note+"\n时延仅统计完成任务；J/完成与时延按正确分母合并；环境回报不是训练loss\n"+cost,
        {"type":"core_trend_overview","series":captured})

    curves_page("01_completion_reward_trends","评估趋势 1｜任务完成率与环境回报",
        ("completion_pct","mean_episode_reward"),"回报为相同环境奖励函数的每场景累计值，不是辅助损失或单UAV信用")
    curves_page("02_energy_efficiency_trends","评估趋势 2｜能耗与完成任务的代价",
        ("total_energy_j","energy_per_completed_task_j"),"总能耗需结合完成率解读；J/完成 = 三seed合并能耗 / 合并完成数")
    curves_page("03_delay_backlog_trends","评估趋势 3｜完成任务时延与队列积压",
        ("completed_task_delay_s","backlog_mean_tasks"),"时延按完成数加权；不同策略完成集合不同；积压统计全系统每时隙开始活动任务数")
    curves_page("04_expiration_truncation_trends","评估趋势 4｜过期与时域截断",
        ("expiration_pct","truncation_pct"),"过期指超过任务期限；截断指评估时域结束仍未终结；二者不合并，也不代替完成率")

    fig,axes=plt.subplots(1,3,figsize=(18,7.2))
    fig.subplots_adjust(left=.055,right=.955,top=.81,bottom=.24,wspace=.26)
    captured=[]
    for ax,seed in zip(axes,SEEDS):
        captured.extend(curve(ax,"completion_pct",seed))
        ax.set_title(f"训练 seed {seed}｜完成率（%）")
        ax.set_ylim(0,85)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    finish(fig,"05_individual_seed_completion","逐seed结果｜保留真实波动与后期回落",
        common+"\n每幅为单独训练seed，未跨seed平均；各点均是对应检查点的冻结评估，无平滑\n"+cost,
        {"type":"individual_seed_trends","series":captured})

    final=[r for r in data["rows"] if r["training_steps"]==40000]+data["baselines"]
    fig,axes=plt.subplots(2,2,figsize=(14.5,10.3))
    fig.subplots_adjust(left=.12,right=.93,top=.86,bottom=.16,wspace=.35,hspace=.4)
    point_records=[]
    for ax,field in zip(axes.ravel(),("completion_pct","total_energy_j","energy_per_completed_task_j","completed_task_delay_s")):
        for index,method in enumerate(("C","D","heuristic","local_only")):
            y=3-index;rows=[r for r in final if r["method"]==method]
            value=metric_value(rows,field)
            sd=statistics.stdev(r[field] for r in rows) if len(rows)>1 and field not in RATIO_FIELDS else None
            ax.errorbar(value,y,xerr=sd,fmt="o" if method!="D" else "s",ms=8,
                        color=COLORS[method],capsize=4,lw=1.4,zorder=4)
            if len(rows)>1:
                for off,r in zip((-.13,0,.13),sorted(rows,key=lambda r:r["training_seed"])):
                    ax.scatter(r[field],y+off,s=24,color=COLORS[method],facecolor="white",lw=1,zorder=3)
            rightmost=max([value+(sd or 0),*[r[field] for r in rows]])
            ax.annotate(number(value,field),(rightmost,y),xytext=(9,0),textcoords="offset points",fontsize=10,color=COLORS[method],va="center")
            point_records.append({"field":field,"method":method,"value":value,"sample_sd":sd,
                                  "seed_values":[r[field] for r in rows]})
        ax.set(yticks=[3,2,1,0],yticklabels=["C","D","Heuristic","Local"],ylim=(-.45,3.6))
        ax.set_xlabel(METRICS[field][0]);ax.grid(axis="x",color="#DCE3E9",lw=.65);ax.margins(x=.24)
    finish(fig,"06_fixed_40k_point_comparison","固定40k｜效果、能耗与时延的直接比较",
        common+"\n实心点为汇总，空心点为各训练seed；误差线仅在算术均值指标表示样本SD，非置信区间\n比值按合并分母计算；时延只包含完成任务；类别之间不连成训练趋势",
        {"type":"fixed_budget_point_comparison","points":point_records})

    fig,axes=plt.subplots(2,2,figsize=(15,10.7))
    fig.subplots_adjust(left=.11,right=.97,top=.84,bottom=.16,wspace=.33,hspace=.42)
    scene_records=[]; scene_rows=data["base"]["scenes_40k"]
    for ax,field in zip(axes.ravel(),("completion_pct","completed_task_delay_s","total_energy_j","backlog_mean_tasks")):
        for mi,method in enumerate(("C","D","heuristic","local_only")):
            for si,scene in enumerate(SCENES):
                rows=[r for r in scene_rows if r["method"]==method and r["evaluation_seed"]==scene]
                value=metric_value(rows,field)
                sd=statistics.stdev(r[field] for r in rows) if len(rows)>1 and field not in RATIO_FIELDS else None
                ax.errorbar(value,4-si+(1.5-mi)*.13,xerr=sd,fmt=("o","s","^","D")[mi],
                    color=COLORS[method],ms=5,capsize=2,lw=.9,label=LABELS[method] if si==0 else None)
                scene_records.append({"field":field,"method":method,"evaluation_seed":scene,
                                      "value":value,"sample_sd":sd,"generated":rows[0]["generated"]})
        denominators=[next(r["generated"] for r in scene_rows if r["evaluation_seed"]==s) for s in SCENES]
        ax.set(yticks=range(4,-1,-1),yticklabels=[f"{s}（{n}项）" for s,n in zip(SCENES,denominators)],ylim=(-.5,4.6))
        ax.set_xlabel(METRICS[field][0].replace(" / 五场景",""));ax.grid(axis="x",color="#DCE3E9",lw=.65);ax.margins(x=.12)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.92),ncol=4,frameon=False)
    finish(fig,"07_fixed_40k_scene_points","五场景结果｜完成率、时延、能耗与积压",
        "原C/D固定40k；同一场景外部轨迹一致；括号内是该场景真实任务数\n点为三训练seed汇总；均值指标误差线为样本SD，时延按完成数加权；固定策略无seed误差线\n场景是类别，不连接为连续趋势；完成任务时延需与完成率一起解读",
        {"type":"scene_point_comparison","points":scene_records})

    curves_page("08_cpu_tx_energy_trends","评估趋势 8｜CPU / TX 能耗分项",
        ("cpu_energy_j","tx_energy_j"),"CPU + TX = 总执行能耗；两面板各自使用实际量纲刻度，不能只比较线的视觉高度")
    curves_page("09_backlog_peak_last_slot","辅助诊断｜积压峰值与末时隙积压",
        ("backlog_max_tasks","last_slot_start_backlog_mean_tasks"),
        "峰值先在每模型五场景取最大值；末时隙积压取最后一个时隙开始的快照，不是最终截断数",True)
    curves_page("10_reward_components","辅助诊断｜相同环境奖励函数的各分量",
        tuple(f"mean_{k}" for k in COMPONENTS),
        "完成分量 − 过期惩罚 − 积压惩罚 − 能耗惩罚 = 环境累计回报；分量不是训练辅助目标",True)
    curves_page("11_link_executor_statistics","辅助诊断｜链路尝试与执行器统计",
        ("outage_denominator","outage_pct","executor_rejection","executor_downgrade"),
        "中断率按实际传输尝试数合并；无尝试为N/A；拒绝/降级计数不等于失败任务数",True)

    fig,axes=plt.subplots(2,3,figsize=(17,10))
    fig.subplots_adjust(left=.065,right=.97,top=.86,bottom=.18,wspace=.28,hspace=.48)
    diagnostics=data["base"]["cpu_diagnostic_rows"]; pairs=[]
    for ri,method in enumerate(("C","D")):
        for ci,field in enumerate(("completion_pct","total_energy_j","energy_per_completed_task_j")):
            ax=axes[ri,ci]
            for si,seed in enumerate(SEEDS):
                selected=[next(r for r in diagnostics if r["method"]==method and r["training_seed"]==seed and r["variant"]==k) for k in ("control","intervention")]
                values=[metric_value([r],field) for r in selected]
                line,=ax.plot([0,1],values,color=COLORS[method],alpha=(.55,.75,1)[si],
                    marker=("o","s","^")[si],ls=("-","--",":")[si],lw=1.8,ms=6,label=f"seed {seed}")
                pairs.append(record_line(line,field,method,"frozen_cpu_pair",seed))
            ax.set(xticks=[0,1],xticklabels=["原策略","CPU规则"],xlim=(-.2,1.2))
            ax.set_title(method+"｜"+METRICS[field][0],fontsize=12);ax.grid(axis="y",color="#DCE3E9",lw=.65)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color="#657381",marker=marker,ls=style,lw=1.8,
                    label=f"seed {seed}") for seed,marker,style in
             zip(SEEDS,("o","s","^"),("-","--",":"))]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.93),ncol=3,frameon=False)
    finish(fig,"12_cpu_idle_paired_diagnostic","单列诊断｜原模型与CPU推理规则的配对变化",
        "同一已训练40k模型、同五场景605任务；连线仅表示相同seed的原策略与干预对照，不是续训趋势\n规则只在原CPU Idle且有合法乐观容量可行动作时触发；Route/TX正常反馈；参数更新0\n这些不是新训练模型成绩，不能替换原C/D主图或据此自动更换主方法",
        {"type":"frozen_cpu_paired_diagnostic","series":pairs},directory=target/"辅助诊断")
    return outputs,plots


def run(root=None):
    root=Path(root or Path(__file__).resolve().parents[2]).resolve()
    out=root/TARGET
    if out.exists():
        raise FileExistsError("trend revision already exists; verify manifest before changing outputs")
    data=load_verified_data(root)
    out.mkdir(parents=True)
    table=root/TABLE_TARGET;table.mkdir(parents=True,exist_ok=True)
    with (table/"additional_saved_metrics.csv").open("x",encoding="utf-8-sig",newline="") as handle:
        rows=data["rows"]+data["baselines"]
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/"additional_saved_metrics.json").open("x",encoding="utf-8") as handle:
        json.dump({k:v for k,v in data.items() if k!="base"},handle,ensure_ascii=False,indent=2,allow_nan=False)
    outputs,plots=render(data,out)
    assert file_sha(data["base_data_path"])==data["base_data_sha256"]
    assert all(file_sha(root/p)==h for p,h in data["base"]["source_hashes"].items())
    manifest={"schema":"cd_trend_figure_manifest.v1","purpose":"现阶段已训练模型的冻结开发评估汇报，非最终测试",
        "script":str(Path(__file__).resolve()),"script_sha256":file_sha(__file__),
        "base_data":data["base_data_path"],"base_data_sha256":data["base_data_sha256"],
        "previous_manifest":data["previous_manifest_path"],"previous_manifest_sha256":data["previous_manifest_sha256"],
        "source_hashes":data["base"]["source_hashes"],"original_evaluation_sets":60,
        "training_seeds":list(SEEDS),"evaluation_scenes":list(SCENES),"network_updates":0,"new_evaluation_episodes":0,
        "main_figures":9,"auxiliary_figures":4,"figures":plots,"outputs":{p:file_sha(p) for p in outputs},
        "additional_data":str(out/"additional_saved_metrics.json"),"additional_data_sha256":file_sha(out/"additional_saved_metrics.json"),
        "table":str(table/"additional_saved_metrics.csv"),"table_sha256":file_sha(table/"additional_saved_metrics.csv"),
        "boundary":"原C/D数值、旧CSV/图片/模型不变；每4k冻结评估；无平滑或插值；主图不混CPU干预；不是训练loss曲线。"}
    with (out/"figure_manifest.json").open("x",encoding="utf-8") as handle:
        json.dump(manifest,handle,ensure_ascii=False,indent=2,allow_nan=False)
    archive=out/"C_D_完整评估图_趋势版_20261021.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in outputs:
            if p.endswith(".png"):
                z.write(p,arcname=str(Path(p).relative_to(out)))
    print(json.dumps({"status":"completed","main_figures":9,"auxiliary_figures":4,"archive":str(archive)},ensure_ascii=False))


if __name__=="__main__":
    run()
