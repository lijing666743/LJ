"""Figures from verified saved CSVs; never load models or run environments."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image,ImageOps,ImageDraw

from src.analysis.ablation_review_20261102 import ROOT,TABLES,AUDIT,sha,publish_json
from src.analysis.ablation_review_20261030_figures import style,COLORS

OUT=ROOT/'plots/ablations/review_20261102'
ORDER=['D','D-Shared','D-LR','D−Event','Shared−Event','D−TX-Pair','D−Responsibility','Shared−Responsibility','Shared+Uniform-TD']
NAMES={'D':'原D：双路径','D-Shared':'共享：责任TD开启','D-LR':'提高Route编码器LR','D−Event':'双路径：事件Q关闭',
 'Shared−Event':'共享：事件Q关闭','D−TX-Pair':'双路径：TX成对监督关闭','D−Responsibility':'双路径：责任TD关闭',
 'Shared−Responsibility':'共享：责任TD关闭','Shared+Uniform-TD':'共享：均分TD'}
PALETTE={**COLORS,'Shared+Uniform-TD':'#E69F00'}
SAVED=[]


def rows(name):
    return list(csv.DictReader((TABLES/name).open(encoding='utf-8-sig',newline='')))


def save(fig,name,caption):
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[]
    for suffix in ('png','svg','pdf'):
        path=OUT/f'{name}.{suffix}'
        fig.savefig(path,dpi=180,facecolor='white')
        paths.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    SAVED.append({'name':name,'caption':caption,'paths':paths})


def grid(ax):
    ax.grid(color='#E3E8EC',linewidth=.7);ax.set_axisbelow(True)


def overview():
    data={r['variant']:r for r in rows('development_final40k.csv')}
    fig,axes=plt.subplots(1,2,figsize=(15,7.5),sharey=True)
    y=np.arange(len(ORDER));colors=[PALETTE[v] for v in ORDER]
    for ax in axes:grid(ax)
    rates=[100*float(data[v]['completion_ratio']) for v in ORDER]
    axes[0].barh(y,rates,color=colors,height=.62)
    axes[0].set_xlim(0,82);axes[0].set_xlabel('任务完成率（%）')
    axes[0].set_yticks(y,[NAMES[v] for v in ORDER]);axes[0].invert_yaxis()
    for i,(v,rate) in enumerate(zip(ORDER,rates)):
        axes[0].text(rate+.6,i,f"{data[v]['completed']}/605",va='center',fontsize=10)
    energy=[float(data[v]['energy_per_completed_task_j']) for v in ORDER]
    axes[1].scatter(energy,y,c=colors,s=65,zorder=3)
    axes[1].set_xlim(.413,.465);axes[1].set_xlabel('总执行能耗 / 总完成数（J/完成）')
    for i,value in enumerate(energy):axes[1].text(value+.0006,i,f'{value:.4f}',va='center',fontsize=10)
    fig.suptitle('已完成消融总览：旧开发集、训练seed42、固定40k（每组605任务）',fontsize=15)
    fig.text(.02,.025,'单训练seed描述；总能耗与时延详见CSV。此图不与2373任务独立验证集混合。',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.94]);save(fig,'01_completed_development_ablations','九种配置，完成量与单位完成执行能耗；无误差条，不宣称显著。')


def credit():
    data={r['variant']:r for r in rows('shared_credit_two_training_seeds.csv')}
    fig,axes=plt.subplots(2,2,figsize=(13.7,9.7))
    groups=[('responsibility','责任TD开启','#0072B2','o'),('off','责任TD关闭','#67747E','s'),('uniform','均分TD','#E69F00','^')]
    specs=[('completion_ratio','任务完成率（%）',100),('total_energy_j','总执行能耗（J）',1),
           ('energy_per_completed_task_j','总能耗 / 总完成数（J/完成）',1),('completed_task_weighted_e2e_delay_s','完成数加权时延（s）',1)]
    for ax,(field,label,scale) in zip(axes.flat,specs):
        for prefix,name,color,marker in groups:
            values=[scale*float(data[prefix+str(seed)][field]) for seed in (42,43)]
            ax.plot([42,43],values,color=color,marker=marker,label=name,linewidth=1.8,markersize=7)
            if field=='completion_ratio':
                for seed,value in zip((42,43),values):
                    offset={'responsibility':11,'off':-14,'uniform':-24}[prefix]
                    ax.annotate(f'{value:.2f}%',(seed,value),xytext=(0,offset),textcoords='offset points',ha='center',color=color,fontsize=10)
        ax.set_xticks([42,43],['seed42','seed43']);ax.set_xlim(41.82,43.18);ax.set_ylabel(label);grid(ax)
    axes[0,0].set_ylim(67.5,77.2);axes[0,0].legend(loc='upper right',fontsize=10)
    fig.suptitle('共享结构三组信用对照：两训练seed、固定40k、同20场景（每组2373任务）',fontsize=14)
    fig.text(.02,.015,'横轴是独立训练seed，连线仅帮助配对阅读，不是训练收敛曲线；无误差条或显著性标记。',fontsize=10)
    fig.tight_layout(rect=[0,.045,1,.94]);save(fig,'02_shared_credit_two_seeds','六个真实最终点；两训练seed，不把20场景当训练重复。')


def curves():
    data=rows('verified_development_checkpoints.csv')
    panels=[('结构和学习率',['D','D-Shared','D-LR']),('事件Q辅助监督',['D','D−Event','D-Shared','Shared−Event']),
            ('双路径：TX与责任TD',['D','D−TX-Pair','D−Responsibility']),('共享：责任/均分仅有最终点',['D-Shared','Shared−Responsibility','Shared+Uniform-TD'])]
    fig,axes=plt.subplots(2,2,figsize=(15.4,10),sharex=True,sharey=True)
    for ax,(title,variants) in zip(axes.flat,panels):
        for variant in variants:
            selected=sorted([r for r in data if r['variant']==variant],key=lambda r:int(r['training_steps']))
            x=[int(r['training_steps'])/1000 for r in selected];y=[100*float(r['completion_ratio']) for r in selected]
            final_only=len(selected)==1
            ax.plot(x,y,marker='*' if final_only else 'o',linestyle='None' if final_only else '-',
                color=PALETTE[variant],label=variant+('（仅40k）' if final_only else ''),markersize=12 if final_only else 4.5,linewidth=1.7)
        ax.set_title(title);ax.set_ylim(0,100);ax.set_xlim(2,42);ax.set_xticks([4,8,16,24,32,40]);grid(ax);ax.legend(fontsize=8.8,loc='lower right')
    for ax in axes[:,0]:ax.set_ylabel('冻结开发评估完成率（%）')
    for ax in axes[-1,:]:ax.set_xlabel('累计真实训练步数（千步）')
    fig.suptitle('保存并核验的学习曲线：seed42，605任务开发集；固定40k报告',fontsize=15)
    fig.text(.02,.015,'每点来自原始冻结评估；不平滑、不挑最好中间点。Shared责任OFF与均分只有40k点，不补画中途曲线。',fontsize=10)
    fig.tight_layout(rect=[0,.045,1,.94]);save(fig,'03_verified_checkpoint_curves','原始冻结开发曲线与最终点；不能据此宣称理论收敛。')


def scene_effects():
    data=rows('credit_paired_scene_differences.csv')
    fig,axes=plt.subplots(2,1,figsize=(13.8,8),sharex=True,sharey=True)
    for ax,seed in zip(axes,(42,43)):
        for contrast,label,color in [('responsibility_minus_off','责任ON − OFF','#0072B2'),('responsibility_minus_uniform','责任ON − 均分','#E69F00')]:
            selected=sorted([r for r in data if int(r['training_seed'])==seed and r['contrast']==contrast],key=lambda r:int(r['evaluation_seed']))
            ax.plot(range(20),[int(r['completed_difference']) for r in selected],marker='o',linewidth=1.5,label=label,color=color)
        ax.axhline(0,color='#555555',linewidth=1);ax.set_title(f'训练seed{seed}');ax.set_ylabel('完成任务数之差');ax.legend(fontsize=10);grid(ax)
    axes[-1].set_xticks([0,5,10,15,19],['00','05','10','15','19']);axes[-1].set_xlabel('共同验证场景seed后两位（完整前缀20261031）')
    fig.suptitle('责任TD逐场景收益：同时呈现正、负差值',fontsize=15)
    fig.text(.02,.02,'每行只有一个训练seed；20个场景不是20次独立训练。横轴仅为场景编号，不表示时间或难度顺序。',fontsize=10)
    fig.tight_layout(rect=[0,.055,1,.94]);save(fig,'04_credit_scene_differences','逐场景配对差值，展示异质性；不构成训练seed置信区间。')


def main():
    style();plt.rcParams.update({'font.size':10.5})
    names=('development_final40k.csv','verified_development_checkpoints.csv','shared_credit_two_training_seeds.csv','credit_paired_scene_differences.csv')
    before={name:sha(TABLES/name) for name in names}
    overview();credit();curves();scene_effects()
    if any(sha(TABLES/name)!=expected for name,expected in before.items()):raise ValueError('Plot input changed')
    qa=OUT/'qa';qa.mkdir(parents=True,exist_ok=True)
    board=Image.new('RGB',(1600,1240),'white');draw=ImageDraw.Draw(board)
    for index,item in enumerate(SAVED):
        png=ROOT/item['paths'][0]
        with Image.open(png) as image:
            image.load()
            if min(image.size)<900:raise ValueError('Export resolution too small')
            tile=ImageOps.contain(image.convert('RGB'),(790,580))
            x=(index%2)*800;y=(index//2)*620
            draw.text((x+8,y+5),item['name'],fill='black');board.paste(tile,(x,y+28))
        ET.parse(ROOT/item['paths'][1])
        if not (ROOT/item['paths'][2]).read_bytes().startswith(b'%PDF'):raise ValueError('PDF export invalid')
    contact=qa/'contact_sheet.png';board.save(contact)
    contract={'status':'GENERATED_PENDING_VISUAL_QA','purpose':'Research review only; no automatic manuscript include',
        'figures':SAVED,'input_csv_sha256':before,'output_sha256':{path:sha(ROOT/path) for item in SAVED for path in item['paths']},
        'source_script':'src/analysis/ablation_review_20261102_figures.py','source_script_sha256':sha(__file__),
        'data_validation_sha256':sha(AUDIT/'data_validation.json'),'evaluation_sets_kept_separate':True,
        'uncertainty':'No error bars: only one seed per legacy ablation and two credit training seeds',
        'missing_curves':'Shared responsibility-OFF and Uniform development results have only final40k points',
        'smoothing':'none','font':'Microsoft YaHei','palette':'Existing repository colorblind-friendly palette',
        'unavailable_shared_style_bank':'didgm style paths absent; established repository style retained',
        'qa_contact_sheet':contact.relative_to(ROOT).as_posix(),'regeneration':'D:/Miniconda/python.exe -B -X utf8 -m src.analysis.ablation_review_20261102_figures'}
    publish_json(OUT/'figure_contract.json',contract)
    print(json.dumps({'status':'GENERATED','figures':len(SAVED),'exports':len(SAVED)*3,'qa':str(contact)},ensure_ascii=False))


if __name__=='__main__':main()
