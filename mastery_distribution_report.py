"""Compact mastery-range report from the frozen E0 audit."""
import csv
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from debias.io import ROOT,read_json,write_json,sha256
from paper_popularity_report import table,image,data_link,DS_NAMES


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def render(out):
    stats=rows(out/'summary_all_N.csv');bins=rows(out/'mastery_bins_all_N.csv');cfg=read_json(out/'config.json')
    paper=ROOT/'runs/论文格式文档统计'/out.name;paper.mkdir(parents=True,exist_ok=True)
    lookup={(r['dataset'],int(r['N']),r['precision'],r['mode']):r for r in stats}
    blookup={}
    for r in bins:blookup.setdefault((r['dataset'],int(r['N']),r['precision'],r['mode']),[]).append(r)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,2,figsize=(12,9.4),sharex=True,sharey=True)
    for i,ds in enumerate(cfg['datasets']):
        for j,n in enumerate((10,50)):
            ax=axes[i,j]
            for mode,offset,color in [('KC_fractional',-.19,'#2d6caf'),('exercise_product',.19,'#db9534')]:
                a=blookup[ds,n,'full_precision',mode]
                ax.bar(np.arange(10)+offset,[float(r['share']) for r in a],width=.36,color=color,
                       label='Individual KC mastery (fractional)' if mode=='KC_fractional' else 'Exercise KC-mastery product')
            ax.set_title(DS_NAMES[ds]+f' | Top-{n}')
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
            ax.set_xticks(range(10),[f'{k/10:.1f}–{(k+1)/10:.1f}' for k in range(10)],rotation=40,ha='right',fontsize=8)
            if j==0:ax.set_ylabel('Share of recommendation exposure')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle('Frozen E0 seed2024 | Full-precision cognitive mastery distributions',fontsize=13,y=.99)
    fig.subplots_adjust(left=.07,right=.99,top=.95,bottom=.10,hspace=.25,wspace=.08)
    for ext in ('png','pdf'):fig.savefig(paper/f'E0_mastery_distributions.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    css='body{font:16px/1.75 "Microsoft YaHei",Arial,sans-serif;color:#203244;background:#eef2f5;margin:0}main{max-width:1280px;margin:24px auto;padding:32px 40px;background:white}h1{font-size:28px;line-height:1.4}h2{margin-top:34px;border-bottom:2px solid #284e70;padding-bottom:8px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;border-bottom:1px solid #dce3e9;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f1f5fa}.scroll{overflow:auto}.note{border-left:4px solid #b68d31;padding:12px 18px;background:#fff8e9}.caption{font-size:14px;color:#596c7d}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold}a{color:#155c9a}@media(max-width:700px){main{margin:0;padding:16px}}'
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E0推荐知识点掌握度区间分布</title><style>'+css+'</style></head><body><main>',
       '<h1>E0推荐习题中，知识点掌握度落在哪些区间？</h1><p class="caption">2026-11-30 · 冻结seed2024 · 正式测试学生 · Top-10/50主表，全部Top-5～50 CSV · 未训练或推断模型</p>',
       '<p>主统计是推荐习题涉及的单个知识点掌握度：一道题关联k个知识点，每个知识点以1/k权重计入分布，使每道推荐题总权重为1。相同题推荐给不同学生时，使用各学生自己的掌握度；同一学生多个推荐题涉及同一知识点时，按实际推荐曝光重复计入。</p>']
    for ds in cfg['datasets']:
        s=lookup[ds,10,'full_precision','KC_fractional']
        best=sorted(blookup[ds,10,'full_precision','KC_fractional'],key=lambda r:float(r['share']),reverse=True)[:2]
        p.append('<p><strong>'+DS_NAMES[ds]+' Top-10：</strong>占比最高的两个区间为 '+
                 '、'.join(r['bin']+'（'+f"{100*float(r['share']):.2f}%"+'）' for r in best)+
                 f"；知识点掌握度均值为 {float(s['mean']):.4f}，低于0.8的曝光占比为 {100*float(s['below_0p8_share']):.2f}%。</p>")
    p.append('<h2>1. 单个知识点掌握度：区间占比</h2><p>使用前置模型保存的全精度知识点掌握度，不先四舍五入。区间左闭右开，最后[0.9,1.0]包含1。</p>')
    columns=[(ds,n) for ds in cfg['datasets'] for n in (10,50)]
    p.append(table(['掌握度区间']+[DS_NAMES[ds]+f' Top-{n}' for ds,n in columns],
        [[blookup[columns[0][0],columns[0][1],'full_precision','KC_fractional'][b]['bin']]+
         [f"{100*float(blookup[ds,n,'full_precision','KC_fractional'][b]['share']):.2f}%" for ds,n in columns] for b in range(10)]))
    p.append('<h2>2. 与0.8目标的关系及实际范围</h2>')
    p.append(table(['数据集','N','学生数','均值','中位数','最小值','最大值','低于0.8','≥0.8','位于[0.75,0.85]'],
        [[DS_NAMES[ds],n,lookup[ds,n,'full_precision','KC_fractional']['test_students']]+
         [f"{float(lookup[ds,n,'full_precision','KC_fractional'][key]):.4f}" for key in ('mean','weighted_median','min','max')]+
         [f"{100*float(lookup[ds,n,'full_precision','KC_fractional'][key]):.2f}%" for key in ('below_0p8_share','at_least_0p8_share','within_0p75_0p85_share')] for ds,n in columns]))
    p.append('<div class="note">这些是前置认知模型估计的状态，不是直接观测的正确率。原人工规则同时考虑掌握与遗忘，并非所有推荐知识点都必须等于或超过0.8；知识点低于0.8本身也不能直接判定推荐不合理。</div>')
    p.append('<h2>3. 区分单个知识点掌握度与整题掌握度乘积</h2>')
    p.append(image(paper/'E0_mastery_distributions.png','知识点掌握度和题目知识点掌握度乘积分布'))
    p.append('<p>'+data_link(paper/'E0_mastery_distributions.pdf','下载分布图PDF')+'</p>')
    p.append('<p>例如一题涉及两个知识点，各自掌握度为0.8，则单知识点均值为0.8，整题乘积为0.64。原Ada使用题目相关知识点掌握度乘积，不能将主表的知识点分布直接当成原Ada的输入分布。</p>')
    p.append(table(['数据集','N','单KC均值','整题乘积均值','整题乘积<0.8','整题乘积位于[0.75,0.85]'],
        [[DS_NAMES[ds],n,f"{float(lookup[ds,n,'full_precision','KC_fractional']['mean']):.4f}",
          f"{float(lookup[ds,n,'full_precision','exercise_product']['mean']):.4f}",
          f"{100*float(lookup[ds,n,'full_precision','exercise_product']['below_0p8_share']):.2f}%",
          f"{100*float(lookup[ds,n,'full_precision','exercise_product']['within_0p75_0p85_share']):.2f}%"] for ds,n in columns]))
    for precision,mode,title in [('full_precision','KC_full_associations','每个知识点关联计一次（不分摊）'),
                                  ('Ada_relation_2dp','KC_fractional','原Ada评价使用的两位小数关系掌握度')]:
        p.append('<details><summary>核验：'+title+'</summary>')
        p.append(table(['掌握度区间']+[DS_NAMES[ds]+f' Top-{n}' for ds,n in columns],
            [[blookup[columns[0][0],columns[0][1],precision,mode][b]['bin']]+
             [f"{100*float(blookup[ds,n,precision,mode][b]['share']):.2f}%" for ds,n in columns] for b in range(10)]))
        p.append('</details>')
    p.append('<h2>4. 来源与核验</h2><p>E0全题库分数和Top50与此前存档逐项核对；主掌握度来自front_features/stu2know_mastery.json，全精度整题乘积均值与原规则诊断对照一致。两位小数掌握度取自test_triples.txt的mlkc关系，以其乘积重算全部N的Ada，与正式E0评价一致。区间计数同时通过独立布尔条件计数核验。未改动任何模型、原数据或既有报告。</p>')
    archive=paper/'掌握度统计与复现源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and f.suffix in ('.csv','.json') and f.name!='complete.json':z.write(f,f.name)
        for rel in ('mastery_distribution.py','mastery_distribution_report.py','scripts/analyze_e0_mastery_distribution.py',
                    'tests/test_mastery_distribution.py','scripts/analyze_e0_paper_fig1.py','scripts/run_final_dropzero_three_seeds.py','debias/io.py'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<p>'+data_link(archive,'下载全部N统计、逐题/知识点明细、哈希与复现源码')+'</p><p class="caption">本HTML内嵌图像、PDF和ZIP，可单独发送。</p></main></body></html>')
    (paper/'统计结果.html').write_text(''.join(p),encoding='utf-8')
    for name in ('summary_all_N.csv','mastery_bins_all_N.csv'):(paper/name).write_bytes((out/name).read_bytes())
    write_json(out/'report_location.json',{'report':(paper/'统计结果.html').relative_to(ROOT).as_posix()})
    files=[f for f in out.iterdir() if f.is_file() and f.name!='complete.json']+list(paper.iterdir())
    write_json(out/'complete.json',{'outputs':{f.relative_to(ROOT).as_posix():sha256(f) for f in files if f.is_file()},'renderer_sha256':sha256(Path(__file__))})
    print('Report: '+str(paper/'统计结果.html'),flush=True)
