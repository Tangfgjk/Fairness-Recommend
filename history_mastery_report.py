"""Record-weighted original-history mastery report; original artifacts unchanged."""
import csv
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from debias.io import ROOT,read_json,write_json,sha256
from paper_popularity_report import table,image,data_link,DS_NAMES


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def percent(v):return f'{100*float(v):.2f}%'


def render(out):
    out=Path(out).resolve()
    cfg=read_json(out/'config.json');summary=rows(out/'summary.csv');bins=rows(out/'mastery_bins.csv')
    lookup={(r['dataset'],r['cohort'],r['mode']):r for r in summary}
    hist={}
    for r in bins:hist.setdefault((r['dataset'],r['cohort'],r['mode']),[]).append(r)
    baseline=ROOT/'runs/探索性实验/e0_recommended_kc_mastery_seed2024_20261130/summary_all_N.csv'
    baseline_receipt=baseline.parent/'complete.json'
    baseline_hash=sha256(baseline)
    if read_json(baseline_receipt)['outputs'][baseline.relative_to(ROOT).as_posix()]!=baseline_hash:
        raise ValueError('Prior E0 mastery comparison changed')
    source_manifest=read_json(out/'source_manifest.json')
    source_manifest['files'][baseline.relative_to(ROOT).as_posix()]=baseline_hash
    source_manifest['files'][baseline_receipt.relative_to(ROOT).as_posix()]=sha256(baseline_receipt)
    write_json(out/'source_manifest.json',source_manifest)
    e0={(r['dataset'],int(r['N'])):r for r in rows(baseline) if r['precision']=='full_precision' and r['mode']=='KC_fractional'}
    paper=ROOT/'runs/论文格式文档统计'/out.name;paper.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharey=True)
    for ax,ds in zip(axes,cfg['datasets']):
        for cohort,offset,color in [('all',-.19,'#2868a2'),('test',.19,'#db9639')]:
            a=hist[ds,cohort,'KC_fractional']
            ax.bar(np.arange(10)+offset,[float(r['share']) for r in a],width=.36,color=color,
                   label='All-student historical records' if cohort=='all' else 'Test-student historical records')
        ax.set_title(DS_NAMES[ds]);ax.set_xticks(range(10),[f'{i/10:.1f}–{(i+1)/10:.1f}' for i in range(10)],rotation=45,ha='right',fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_xlabel('Saved KC mastery snapshot')
    axes[0].set_ylabel('Share of original record mass (repeats retained)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle('Original-response-record mastery distribution | Each response contributes one total unit',fontsize=12,y=.98)
    fig.subplots_adjust(left=.065,right=.99,top=.87,bottom=.27,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(paper/f'historical_record_mastery.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    css='body{font:16px/1.75 "Microsoft YaHei",Arial,sans-serif;color:#203244;background:#eef2f5;margin:0}main{max-width:1280px;margin:24px auto;padding:32px 40px;background:white}h1{font-size:28px;line-height:1.4}h2{margin-top:34px;border-bottom:2px solid #284e70;padding-bottom:8px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;border-bottom:1px solid #dce3e9;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f1f5fa}.scroll{overflow:auto}.note{border-left:4px solid #b68d31;padding:12px 18px;background:#fff8e9}.caption{font-size:14px;color:#596c7d}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold}a{color:#155c9a}@media(max-width:700px){main{margin:0;padding:16px}}'
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原始作答记录的知识点掌握度分布</title><style>'+css+'</style></head><body><main>',
       '<h1>原始作答记录的知识点掌握度占比：保留全部重复记录</h1><p class="caption">2026-11-30 · 正式三数据集 · 全体/训练/测试学生分别统计 · 无训练、无模型推断</p>',
       '<div class="note">本统计将与E0分析相同的已保存认知掌握度快照映射到原始历史记录，并非恢复每一次历史作答当时的掌握度轨迹。答对、答错与重复记录全部计入：同一学生同一题出现10次，就贡献10次。多知识点题按1/k分摊，使每条记录总权重为1。</div>']
    audit=read_json(out/'verification.json')['datasets']
    p.append('<h2>1. 原始记录范围</h2>')
    p.append(table(['数据集','全部学生','全部记录','训练记录','测试记录','去重学生−题对数（仅核验）','超出去重题对的重复记录'],
        [[DS_NAMES[r['dataset']],r['all_students'],r['all_records'],r['train_records'],r['test_records'],
          r['unique_student_exercise_pairs'],r['repeated_records_beyond_unique_pairs']] for r in audit]))
    p.append('<p>主表分母是全部原始记录数，不是去重后的题数或学生−题对数。代码可以先汇总同一学生−习题出现次数，再把次数作为权重投影到知识点；这与逐行累加等价，不会删除重复记录。</p>')
    for cohort,label in [('all','全部学生历史（主表）'),('test','测试学生历史（与E0同一学生队列）')]:
        p.append('<h2>2. '+label+'：知识点掌握度区间占比</h2>')
        p.append(table(['掌握度区间']+[DS_NAMES[ds] for ds in cfg['datasets']],
            [[hist[cfg['datasets'][0],cohort,'KC_fractional'][b]['bin']]+
             [percent(hist[ds,cohort,'KC_fractional'][b]['share']) for ds in cfg['datasets']] for b in range(10)]))
    p.append(image(paper/'historical_record_mastery.png','全部与测试学生原始作答记录掌握度区间分布'))
    p.append('<p>'+data_link(paper/'historical_record_mastery.pdf','下载原始作答分布图 PDF')+'</p>')
    p.append('<h2>3. 均值、范围与0.8附近占比</h2>')
    p.append(table(['数据集','范围','记录数','均值','最小','最大','低于0.8','≥0.8','位于[0.75,0.85]'],
        [[DS_NAMES[ds],{'all':'全体','train':'训练','test':'测试'}[cohort],lookup[ds,cohort,'KC_fractional']['original_record_count']]+
         [f"{float(lookup[ds,cohort,'KC_fractional'][k]):.4f}" for k in ('mean','min','max')]+
         [percent(lookup[ds,cohort,'KC_fractional'][k]) for k in ('below_0p8_share','at_least_0p8_share','within_0p75_0p85_share')]
         for ds in cfg['datasets'] for cohort in ('all','train','test')]))
    p.append('<h2>4. 与E0推荐作描述性对照</h2><p>原始历史按记录加权，长历史学生贡献更多；E0每人固定N题，因此各学生贡献相同。另列测试学生等权平均历史，作为权重一致的补充；该补充仍保留每名学生内部的重复记录，不做题目去重。</p>')
    p.append(table(['数据集','来源','掌握度均值','低于0.8','位于[0.75,0.85]'],
        [[DS_NAMES[ds],label,f"{float(r['mean']):.4f}",percent(r['below_0p8_share']),percent(r['within_0p75_0p85_share'])]
         for ds in cfg['datasets'] for label,r in [
             ('全体历史：原始记录加权',lookup[ds,'all','KC_fractional']),
             ('测试历史：原始记录加权',lookup[ds,'test','KC_fractional']),
             ('测试历史：学生等权',lookup[ds,'test','KC_test_student_macro']),
             ('E0 Top-10',e0[ds,10]),('E0 Top-50',e0[ds,50])]]))
    for mode,title in [('KC_actual_event_tags','原始作答行知识点标签（缺失时回退整题Q）'),
                       ('KC_full_associations','每条知识点关联完整计一次（不均分）'),
                       ('exercise_product','习题相关知识点掌握度乘积')]:
        p.append('<details><summary>核验/补充：'+title+'</summary>')
        p.append(table(['区间']+[DS_NAMES[ds]+' 全体' for ds in cfg['datasets']],
            [[hist[cfg['datasets'][0],'all',mode][b]['bin']]+[percent(hist[ds,'all',mode][b]['share']) for ds in cfg['datasets']] for b in range(10)]))
        p.append('</details>')
    p.append('<details><summary>训练学生历史的完整区间表</summary>')
    p.append(table(['区间']+[DS_NAMES[ds] for ds in cfg['datasets']],
        [[hist[cfg['datasets'][0],'train','KC_fractional'][b]['bin']]+[percent(hist[ds,'train','KC_fractional'][b]['share']) for ds in cfg['datasets']] for b in range(10)]))
    p.append('</details><h2>5. 方法边界和来源</h2>')
    p.append('<p>为与E0推荐分析一致，主统计使用整题Q矩阵关联知识点。Algebra2005的原始记录是步骤级，而Q是整题知识点并集，因此额外统计实际行concepts标签；Eedi行concepts缺失时使用Q，XES行标签与Q一致。不能把按整题Q折算的历史内容量直接说成逐步骤知识点真实练习次数。</p>')
    p.append('<p>掌握度源于front_features/stu2know_mastery.json固定快照，题目映射使用正式Q.txt，历史使用interactions_all.csv和student_split.csv。所有输入与此前E0诊断哈希相同。低于或高于0.8都是描述性分布，不能单独判断历史练习、推荐合理性或因果偏差；0.8是原人工推荐规则目标，不要求历史作答恰好围绕它分布。</p>')
    archive=paper/'原始作答掌握度统计与复现源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.json') and f.name!='complete.json':z.write(f,f.name)
        for rel in ('scripts/analyze_history_record_mastery.py','history_mastery_report.py','mastery_distribution.py',
                    'kc_popularity_audit.py','tests/test_history_record_mastery.py','scripts/run_final_dropzero_three_seeds.py','debias/io.py'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<p>'+data_link(archive,'下载原始记录口径统计、逐学生摘要、哈希与源码')+'</p><p class="caption">本HTML内嵌图、PDF和统计ZIP，可单独发送。</p></main></body></html>')
    (paper/'统计结果.html').write_text(''.join(p),encoding='utf-8')
    if sha256(baseline)!=baseline_hash:raise ValueError('E0 baseline changed while rendering')
    for name in ('summary.csv','mastery_bins.csv'):(paper/name).write_bytes((out/name).read_bytes())
    write_json(out/'report_location.json',{'report':(paper/'统计结果.html').relative_to(ROOT).as_posix()})
    files=[f for f in out.iterdir() if f.is_file() and f.name!='complete.json']+list(paper.iterdir())
    write_json(out/'complete.json',{'outputs':{f.relative_to(ROOT).as_posix():sha256(f) for f in files if f.is_file()},'renderer_sha256':sha256(Path(__file__))})
    print('Report: '+str(paper/'统计结果.html'),flush=True)
