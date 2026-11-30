"""Standalone report for original-record and frozen E0 forgetting distributions."""
import csv
from pathlib import Path
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from debias.io import ROOT,read_json,write_json,sha256
from paper_popularity_report import table,image,data_link,DS_NAMES


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def pct(value):return f'{100*float(value):.2f}%'


def render(out):
    out=Path(out).resolve();cfg=read_json(out/'config.json');stats=rows(out/'summary.csv');bins=rows(out/'forgetting_bins.csv')
    detail=rows(out/'recommended_forgetting_Top50.csv');composition=[]
    for ds in cfg['datasets']:
        for source in ('E0','rule'):
            for n in (10,50):
                selected=[r for r in detail if r['dataset']==ds and r['source']==source and int(r['rank'])<=n]
                zero=[r for r in selected if r['zero_forgetting']=='True']
                no_history=sum(int(r['KCs_in_retained_history'])==0 for r in zero)
                all_history=sum(int(r['KCs_in_retained_history'])==int(r['KC_count']) for r in zero)
                composition.append({'dataset':ds,'source':source,'N':n,'recommendation_slots':len(selected),'zero_slots':len(zero),
                    'zero_all_KCs_absent_from_retained_history':no_history,'zero_all_KCs_seen_in_retained_history':all_history,
                    'zero_mixed_seen_unseen_KCs':len(zero)-no_history-all_history})
    with (out/'zero_forgetting_composition.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(composition[0]));writer.writeheader();writer.writerows(composition)
    lookup={(r['dataset'],r['source'],r['cohort'],r['N'],r['mode']):r for r in stats}
    hist={}
    for r in bins:hist.setdefault((r['dataset'],r['source'],r['cohort'],r['N'],r['mode']),[]).append(r)
    def get(ds,source,cohort,n='',mode='exercise_mean'):return lookup[ds,source,cohort,str(n),mode]
    paper=ROOT/'runs/论文格式文档统计'/out.name;paper.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14,5.0),sharey=True)
    groups=[('history','all','','All-student original records','#8a939b'),
            ('history','test','','Test-student original records','#2868a2'),
            ('E0','test','10','E0 Top-10','#dc9636'),('E0','test','50','E0 Top-50','#259378')]
    for ax,ds in zip(axes,cfg['datasets']):
        for j,(source,cohort,n,label,color) in enumerate(groups):
            vals=hist[ds,source,cohort,n,'exercise_mean']
            ax.bar(np.arange(10)+(j-1.5)*.19,[float(r['share']) for r in vals],width=.18,color=color,label=label)
        ax.set(title=DS_NAMES[ds],xlabel='Exercise forgetting (mean over its Q-linked KCs)')
        ax.set_xticks(range(10),[f'{k/10:.1f}–{(k+1)/10:.1f}' for k in range(10)],rotation=45,ha='right',fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Share of records or recommendation slots')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle('Saved forgetting snapshot | Original records retain repetitions | E0 seed2024 | Zeros included',fontsize=12,y=.99)
    fig.subplots_adjust(left=.06,right=.99,top=.88,bottom=.30,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(paper/f'history_E0_forgetting.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    css='body{font:16px/1.75 "Microsoft YaHei",Arial,sans-serif;color:#203244;background:#eef2f5;margin:0}main{max-width:1300px;margin:24px auto;padding:32px 40px;background:white}h1{font-size:28px;line-height:1.4}h2{margin-top:34px;border-bottom:2px solid #284e70;padding-bottom:8px}h3{margin-top:24px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;border-bottom:1px solid #dce3e9;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f1f5fa}.scroll{overflow:auto}.note{border-left:4px solid #b68d31;padding:12px 18px;background:#fff8e9}.caption{font-size:14px;color:#596c7d}img{width:100%;height:auto}summary{cursor:pointer;font-weight:bold}a{color:#155c9a}@media(max-width:700px){main{margin:0;padding:16px}}'
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>历史作答与E0推荐的遗忘度区间分析</title><style>'+css+'</style></head><body><main>',
       '<h1>历史作答习题与E0推荐习题的遗忘度分布</h1><p class="caption">2026-11-30 · 正式三数据集 · E0 seed2024 · 历史逐记录、重复保留 · Top-10/50主表及全部N明细</p>',
       '<div class="note">主指标为习题遗忘度，即该学生对题目关联知识点的遗忘度均值。它与单知识点遗忘度的分布不同。历史和推荐均使用已有固定快照，不是历史每次作答当时的状态；不重新训练或生成遗忘度。</div>']
    for ds in cfg['datasets']:
        a,b,c=get(ds,'history','all'),get(ds,'E0','test',10),get(ds,'E0','test',50)
        p.append('<p><strong>'+DS_NAMES[ds]+'：</strong>全体历史记录的习题遗忘度均值为 '+f"{float(a['mean']):.4f}"+
                 '，E0 Top-10/50分别为 '+f"{float(b['mean']):.4f} / {float(c['mean']):.4f}"+
                 '；E0 Top-10中零遗忘值占 '+pct(b['zero_share'])+'，位于[0.75,0.85]的占 '+pct(b['within_0p75_0p85_share'])+'。</p>')
    p.append('<h2>1. 习题遗忘度区间：历史与推荐并列</h2><p>全部历史包括训练和测试学生，测试历史只包含与E0相同的测试学生；两者按原始作答记录加权，答对、答错、重复均计入。E0每名学生推荐N道，按推荐位置计数。区间左闭右开，最后[0.9,1.0]包含1；0值包含在第一格，并在汇总中单独列出。</p>')
    for ds in cfg['datasets']:
        p.append('<h3>'+DS_NAMES[ds]+'</h3>')
        p.append(table(['遗忘度区间','全部历史记录','测试历史记录','E0 Top-10','E0 Top-50'],
            [[hist[ds,'history','all','','exercise_mean'][i]['bin']]+
             [pct(hist[ds,source,cohort,n,'exercise_mean'][i]['share']) for source,cohort,n in
              [('history','all',''),('history','test',''),('E0','test','10'),('E0','test','50')]] for i in range(10)]))
    p.append(image(paper/'history_E0_forgetting.png','历史和E0推荐的习题遗忘度区间分布'))
    p.append('<p>'+data_link(paper/'history_E0_forgetting.pdf','下载遗忘度分布图 PDF')+'</p>')
    p.append('<h2>2. 0值、0.8附近与人工规则对照</h2>')
    chosen=[('history','all','','全部历史记录'),('history','test','','测试历史记录'),
            ('history','test_student_macro','','测试历史（学生等权）'),('E0','test','10','E0 Top-10'),('E0','test','50','E0 Top-50'),
            ('rule','test','10','人工规则 Top-10'),('rule','test','50','人工规则 Top-50')]
    p.append(table(['数据集','来源','均值','中位数','零值占比','≥0.8','位于[0.75,0.85]'],
        [[DS_NAMES[ds],label,f"{float(get(ds,source,cohort,n)['mean']):.4f}",f"{float(get(ds,source,cohort,n)['weighted_median']):.4f}"]+
         [pct(get(ds,source,cohort,n)[k]) for k in ('zero_share','at_least_0p8_share','within_0p75_0p85_share')]
         for ds in cfg['datasets'] for source,cohort,n,label in chosen]))
    p.append('<p>主历史表中长历史学生权重较大；E0各学生贡献相同。测试历史学生等权列保留每个学生内部的重复记录，额外对齐学生权重。人工规则也受掌握度及候选范围限制，不保证遗忘度恰好为0.8，所以原规则参照比直接要求所有题接近0.8更有解释力。</p>')
    p.append('<h2>3. 0值不能直接当成“完全没有遗忘”</h2><p>现有代码的时间遗忘生成式为1−exp(−间隔/θ)，未观测知识点默认赋0，最近练习的知识点也可能接近或等于0。因此零值可能有不同来源，不能全部解释成记忆好。对于另外两个数据集的历史快照，本次只读取已有值，不重新宣称其预处理来源已完全核验。</p>')
    p.append('<p>此前“删除0遗忘边”是训练/传播图协议，可能还涉及关系标签保留两位小数后的0边；它不等于删除原始作答记录、知识点状态矩阵中的0值或推断候选。这份分布统计保留所有0值。已保存Top50明细同时记录关联知识点是否出现在当前保留历史中；没有出现也不自动等于学生从未练习过。</p>')
    p.append(table(['数据集','来源','N','推荐位置数','零值位置数','零值且全部KC无历史','零值且全部KC有历史','零值且混合有/无历史'],
        [[DS_NAMES[r['dataset']],r['source'],r['N'],r['recommendation_slots'],r['zero_slots'],
          r['zero_all_KCs_absent_from_retained_history'],r['zero_all_KCs_seen_in_retained_history'],r['zero_mixed_seen_unseen_KCs']]
         for r in composition if r['source']=='E0']))
    p.append('<p>在E0 Top-10的零值推荐中，Eedi有742/785（94.52%）、Algebra2005有398/636（62.58%）、XES有450/451（99.78%）对应全部关联知识点未出现在当前保留历史中。由此不能将这些零值都视为“已学但完全没有遗忘”。若允许推荐新知识内容，这不自动等于错误；若只解释复习需求，则需区分未观测默认0与已练习知识点的时间遗忘。本表零值按保存KC值重建的均值严格等于0判断，六位小数存储或两位小数关系标签还可能把极小正值舍入为0。</p>')
    for mode,title in [('KC_fractional','单知识点遗忘度（每题1/k权重）'),('KC_actual_event_tags','历史原始行知识点标签（步骤级核验）')]:
        p.append('<details><summary>补充：'+title+'</summary>')
        for ds in cfg['datasets']:
            p.append('<h3>'+DS_NAMES[ds]+'</h3>')
            selection=[('history','all',''),('history','test','')] if mode=='KC_actual_event_tags' else [('history','all',''),('E0','test','10'),('E0','test','50')]
            p.append(table(['区间']+[('全部历史' if c=='all' else '测试历史') if s=='history' else s+' Top-'+n for s,c,n in selection],
                [[hist[(ds,)+selection[0]+(mode,)][i]['bin']]+[pct(hist[ds,s,c,n,mode][i]['share']) for s,c,n in selection] for i in range(10)]))
        p.append('</details>')
    p.append('<h2>4. 范围与来源核验</h2>')
    audit=read_json(out/'verification.json')['datasets']
    p.append(table(['数据集','全部记录','训练记录','测试记录','E0测试学生','从KC均值重建与保存习题值最大误差'],
        [[DS_NAMES[r['dataset']],r['all_history_records'],r['train_history_records'],r['test_history_records'],r['test_students'],
          f"{r['exercise_mean_vs_saved_max_error']:.2g}"] for r in audit]))
    p.append('<p>知识点状态取front_features/stu2know_forget.json，按正式Q重建习题遗忘度，并与图中stu2ex_forget.json对照（允许保存六位小数的舍入差）。全部N的E0/人工规则平均遗忘度与此前联合规则诊断一致；每条直方图另以布尔区间求和核验。知识点分摊加权均值与习题均值相同，但二者直方图不要求相同。Algebra2005的步骤标签与整题Q差异另表保留。</p>')
    p.append('<p>分布是时间遗忘估计的描述，不是实际忘记题目的比例；较高或较低本身不代表推荐质量好坏。不同数据集状态和时间标定不同，不将跨数据集均值直接解释为真实记忆差异。</p>')
    archive=paper/'历史与推荐遗忘度统计及源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.json') and f.name!='complete.json':z.write(f,f.name)
        for rel in ('scripts/analyze_history_e0_forgetting.py','forgetting_distribution_report.py','mastery_distribution.py',
                    'kc_popularity_audit.py','scripts/analyze_e0_paper_fig1.py','scripts/analyze_e0_kc_popularity.py',
                    'scripts/run_final_dropzero_three_seeds.py','tests/test_forgetting_distribution.py','debias/io.py'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<p>'+data_link(archive,'下载全部N统计、Top50明细、历史摘要、哈希及源码')+'</p><p class="caption">本HTML嵌入图、PDF与ZIP，可单独发送。</p></main></body></html>')
    (paper/'统计结果.html').write_text(''.join(p),encoding='utf-8')
    for name in ('summary.csv','forgetting_bins.csv'):(paper/name).write_bytes((out/name).read_bytes())
    write_json(out/'report_location.json',{'report':(paper/'统计结果.html').relative_to(ROOT).as_posix()})
    files=[f for f in out.iterdir() if f.is_file() and f.name!='complete.json']+list(paper.iterdir())
    write_json(out/'complete.json',{'outputs':{f.relative_to(ROOT).as_posix():sha256(f) for f in files if f.is_file()},'renderer_sha256':sha256(Path(__file__))})
    print('Report: '+str(paper/'统计结果.html'),flush=True)
