"""Scientific figures and a self-contained HTML for frozen E0 diagnostics."""
import base64
import csv
from html import escape
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from debias.io import ROOT, read_json, sha256, write_json

VIEW_NAMES={'all_attempts':'全部学生历史作答次数（主口径）',
            'train_attempts':'仅训练学生历史作答次数',
            'all_unique_users':'全部学生去重练习人数'}
DS_NAMES={'Eedi':'Eedi','algebra2005':'Algebra2005','XES3G5M-sub-small':'XES'}
VIEW_EN={'all_attempts':'All-student attempt counts',
         'train_attempts':'Train-student attempt counts','all_unique_users':'All-student unique-user counts'}
COLORS=['#2166f3','#228b43','#e54848']


def figures(folder,data):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
    part=data['partition']
    size=sum(part['item_counts'])
    cuts=part['cuts']
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.25),sharey=True)
    for ax,n in zip(axs,(10,50)):
        for label,color,style,width in [('Reference history','#161616','-',1.7),('Test history','#909090','--',1.6),
                                       ('Rule','#e18516','-',1.8),('E0','#185ee8','-',2.1)]:
            ax.plot(np.arange(size+1),data['curves'][str(n)][label],color=color,ls=style,lw=width,label=label)
        for cut in sorted(set(cuts)):
            ax.axvline(cut,color='#9b9b9b',lw=.8,ls=':')
        edges=[0,*cuts,size]
        for c,a,b in zip('HMT',edges[:-1],edges[1:]):
            if b>a: ax.text((a+b)/2,1.015,c,ha='center',transform=ax.get_xaxis_transform(),fontsize=10)
        ax.set(xlim=(0,size),ylim=(0,1.005),xlabel='Item rank (same historical order)',title=f'Top-{n}',
               ylabel='Cumulative share' if n==10 else '')
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_title(f'Top-{n}',y=1.10)
        ax.grid(axis='y',alpha=.16)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,frameon=False)
    fig.suptitle(f"{DS_NAMES[data['dataset']]} | {VIEW_EN[data['view']]}",y=.99,fontsize=12)
    fig.subplots_adjust(left=.07,right=.985,top=.76,bottom=.21,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(folder/f'item_cumulative.{ext}',dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(1,5,figsize=(14.3,4.3),sharey=True)
    for ax,key in zip(axs,['History','E0@10','Rule@10','E0@50','Rule@50']):
        values=np.array(data['bars'][key])
        bottom=np.zeros(3)
        for j,c in enumerate('HMT'):
            ax.bar(np.arange(3),values[:,j],bottom=bottom,color=COLORS[j],width=.65,
                   edgecolor='white',linewidth=.6,label=c)
            bottom+=values[:,j]
        labels=[f"G{g+1}\n(n={r['students']})" for g,r in enumerate(data['group_audit'])]
        ax.set_xticks(range(3),labels)
        ax.set(title=key,ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',alpha=.12)
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Mean per-student category share')
    fig.supxlabel('Historical-popularity contact group (G1: highest H share; G3: lowest)',y=.025,fontsize=10)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.895))
    fig.suptitle(f"{DS_NAMES[data['dataset']]} | {VIEW_EN[data['view']]}",y=.98,fontsize=12)
    fig.subplots_adjust(left=.055,right=.99,top=.73,bottom=.23,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(folder/f'user_group_categories.{ext}',dpi=180)
    plt.close(fig)


def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def pct(v):return f'{100*v:.2f}%'
def pp(v):return f'{100*v:+.2f}'


def data_link(path,label):
    mime='application/pdf' if path.suffix=='.pdf' else 'application/zip'
    return f'<a download="{escape(path.name)}" href="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}">{escape(label)}</a>'


def image(path,alt):
    return '<img alt="'+escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def render_report(out):
    config=read_json(out/'config.json')
    datasets=config['datasets']
    data={}
    for view in config['views']:
        for ds in datasets:
            folder=out/view/ds
            d=read_json(folder/'plot_data.json')
            figures(folder,d)
            data[view,ds]=d
    main=[r for ds in datasets for r in data['all_attempts',ds]['summaries']]
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
       '<title>E0历史流行度诊断与教育需求对照</title><style>',
       'body{font:16px/1.7 "Microsoft YaHei",Arial,sans-serif;color:#172331;margin:0;background:#eef2f5}main{max-width:1250px;margin:24px auto;background:white;padding:36px 44px}h1{line-height:1.35;font-size:30px}h2{margin-top:42px;border-bottom:2px solid #214c7c;padding-bottom:8px}h3{margin-top:28px}p{max-width:1100px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #dce2e7;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f1f5fa}img{display:block;width:100%;height:auto;margin:12px 0}.scroll{overflow:auto}.note{padding:14px 18px;border-left:4px solid #d08a23;background:#fff8eb}.caption{font-size:14px;color:#4d5c6c}.meta{color:#637183}summary{cursor:pointer;font-weight:bold}details{margin:20px 0}a{color:#185ca0}.download{display:flex;gap:22px;flex-wrap:wrap}code{font-size:13px;overflow-wrap:anywhere}@media(max-width:700px){main{padding:18px;margin:0}h1{font-size:24px}}@media print{body{background:white}main{margin:0;padding:0}details{display:block}h2{break-after:avoid}img,table{break-inside:avoid}.download{display:none}}',
       '</style></head><body><main><h1>E0 是否把推荐推向历史热门题？</h1>',
       '<p class="meta">2026-11-28 · 冻结 E0 / seed 2024 · 测试学生 Top-10、Top-50 · 未进行训练或模型推断</p>',
       '<p><strong>主结论：未发现跨三个数据集一致的“相对历史练习分布放大热门题曝光”现象。</strong>三个数据集 E0 的 H 份额均低于测试学生历史。相对人工教育规则，XES 有方向稳定的热门份额增加，Eedi 的差距较小且 Top-10 对去重口径敏感；Algebra2005 推荐几乎全部落在历史尾部，这种方向在规则参照中也存在。历史热门倾向、推荐集中和偏离教育需求是不同问题，不能互相替代。</p>']
    for ds in datasets:
        r10,r50=data['all_attempts',ds]['summaries']
        p.append(f"<p><strong>{DS_NAMES[ds]}：</strong>Top-10 中 E0 的 H 组占比为 {pct(r10['E0_H'])}，人工规则为 {pct(r10['rule_H'])}，相差 {pp(r10['E0_minus_rule_H'])} 个百分点；Top-50 的差值为 {pp(r50['E0_minus_rule_H'])} 个百分点。相对测试学生自身历史，两个 N 的差值分别为 {pp(r10['E0_minus_history_H'])}、{pp(r50['E0_minus_history_H'])} 个百分点。</p>")
    p.append('<div class="note">H 是累计贡献约 20% 历史记录的热门题组，M 约 60%，T 约 20%；边界并列题整体保留，所以实际比例可能偏离目标。这里的“流行度”表示历史练习频次，不是学生喜好。人工规则是原 (掌握度 0.8，遗忘度 0.8) 联合距离的最优排序，不是真实学习增益的最优解。</div>')
    p.append('<h2>1. 主结果：同时对照历史和人工规则</h2><p>下表每行按全部测试学生等权平均。H 差值为正表示 E0 比参照多推荐热门题，负值表示更少；数值本身不证明这种差异不合理。</p>')
    p.append(table(['数据集','N','学生数','历史 H','规则 H','E0 H','E0−历史 (pp)','E0−规则 (pp)','JS(历史,E0)','JS(历史,规则)'],
        [[DS_NAMES[r['dataset']],r['N'],r['test_students'],pct(r['history_macro_H']),pct(r['rule_H']),pct(r['E0_H']),
          pp(r['E0_minus_history_H']),pp(r['E0_minus_rule_H']),f"{r['JS_history_E0_student_macro']:.4f}",f"{r['JS_history_rule_student_macro']:.4f}"] for r in main]))
    p.append('<p class="caption">JS 为按练习记录适配后的 H/M/T 画像 JS 散度（以 2 为底，范围 0–1，越低越接近历史画像），先算每个学生再平均；不是论文评分加权 UPD 的逐值复现，也不是教育质量指标。规则本身也可能合理偏离历史，因此 JS 降低不能单独证明去偏。</p>')
    p.append('<h3>中部与尾部同样需要看</h3>')
    p.append(table(['数据集','N','规则 H/M/T','E0 H/M/T'],
        [[DS_NAMES[r['dataset']],r['N'],' / '.join(pct(r['rule_'+c]) for c in 'HMT'),
          ' / '.join(pct(r['E0_'+c]) for c in 'HMT')] for r in main]))
    p.append('<p>Algebra2005 的人工规则 Top-10 本就有 98.68% 落在历史尾部，E0 为 100%；不能因为 E0 的推荐很集中就解释成“追逐历史热门题”。Eedi 的 Top-10 则更多从中部移向尾部。XES 的 E0 比规则增加热门份额、减少尾部份额，但仍比学生历史更少推荐热门题，适合表述为“相对规则的热门倾向”，而非已证明普遍的历史热门放大。</p>')
    p.append('<h2>2. 三数据集主图：同一历史热度排序，避免把集中误当热门偏向</h2>')
    for ds in datasets:
        p.extend(dataset_section(out,data['all_attempts',ds]))
    p.append('<h2>3. 稳健性核验：仅训练历史与去重练习人数</h2><p>三个口径分别重新划分 H/M/T、重新排序题目并重新划分学生组。推荐列表和测试学生不变。不能把一个口径的热门组拿到另一个口径直接套用。</p>')
    rows=[]
    for ds in datasets:
        for view in config['views']:
            for r in data[view,ds]['summaries']:
                rows.append([DS_NAMES[ds],VIEW_NAMES[view],r['N'],pct(r['E0_H']),pct(r['rule_H']),
                             pp(r['E0_minus_rule_H']),pp(r['E0_minus_history_H'])])
    p.append(table(['数据集','口径','N','E0 H','规则 H','E0−规则 (pp)','E0−历史 (pp)'],rows))
    for view in ('train_attempts','all_unique_users'):
        p.append('<details><summary>'+VIEW_NAMES[view]+'：完整图表与分组审计</summary>')
        for ds in datasets:p.extend(dataset_section(out,data[view,ds]))
        p.append('</details>')
    p.extend(['<h2>4. 可以判断什么，不能判断什么</h2>',
      '<p>若 E0 比历史和人工规则都增加 H 曝光，且在仅训练历史与去重人数核验中保持方向，可以支持“存在超出这套规则参照的历史热门倾向”。若仅高于历史而不高于规则，则当前教育需求也可能解释热门曝光；若 E0 集中在 M/T，则应报告中尾部集中，不能称为热门偏差放大。</p>',
      '<p>人工规则对照是需求参照，不是严格控制掌握、遗忘、知识点和难度后的因果估计。本报告不能识别流行度对推荐的因果效应，也不能由 H 份额、JS 或覆盖率推出学生受到不公平待遇。G1/G2/G3 是热门接触程度分组，不是从众程度或偏好类型。</p>',
      '<p>用户组还揭示类别结构趋同的线索：例如 Eedi 的 G1/G3 历史 H 份额为 43.96% / 1.75%，E0 Top-10 为 13.72% / 12.95%。但规则推荐也会偏离历史画像，因此不能要求模型简单复制历史分布。H/M/T 构成相近也不等于推荐了完全相同的具体题目。这里报告观察差异，没有进行显著性或因果检验。</p>',
      '<p>全部历史口径包含测试学生历史，只用于离线诊断，没有回流训练。Algebra2005 记录包含步骤层级，重复行不能一概解释成独立整题练习；去重人数核验用于检验这种粒度影响。XES 的 compact 数据经过筛选，尾部只指当前候选集内部，不能外推至完整题库。</p>',
      '<h2>5. 数据来源、复现与下载</h2>',
      '<p>参考：<a href="https://arxiv.org/abs/2103.06364">User-centered Evaluation of Popularity Bias in Recommender Systems（UMAP 2021）</a>，主要借鉴图 1 的共同热度排序及用户组画像比较。原论文的评分画像在本任务适配为作答记录画像；未声称复现其未公开的完整分组实现。</p>',
      '<p>输入：正式三个数据集的 interactions_all.csv、student_split.csv、Q.txt、原 full-precision 人工距离、冻结 E0 seed2024 全题库分数。与既有人工规则诊断的 SHA-256 和 Top-50 排名逐项核验；CDF 边界与直接 H/M/T 计数核对；主口径 ARP 与上一份独立统计核对。没有载入 checkpoint 或修改源数据。</p>'])
    audit=read_json(out/'verification.json')
    p.append(table(['数据集','训练学生','测试学生','候选题','全部历史行','去重学生−题对','超出去重题对的行'],
        [[DS_NAMES[r['dataset']],r['train_students'],r['test_students'],r['candidate_items'],r['history_rows'],
          r['unique_student_item_pairs'],r['repeat_rows_beyond_unique_pairs']] for r in audit['datasets']]))
    p.append('<p>完整 CSV 中保留每题类别与曝光累计曲线、每名学生画像与推荐组成、组内均值、学生组边界并列审计和全部输入哈希。全体学生平均与三个组等权平均分别记录，报告主表使用前者。</p>')
    archive=out/'统计数据与复现源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.json') and f.name!='complete.json':
                z.write(f,f.relative_to(out).as_posix())
        for rel in ('paper_popularity.py','paper_popularity_report.py','scripts/analyze_e0_paper_fig1.py',
                    'scripts/validate_e0_paper_fig1.py','scripts/run_final_dropzero_three_seeds.py','debias/io.py',
                    'tests/test_paper_popularity.py','docs/E0流行度偏差诊断_论文图1复现与教育需求对照方案_20261128.md'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<p class="download">'+data_link(archive,'下载统计 CSV、哈希与复现源码 ZIP')+'</p>')
    p.append('<p class="caption">本 HTML 已嵌入全部图像、各图 PDF 和统计 ZIP，单独发送此文件即可查看并下载。原始学生作答与完整分数不包含在 ZIP 中。</p></main></body></html>')
    (out/'实验结果.html').write_text(''.join(p),encoding='utf-8')
    outputs={f.relative_to(out).as_posix():sha256(f) for f in out.rglob('*') if f.is_file() and f.name!='complete.json'}
    write_json(out/'complete.json',{'outputs':outputs,'renderer_sha256':sha256(Path(__file__))})


def dataset_section(out,d):
    folder=out/d['view']/d['dataset']
    part=d['partition']
    p=['<h3>'+DS_NAMES[d['dataset']]+' · '+VIEW_NAMES[d['view']]+'</h3>']
    p.append(table(['类别','题目数','候选题占比','参照历史占比'],
        [[c,int(part['item_counts'][j]),pct(part['item_counts'][j]/sum(part['item_counts'])),pct(part['history_mass'][j])] for j,c in enumerate('HMT')]))
    p.append(image(folder/'item_cumulative.png','历史共同排序下的曝光累计曲线'))
    p.append('<p class="caption">图 A：横轴始终按本口径历史热度降序；黑线为参照历史，灰线为测试学生历史（按记录汇总），蓝线 E0，橙线人工规则。H 与 H+M 分界处曲线高度分别对应热门份额和热门＋中部份额。曲线更陡只有在这个公共排序下才表示更偏历史热门题。</p>')
    p.append('<p>'+data_link(folder/'item_cumulative.pdf','下载图 A PDF')+'</p>')
    p.append(image(folder/'user_group_categories.png','三学生组的历史和推荐HMT构成'))
    p.append('<p class="caption">图 B：G1/G2/G3 按学生自身历史 H 占比从高到低分为近似等量三组；每根柱先算学生比例再在组内平均。图 A 历史按记录加权，图 B 历史按学生等权，所以两图的历史份额不要求相同。蓝 H、绿 M、红 T。两个 N 与两种推荐共用同一分组。</p>')
    p.append('<p>'+data_link(folder/'user_group_categories.pdf','下载图 B PDF')+'</p>')
    rows=[]
    for r in d['group_summary']:
        rows.append([r['N'],r['group'],r['students'],pct(r['history_H']),pct(r['rule_H']),pct(r['E0_H']),
                     pp(r['E0_minus_history_H']),pp(r['E0_minus_rule_H']),f"{r['JS_history_E0']:.4f}"])
    p.append(table(['N','学生组','人数','历史 H','规则 H','E0 H','E0−历史 (pp)','E0−规则 (pp)','JS(历史,E0)'],rows))
    p.append('<details><summary>分组范围与并列边界审计</summary>')
    p.append(table(['组','人数','历史 H 最小','历史 H 中位数','历史 H 最大','历史长度最小','历史长度最大'],
        [[r['group'],r['students'],pct(r['H_share_min']),pct(r['H_share_median']),pct(r['H_share_max']),
          r['history_units_min'],r['history_units_max']] for r in d['group_audit']]))
    for t in d['boundary_ties']:
        p.append(f"<p>{t['boundary']}：边界 H 份额为 {pct(t['left_H_share'])} / {pct(t['right_H_share'])}；"+
                 (f"存在并列，共 {t['boundary_tie_students']} 名学生，使用 uid 升序打破并列。这部分学生不能解释为热门接触程度有实际组间差异。" if t['equal_at_boundary'] else '边界不存在完全相同的 H 份额。')+'</p>')
    if not part['three_nonempty_groups']:p.append('<p class="note">历史频次并列导致部分类别为空，不能将本口径解释为三个可区分的热门层次。</p>')
    p.append(f"<p>零历史题目：{d['zero_history_items']} 道，全部归入 T；本口径参照历史计数合计 {d['history_mass']}。</p></details>")
    return p
