"""Standalone KC-level companion report; leave exercise report unchanged."""
import base64
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from debias.io import ROOT,read_json,write_json,sha256
from paper_popularity_report import table,data_link,image,pct,pp,DS_NAMES,COLORS

VIEW_NAMES={'all_attempts':'全部历史 · 每题等量分摊（主口径）',
            'train_attempts':'仅训练历史 · 每题等量分摊',
            'all_unique_items':'学生−习题去重历史 · 每题等量分摊',
            'all_full_associations':'全部历史 · 每条题目−知识点关联计一次',
            'all_event_concepts':'原始作答知识点标签 · 缺失时回退 Q'}
VIEW_EN={'all_attempts':'All history / fractional KC exposure','train_attempts':'Train history / fractional KC exposure',
         'all_unique_items':'Unique student-item history / fractional KC exposure',
         'all_full_associations':'All history / full KC associations',
         'all_event_concepts':'Actual event concepts / Q fallback when missing'}


def figures(folder,d):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
    part=d['partition']; size=len(d['KC_ids'])
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.3),sharey=True)
    for ax,n in zip(axs,(10,50)):
        for label,color,style in [('Reference history','#161616','-'),('Test history','#999999','--'),
                                  ('Rule','#e18516','-'),('E0','#185ee8','-')]:
            ax.plot(np.arange(size+1),d['curves'][str(n)][label],color=color,ls=style,lw=1.9,label=label)
        for cut in sorted(set(part['cuts'])):ax.axvline(cut,color='#999999',lw=.8,ls=':')
        edges=[0,*part['cuts'],size]
        for c,a,b in zip('HMT',edges[:-1],edges[1:]):
            if b>a:ax.text((a+b)/2,1.015,c,ha='center',transform=ax.get_xaxis_transform())
        ax.set(xlim=(0,size),ylim=(0,1.005),xlabel='KC rank (same historical order)',
               ylabel='Cumulative share' if n==10 else '')
        ax.set_title(f'Top-{n} exercises',y=1.10)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',alpha=.15)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle(f"{DS_NAMES[d['dataset']]} | {VIEW_EN[d['view']]}",fontsize=12,y=.99)
    fig.subplots_adjust(left=.07,right=.98,top=.76,bottom=.21,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(folder/f'KC_cumulative.{ext}',dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(1,5,figsize=(14.3,4.3),sharey=True)
    for ax,key in zip(axs,['History','E0@10','Rule@10','E0@50','Rule@50']):
        a=np.array(d['bars'][key]); bottom=np.zeros(3)
        for j,c in enumerate('HMT'):
            ax.bar(range(3),a[:,j],bottom=bottom,color=COLORS[j],width=.65,edgecolor='white',lw=.6,label=c)
            bottom+=a[:,j]
        ax.set_xticks(range(3),[f"G{g+1}\n(n={r['students']})" for g,r in enumerate(d['group_audit'])])
        ax.set(title=key,ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',alpha=.12); ax.set_axisbelow(True)
    axs[0].set_ylabel('Mean per-student KC category share')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.895))
    fig.suptitle(f"{DS_NAMES[d['dataset']]} | {VIEW_EN[d['view']]}",fontsize=12,y=.98)
    fig.supxlabel('Historical KC-popularity contact groups (G1: highest H share; G3: lowest)',y=.025,fontsize=10)
    fig.subplots_adjust(left=.055,right=.99,top=.73,bottom=.23,wspace=.10)
    for ext in ('png','pdf'):fig.savefig(folder/f'KC_student_groups.{ext}',dpi=180)
    plt.close(fig)


def section(out,d):
    folder=out/d['view']/d['dataset']; part=d['partition']
    p=[f"<h3>{DS_NAMES[d['dataset']]} · {VIEW_NAMES[d['view']]}</h3>"]
    p.append(table(['类别','知识点数','参照历史份额'],[[c,part['counts'][j],pct(part['mass'][j])] for j,c in enumerate('HMT')]))
    p.append(image(folder/'KC_cumulative.png','知识点按历史热度共同排序的累计曝光'))
    p.append('<p class="caption">图 A：按知识点历史热度排序，所有曲线共用同一知识点顺序；黑为参照历史，灰为测试学生历史，橙为人工规则，蓝为 E0。推荐仍然是 Top-10/50 道习题，并未改成直接推荐知识点。</p>')
    p.append('<p>'+data_link(folder/'KC_cumulative.pdf','下载知识点累计图 PDF')+'</p>')
    p.append(image(folder/'KC_student_groups.png','历史知识点热门接触组的历史及推荐构成'))
    p.append('<p class="caption">图 B：按测试学生自身历史中热门知识点份额分为三组，组内按学生等权平均。知识点组与学生组均重新构造，不能与习题报告中的 H/M/T 或 G1/G2/G3 当成同一组。曲线历史按记录汇总，柱图按学生平均。</p>')
    p.append('<p>'+data_link(folder/'KC_student_groups.pdf','下载知识点学生组图 PDF')+'</p>')
    p.append(table(['N','组','人数','历史 H','规则 H','E0 H','学生级 KC-TV'],
        [[r['N'],r['group'],r['students'],pct(r['history_H']),pct(r['rule_H']),pct(r['E0_H']),
          f"{r['KC_TV_to_rule_student_mean']:.4f}"] for r in d['group_summary']]))
    p.append('<details><summary>学生分组与并列边界</summary>')
    p.append(table(['组','人数','历史 H 最低','历史 H 中位数','历史 H 最高'],
        [[r['group'],r['students'],pct(r['history_H_min']),pct(r['history_H_median']),pct(r['history_H_max'])] for r in d['group_audit']]))
    for t in d['boundary_ties']:
        p.append(f"<p>{t['boundary']}：边界份额 {pct(t['left_H_share'])} / {pct(t['right_H_share'])}。"+
                 (f"有 {t['boundary_tie_students']} 名学生的份额并列，按 uid 打破并列，不能把这部分组别解释为真实接触程度不同。" if t['equal_at_boundary'] else '没有完全相等的边界份额。')+'</p>')
    p.append('</details>')
    return p


def render(out):
    config=read_json(out/'config.json')
    data={}
    for view in config['views']:
        for ds in config['datasets']:
            d=read_json(out/view/ds/'plot_data.json')
            figures(out/view/ds,d)
            data[view,ds]=d
    main=[r for ds in config['datasets'] for r in data['all_attempts',ds]['summaries']]
    css='body{font:16px/1.75 "Microsoft YaHei",Arial,sans-serif;color:#172331;background:#eef2f5;margin:0}main{max-width:1250px;margin:24px auto;background:white;padding:36px 44px}h1{font-size:30px;line-height:1.4}h2{margin-top:40px;border-bottom:2px solid #214c7c;padding-bottom:8px}h3{margin-top:30px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 11px;border-bottom:1px solid #dce2e7;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}td:nth-child(3){white-space:normal}th{background:#f1f5fa}.scroll{overflow:auto}img{width:100%;height:auto;display:block;margin:12px 0}.note{border-left:4px solid #d08a23;background:#fff8eb;padding:14px 18px}.caption,.meta{color:#596a7b;font-size:14px}a{color:#185ca0}summary{font-weight:bold;cursor:pointer}details{margin:20px 0}code{overflow-wrap:anywhere;font-size:13px}@media(max-width:700px){main{margin:0;padding:18px}h1{font-size:24px}}'
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
       '<title>E0知识点曝光集中与需求偏离诊断</title><style>'+css+'</style></head><body><main>',
       '<h1>知识点视角：E0 的曝光比教育规则更集中，但未必追逐历史热门知识点</h1>',
       '<p class="meta">2026-11-28 · 三数据集 · 冻结 E0 seed2024 · 测试学生 Top-10 / Top-50 · 习题报告的独立补充</p>',
       '<p><strong>三个数据集一致的现象是：E0 的知识点曝光比人工规则更集中，覆盖更少，并明显偏离规则分配；一致的现象不是“都偏向历史热门知识点”。</strong>Eedi 和 Algebra2005 的历史热门知识点得到更少曝光，XES 则有相对规则更高的热门知识点份额。这比单看题目热门程度更清楚地区分了“曝光集中”与“历史热门倾向”。</p>',
       '<div class="note">本报告没有训练模型、修改推荐列表或重新选择参数。多知识点习题主口径按知识点数均分一次曝光：一道题关联 k 个知识点，每个得到 1/k。历史作答也采用相同投影。所有结论相对于已有人工教育规则参照，不宣称该规则等同于真实学习收益，也未识别经典曝光偏差的因果机制。</div>',
       '<h2>1. 核心结果：规则与 E0 的知识点曝光集中程度</h2>']
    p.append(table(['数据集','N','有效知识点','规则覆盖数','E0覆盖数','规则 KCGini','E0 KCGini','知识点曝光 TV差'],
        [[DS_NAMES[r['dataset']],r['N'],r['active_KCs'],r['rule_covered_KCs'],r['E0_covered_KCs'],
          f"{r['rule_KCGini']:.4f}",f"{r['E0_KCGini']:.4f}",f"{r['KC_TV_to_rule_aggregate']:.4f}"] for r in main]))
    p.append('<p class="caption">覆盖数分母为当前候选题实际关联的有效知识点。KCGini 与项目现有评价同口径，越高越集中；仅覆盖少、Gini 高还不能判定不合理，要结合教育需求参照。知识点曝光 TV差 = ½Σ|E0知识点曝光份额−规则份额|，范围 0–1，越小越接近这套规则。本次记为 KC-TV；现有正式 DED 是习题层面的 TV，二者没有互相替换。</p>')
    p.append('<h3>具体集中到哪里：Top-10 的三个例子</h3>')
    top=[]
    for ds in config['datasets']:
        a=[r for r in data['all_attempts',ds]['per_KC'] if r['N']==10]
        largest=sorted(a,key=lambda r:r['E0_minus_rule_share'],reverse=True)[:2]
        for r in largest:top.append([DS_NAMES[ds],f"kc{r['KC']}",r['name'],r['HMT'],pct(r['reference_share']),pct(r['rule_share']),pct(r['E0_share']),pp(r['E0_minus_rule_share'])])
    p.append(table(['数据集','知识点ID','数据集名称','历史组','历史份额','规则份额','E0份额','E0−规则(pp)'],top))
    p.append('<p>Eedi 的 kc8（四边形性质）和 kc1（提取单个括号因式）合计得到约 81.58% 的 E0 Top-10 曝光，但规则合计仅 9.23%；它们分别属于历史中部与尾部。Algebra2005 的 kc92 单独获得 60.00% 的 E0 曝光，规则为 27.71%，该知识点属于历史尾部。XES 的 kc44 与 kc75 合计获得约 48.22% 的 E0 曝光，规则仅 3.32%，两者都属于历史中部。可见，主要问题不能只用“历史热门题被放大”概括。</p>')
    p.append('<h2>2. 热门知识点是否被放大？</h2>')
    p.append(table(['数据集','N','历史 H','规则 H','E0 H','E0−历史(pp)','E0−规则(pp)'],
        [[DS_NAMES[r['dataset']],r['N'],pct(r['history_H']),pct(r['rule_H']),pct(r['E0_H']),pp(r['E0_minus_history_H']),pp(r['E0_minus_rule_H'])] for r in main]))
    p.append('<p>知识点 H/M/T 按累计贡献约 20%/60%/20% 历史知识点曝光划分，并保留边界同频知识点。XES 的 E0 Top-10 热门知识点份额比规则高 15.00 个百分点，比学生自身历史高约 0.81 个百分点；Top-50 分别高 6.72、2.46 个百分点。Eedi 的 E0 在两个 N 均未推荐 H 类知识点；Algebra2005 在 Top-10 为 0%，Top-50 为 2%。因此，历史热门知识点倾向主要是 XES 的现象，不能推广到全部数据集。</p>')
    p.append('<h2>3. 有没有选到同样的知识点，份额是否也相近？</h2>')
    p.append(table(['数据集','N','规则知识点找回比例','知识点集合 Jaccard','学生级知识点 TV差','每人规则知识点数','每人E0知识点数'],
        [[DS_NAMES[r['dataset']],r['N'],pct(r['KC_rule_set_recovery_mean']),f"{r['KC_set_jaccard_mean']:.4f}",
          f"{r['KC_TV_to_rule_student_mean']:.4f}",f"{r['rule_KCs_per_student']:.2f}",f"{r['E0_KCs_per_student']:.2f}"] for r in main]))
    p.append('<p class="caption">先对每名学生计算，再等权平均。找回比例 = |E0知识点集合∩规则集合| / |规则集合|；Jaccard 的分母为两集合并集；学生级 TV 比较同一学生推荐中知识点曝光份额。全体曝光接近不代表逐学生也接近，集合有交集也不代表曝光份额一致。</p>')
    p.append('<h2>4. 主口径图表及学生组分析</h2>')
    for ds in config['datasets']:p.extend(section(out,data['all_attempts',ds]))
    p.append('<h2>5. 四项核验：结论是否依赖历史来源或多知识点计数？</h2>')
    rows=[]
    for ds in config['datasets']:
        for view in config['views']:
            for r in data[view,ds]['summaries']:
                rows.append([DS_NAMES[ds],VIEW_NAMES[view],r['N'],pp(r['E0_minus_rule_H']),
                             f"{r['E0_KCGini']-r['rule_KCGini']:+.4f}",f"{r['KC_TV_to_rule_aggregate']:.4f}"])
    p.append(table(['数据集','口径','N','热门份额 E0−规则(pp)','KCGini E0−规则','知识点曝光 TV差'],rows))
    p.append('<p>仅训练历史与学生−习题去重会重新确定知识点热度、H/M/T 和学生组；推荐列表及主口径分摊权重不变，所以 KCGini、覆盖和规则曝光差不会随热度参照改变。这种相同是定义所致，不是三次独立的去偏效果验证。完整关联计数则改变曝光权重，额外检验多知识点题的影响：仍然看到 E0 比规则更集中，XES 相对规则热门份额增加、另两数据集减少。</p>')
    p.append('<h3>历史知识点字段核验</h3>')
    source_audit=read_json(out/'historical_concept_source_audit.json')['datasets']
    p.append(table(['数据集','历史行数','原始知识点标签缺失行','非空标签与整题Q不同的行'],
        [[DS_NAMES[r['dataset']],r['history_rows'],r['empty_event_concepts_Q_fallback_rows'],
          r['nonempty_event_concepts_different_from_Q_rows']] for r in source_audit]))
    p.append('<p class="note">Algebra2005 原始行记录的是步骤知识点，Q 是整题关联的知识点集合，二者大多数行并不相同。因此主口径“历史知识点热度”是按整题 Q 折算的内容接触量，不是原始逐步骤知识点次数。另给出原始作答知识点标签核验：按每行实际 concepts 均分一次计数，Eedi 的该字段全空，回退 Q；XES 的实际标签与 Q 一致。此核验只改变历史参照与分组，推荐知识点仍按整题 Q 统计。</p>')
    for view in config['views'][1:]:
        p.append('<details><summary>'+VIEW_NAMES[view]+'：图表与学生组</summary>')
        for ds in config['datasets']:p.extend(section(out,data[view,ds]))
        p.append('</details>')
    p.append('<h2>6. 对研究动机的意义与边界</h2><p>知识点层面提供了比“历史热门偏差”更一致的现象：相对原规则，模型将推荐机会压缩到少量知识内容，并漏掉规则认为适合其他学生的内容。可以将其作为“教育需求参照下的知识点曝光集中与分配失配”的实证动机；它仍不等于已经证明经典的未曝光数据偏差或因果效应。</p>')
    p.append('<p>Algebra2005 的规则 KCGini 本身已达 0.9430，说明原教育规则及状态估计也会产生很强的内容集中；E0 在此基础上进一步集中。不能把全部集中归因于模型，更不能仅凭覆盖率把所有知识点都均匀推荐视为理想目标。Eedi 和 XES 的逐学生知识点找回比例低，说明仅增加总体覆盖仍不足以保证内容适合具体学生。</p>')
    p.append('<p>历史知识点练习次数受课程安排、题库结构和不同知识点标注粒度影响。Q 关联表示题目涉及知识点，不表示一次作答对每个知识点具有独立且相等的学习收益；均分曝光是与现有 KCGini 一致的计量约定。主口径保留答对和答错、重复记录；Algebra2005 的步骤级重复由去重核验单独报告。每道推荐题涉及的知识点数也不同：Algebra2005 规则 Top-10 平均每题涉及 1.36 个知识点，E0 为 1.00 个，这也是覆盖差异的组成部分，不能全部解释为特定知识点受到惩罚。</p>')
    p.append('<h2>7. 数据、方法与下载</h2>')
    p.append(table(['数据集','有效知识点数','每题知识点最少','每题知识点最多','每题知识点均值'],
        [[DS_NAMES[ds],len(data['all_attempts',ds]['KC_ids']),data['all_attempts',ds]['Q_KCs_per_item_min'],
          data['all_attempts',ds]['Q_KCs_per_item_max'],f"{data['all_attempts',ds]['Q_KCs_per_item_mean']:.2f}"] for ds in config['datasets']]))
    p.append('<p>使用原报告同一正式数据集、测试学生和冻结 E0/人工规则 Top-50。Q.txt 决定题目−知识点映射，concept_metadata.json 仅用于显示名称。正式知识点统计只包含至少关联一道候选题的知识点。原习题 HTML、原模型和原分数均保持不变。只读取数据和已保存分数，不运行模型。</p>')
    p.append('<p>来源哈希、逐学生画像、逐知识点曝光与偏移、累计曲线、组边界审计及复现源码保存在下载包。H/M/T 边界保留数值同频，浮点并列容差绝对值 1e-10、相对值 1e-12；不按推荐结果划分热门知识点。完整关联核验中多知识点题贡献更多总关联，按记录汇总曲线和按学生平均柱图可能不同。</p>')
    archive=out/'知识点统计与复现源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.json') and f.name not in ('complete.json','quality_checks.json'):
                z.write(f,f.relative_to(out).as_posix())
        for rel in ('kc_popularity_audit.py','kc_popularity_report.py','scripts/analyze_e0_kc_popularity.py',
                    'scripts/validate_e0_kc_popularity.py','scripts/validate_e0_paper_fig1.py',
                    'tests/test_kc_popularity_audit.py','paper_popularity.py','paper_popularity_report.py',
                    'scripts/analyze_e0_paper_fig1.py','scripts/run_final_dropzero_three_seeds.py','debias/io.py','debias/metrics.py'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<p>'+data_link(archive,'下载全部知识点统计 CSV、来源哈希及复现源码')+'</p>')
    p.append('<p class="caption">本 HTML 已内嵌全部图像、PDF 和 ZIP，单独发送即可查看和下载；不包含原始学生作答和完整模型分数。</p></main></body></html>')
    (out/'知识点分析.html').write_text(''.join(p),encoding='utf-8')
    write_json(out/'complete.json',{'outputs':{f.relative_to(out).as_posix():sha256(f) for f in out.rglob('*') if f.is_file() and f.name!='complete.json'},
                                  'renderer_sha256':sha256(Path(__file__))})
