"""Local CSV-backed HTML and SVG views. No network or third-party chart runtime."""
import csv
from html import escape
from pathlib import Path

import numpy as np

from debias.io import read_json
from .experiments import STAGES

CSS='''body{font:15px/1.8 "Microsoft YaHei",Arial,sans-serif;color:#263747;background:#f4f6f9;margin:0}main{max-width:1400px;margin:auto;padding:30px}section,header{background:white;border:1px solid #dce3ea;padding:22px 26px;margin-bottom:20px;border-radius:7px}h1{font-size:27px}h2{font-size:21px}a{color:#215a87}small,.note{color:#596b7b}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}th,td{padding:7px 9px;text-align:left;border-bottom:1px solid #dce3ea}th{background:#edf2f7}img{width:100%;max-width:1000px;height:auto}code{background:#edf2f7;padding:2px 5px}nav a{margin-right:16px}@media print{body{background:white}main{padding:0}section,header{border:0}table{font-size:10px}section{break-before:page}.scroll{overflow:visible}}'''


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def table(values,columns=None,limit=60):
    if not values:return '<p>无有效记录；未以零值填充。</p>'
    columns=columns or list(values[0]);shown=values[:limit]
    def cell(value):
        if value is None or value=='':return '—'
        try:
            x=float(value)
            if np.isfinite(x) and ('.' in str(value) or 'e' in str(value).lower()):return f'{x:.4f}'
        except (ValueError,TypeError):pass
        return str(value)
    text='<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>'
    text+=''.join('<tr>'+''.join('<td>'+escape(cell(r.get(c)))+'</td>' for c in columns)+'</tr>' for r in shown)
    text+='</tbody></table></div>'
    if len(values)>limit:text+=f'<p class="note">页面预览前 {limit} 行，共 {len(values)} 行；完整值见 CSV。</p>'
    return text


def stage_plot(stage,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
    if stage==1:
        data=rows(path/'exposure_curves.csv')
        for source in dict.fromkeys(r['source'] for r in data):
            r=[x for x in data if x['source']==source]
            ax.plot([float(x['catalog_fraction']) for x in r],[float(x['head_cumulative_mass']) for x in r],label=source)
        ax.plot([0,1],[0,1],'--',color='#a8b1b9',label='uniform reference')
        ax.set(xlabel='Catalog fraction, ordered within each source',ylabel='Cumulative mass',title='Training history vs rec50 label concentration')
        ax.legend(fontsize=9)
    elif stage==2:
        data=rows(path/'alternative_rule_summary.csv')
        for cohort in ('train','test'):
            r=[x for x in data if x['cohort']==cohort and x['N']=='50']
            x=[float(a['epsilon']) for a in r];y=[float(a['Gini_mean']) for a in r]
            lo=[float(a['Gini_q05']) for a in r];hi=[float(a['Gini_q95']) for a in r]
            ax.plot(x,y,'o-',label=cohort);ax.fill_between(x,lo,hi,alpha=.15)
        ax.set(xlabel='Preset distance boundary tolerance',ylabel='Item Gini',title='Top50 boundary sensitivity (bands: draw q05-q95, not CI)');ax.legend()
    elif stage in (3,4):
        file='model_exposure_summary.csv' if stage==3 else 'intervention_exposure.csv'
        data=rows(path/file)
        for name in dict.fromkeys(r['model'] for r in data):
            r=[x for x in data if x['model']==name]
            ax.plot([int(a['N']) for a in r],[float(a['DED']) for a in r],marker='.',label=name)
        ax.set(xlabel='N',ylabel='DED (lower = closer to rule demand)',title='Official model exposure' if stage==3 else 'Same-checkpoint message interventions')
        ax.legend(fontsize=8,ncol=2)
    elif stage==5:
        data=[r for r in rows(path/'conditional_frequency_summary.csv') if r['subset']=='original_fixed_pairs']
        valid=[r for r in data if r['CFP']!=''];x=np.arange(len(valid));y=[float(r['CFP']) for r in valid]
        ax.bar(x,y,color='#376e9c');ax.axhline(.5,color='#b55e48',linestyle='--',label='no directional preference')
        ax.set_xticks(x,[r['model'] for r in valid]);ax.set(ylim=(0,1),ylabel='CFP (student macro mean)',title='Fixed educationally matched pairs; neither extreme is a fairness target');ax.legend(fontsize=8)
    else:
        data=[r for r in rows(path/'group_quality_risk.csv') if r['axis']=='ability_theta_norm' and r['N']=='10' and r['metric']=='Ada']
        for name in dict.fromkeys(r['model'] for r in data):
            r={x['group']:x for x in data if x['model']==name}
            y=[float(r[g]['mean_delta_vs_E0']) if g in r else np.nan for g in ('low','middle','high')]
            ax.plot(['low','middle','high'],y,'o-',label=name)
        ax.axhline(-.01,color='#b55e48',linestyle='--',label='Ada reference budget -0.01')
        ax.set(xlabel='Ability group (training-fixed cuts)',ylabel='Mean Ada@10 change vs E0',title='Group averages do not guarantee individual quality');ax.legend(fontsize=8,ncol=3)
    fig.savefig(path/'overview.svg');plt.close(fig)


TEXT={
1:('检查数据与标签来源是否已经集中。历史热度仅使用训练学生；rec50 是实际监督，其他 N 是规则前缀敏感性分析。集中本身不自动等于不公平。',
   [('concentration.csv',None),('item_sources.csv',['exercise','train_history_unique_users','train_rec50_frequency','label_head','history_head'])]),
2:('检查集中是否对边界选择敏感。规则与教育距离共享来源，不能以 R 的 DED=0 证明公平。近优集合是敏感性参照，不是真实需求真值；随机区间不是统计置信区间。',
   [('alternative_rule_summary.csv',lambda r:r['N']=='50'),('conditional_associations.csv',None),('student_rank_boundaries.csv',lambda r:r['N']=='50')]),
3:('所有模型与 R-test 使用相同测试学生、题库、N。头部习题由训练侧频率固定，并扩展边界并列项。额外高频曝光是描述，不自动证明不公平。bootstrap 以学生配对重采样，重新计算规则与模型曝光。',
   [('model_exposure_summary.csv',lambda r:r['N']=='10'),('paired_model_differences.csv',lambda r:r['N']=='10'),('paired_exposure_bootstrap.csv',lambda r:r['N']=='10')]),
4:('复用同一 C0 checkpoint 的已有干预：完整 B、关闭邻居消息、当前权重语义旁路；另列正式 C0-A。关闭邻居仍保留图度数、自环与关系更新。语义旁路不是重新训练的 E0；这里不追加 Ep 模拟。',
   [('intervention_exposure.csv',lambda r:r['N']=='10'),('intervention_differences.csv',lambda r:r['N']=='10'),('structure_associations.csv',None),('intervention_quality.csv',lambda r:r['N']=='10')]),
5:('CFP 在每名有效学生内平均，再跨学生宏平均；同分计 0.5。0.5 附近表示无明显单向偏好，低于 0.5 可能是反向偏好。原题对范围、属性匹配子集、同 KC 且属性匹配子集均单列覆盖，不外推全部学生。',
   [('conditional_frequency_summary.csv',None),('matching_support.csv',None)]),
6:('能力、历史长度、平均掌握度的分组界限仅由训练学生拟合，三个轴分别分析。群体均值与学生损失均报告。Ada/NOV 是相对 E0 的绝对参考预算，Ep 不设硬预算；学生群体不等于已观测受保护人口属性。',
   [('group_quality_and_exposure.csv',lambda r:r['N']=='10'),('group_quality_risk.csv',lambda r:r['N']=='10' and r['metric']=='Ada'),('training_fixed_group_thresholds.csv',None)])}


def stage_report(stage,path,dataset):
    path=Path(path);stage_plot(stage,path)
    note,files=TEXT[stage]
    parts=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(dataset)} · 实验{stage}</title><style>{CSS}</style><main>',
           f'<header><h1>{escape(dataset)}｜实验{stage}：{STAGES[stage][1]}</h1><p>{note}</p>',
           '<p>固定 seed2024 模型；无训练、无模型前向、无优化器更新。数值表只是诊断证据，不构成因果结论。</p><nav><a href="../index.html">返回数据集目录</a><a href="../evidence.json">来源与检查点身份</a><a href="summary.json">方法及边界说明</a></nav></header>',
           '<section><img src="overview.svg" alt="本实验的统计概览"></section>']
    for filename,filtering in files:
        values=rows(path/filename)
        columns=None
        if callable(filtering):values=[r for r in values if filtering(r)]
        elif isinstance(filtering,list):columns=filtering
        parts.append(f'<section><h2>{escape(filename)}</h2><p><a href="{filename}">完整 CSV</a></p>'+table(values,columns)+'</section>')
    links=' · '.join(f'<a href="{p.name}">{escape(p.name)}</a>' for p in sorted(path.glob('*.csv')))
    parts.append('<section><h2>全部统计文件</h2>'+links+'</section></main></html>')
    (path/'index.html').write_text('\n'.join(parts),encoding='utf-8')


def suite_report(root,datasets,receipt_rows):
    root=Path(root)
    intro='''本报告读取固定数据和既有模型结果，区分历史练习热度、训练 rec 标签频率和模型曝光。实验1–2检查标签来源，实验3–5检查额外放大与传播机制，实验6检查学生群体与质量风险。没有重新训练或推断。全部结果仅适用于现有单种子历史末端快照；不声称严格未来预测或因果公平。'''
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>探索性实验1–6</title>',f'<style>{CSS}</style><main><header><h1>偏差来源与模型放大｜探索性实验1–6</h1><p>{intro}</p><p><a href="protocol.json">固定统计协议</a> · <a href="report_manifest.json">完成状态</a></p></header>']
    page.append('<section><h2>模型与参照</h2>'+table([
        {'名称':'R-test','含义':'按原教育距离排序的测试学生规则参照；不是训练出的模型。'},
        {'名称':'E0','含义':'原 SemanticConvE feature_only，无图传播、无 Q、无曝光优化。'},
        {'名称':'C0-A','含义':'Semantic-CompGCN+ConvE，无 Q/E；测试学生不接入状态邻居。'},
        {'名称':'C0-B','含义':'与 C0-A 同一 checkpoint；逐学生独立接入合法掌握/遗忘状态边。'},
        {'名称':'M4','含义':'原 ConvE + 教育需求评分 Q + 需求参照可微曝光优化 E。'},
        {'名称':'C4-B','含义':'CompGCN+ConvE + Q/E，采用逐学生独立扩图推断。'}])+'</section>')
    page.append('<section><h2>核心指标怎么读</h2>'+table([
        {'指标':'Gini / HHI','含义':'越高越集中；下降是分散化证据，本身不证明公平。'},
        {'指标':'Coverage / KCCoverage','含义':'被推荐习题/知识点的比例，越高覆盖越广。'},
        {'指标':'DED','含义':'模型与同群体规则需求曝光分布的总变差距离，越低越接近该参照；不是公平真值。'},
        {'指标':'ExcessLabelHeadMass','含义':'相对规则参照多出的训练 rec 高频组曝光份额；正值表示额外偏向该组。'},
        {'指标':'ListJaccardDistance / UniqueSetRatio','含义':'越高说明学生间列表差异越大；不自动等于更好个性化。'},
        {'指标':'CFP','含义':'教育匹配题对中高频题胜出比例（学生宏平均，同分0.5）；0.5表示无单向偏好，两端都可能偏。'},
        {'指标':'Ada / KG4Ex-NOV-Set / Ep_t0.5','含义':'教育适配性、知识点集合新颖性、学习增益模拟结果；越高越好。参考下降预算分别0.01、0.03、无硬阈值。'},
        {'指标':'CI95 / q05–q95','含义':'CI为同一seed内学生重采样区间；q05–q95为随机边界方案的抽样范围，两者不同。'}])+'</section>')
    for dataset in datasets:
        items=[r for r in receipt_rows if r['dataset']==dataset]
        links=[]
        for r in items:
            if r['complete']:links.append(f'<li><a href="{r["directory"]}/index.html">实验{r["experiment"]}：{STAGES[r["experiment"]][1]}</a></li>')
            else:links.append(f'<li>实验{r["experiment"]}：尚未完成</li>')
        page.append(f'<section><h2>{escape(dataset)}</h2><ul>'+''.join(links)+'</ul></section>')
        folder=root/dataset
        if folder.exists():
            d=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',f'<style>{CSS}</style><main><header><h1>{escape(dataset)}｜六组诊断</h1><p><a href="../index.html">返回总览</a></p></header><section><ul>']
            d+= [link.replace(dataset+'/','') for link in links]
            d.append('</ul></section></main></html>');(folder/'index.html').write_text('\n'.join(d),encoding='utf-8')
    page.append('</main></html>');(root/'index.html').write_text('\n'.join(page),encoding='utf-8')
