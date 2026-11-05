"""Package existing verified exploratory results as one offline HTML document."""
from pathlib import Path
import sys,csv,json,base64,io,zipfile
from html import escape
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,sha256
from exploratory_bias.experiments import STAGES
from scripts.run_exploratory_bias_diagnostics import completed

RUN=ROOT/'runs/探索性实验/bias_origin_amplification_seed2024_20261027'
DATASETS=('Eedi','algebra2005','XES3G5M-sub-small')
LABELS={'model':'模型','N':'N','Gini':'习题Gini ↓','Coverage':'习题覆盖率 ↑','DED':'需求曝光偏离DED ↓',
 'LabelHeadMass':'训练标签头部曝光份额','HistoryHeadMass':'历史热度头部曝光份额','UniqueSetRatio':'不同题集比例 ↑',
 'ListJaccardDistance':'列表Jaccard距离 ↑','KCCoverage':'KC覆盖率 ↑','KCGini':'KC Gini ↓',
 'CFP':'CFP（接近0.5）','subset':'匹配范围','eligible_students':'有效学生数','pairs':'题对数',
 'source':'来源','cohort':'群体','epsilon':'ε','Gini_mean':'平均Gini','mean_distance_increase_mean':'平均教育距离增加',
 'mean_rule_set_overlap_mean':'与原规则平均题集重合率','student_coverage':'有效学生覆盖率',
 'Top10_mass_on_student_matched_item':'自身题对覆盖的E0 Top10份额',
 'KC_jaccard_distance_mean':'题对平均KC距离','new':'新模型','reference':'参照','metric':'指标',
 'point_delta':'差值','CI95_low':'95%区间下界','CI95_high':'95%区间上界',
 'axis':'分组轴','group':'组','students':'人数','mean_delta_vs_E0':'相对E0平均变化',
 'individual_budget_exceed_rate':'个体超预算比例','MaxLoss':'最大个体损失',
 'training_q1_3':'训练侧1/3分位','training_q2_3':'训练侧2/3分位'}
WORDS={'history_unique_users':'训练历史练习人数','actual_train_rec50':'实际训练rec50标签',
 'history_attempts':'历史作答次数','rule_prefix':'规则前缀','original_fixed_pairs':'原冻结题对',
 'attribute_matched_subset':'难度/区分度匹配子集','same_KC_and_attribute_subset':'同KC且属性匹配子集',
 'train':'训练','test':'测试','low':'低','middle':'中','high':'高','ability_theta_norm':'MIRT能力',
 'mean_KC_mastery':'平均KC掌握度','KG4Ex-NOV-Set':'KG4Ex-NOV-Set','Ep_t0.5':'Ep@0.5'}

def rows(ds,stage,file):
    with (RUN/ds/STAGES[stage][0]/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def table(data,keys):
    def fmt(v,k):
        if v is None or v=='':return '—'
        if str(v) in WORDS:return WORDS[str(v)]
        try:
            n=float(v)
            if k in ('N','eligible_students','pairs','students'):return str(int(n))
            return f'{n:.4f}'
        except (ValueError,TypeError):return str(v)
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(LABELS.get(k,k))+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(fmt(r.get(k),k))+'</td>' for k in keys)+'</tr>' for r in data)+'</tbody></table></div>'

def chart(ds,stage):
    svg=(RUN/ds/STAGES[stage][0]/'overview.svg').read_bytes()
    return '<img alt="实验统计图" src="data:image/svg+xml;base64,'+base64.b64encode(svg).decode()+'">'

def detail(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'

def quality(ds):
    a=[r for r in rows(ds,6,'student_quality_deltas.csv') if r['axis']=='ability_theta_norm']
    result=[]
    for model in ('E0','M4','C0-A','C0-B','C4-B'):
        for n in range(5,51,5):
            row={'model':model,'N':n}
            for metric,budget in [('Ada',.01),('KG4Ex-NOV-Set',.03),('Ep_t0.5',None)]:
                group=[r for r in a if r['model']==model and r['N']==str(n) and r['metric']==metric]
                if not group:raise ValueError('Missing quality rows')
                row[metric]=sum(float(r['value']) for r in group)/len(group)
                delta=sum(float(r['delta_vs_E0']) for r in group)/len(group)
                row[metric+' ΔE0']=delta
                if budget is not None:row[metric+'预算']='通过' if delta>=-budget-1e-12 else '超预算'
            result.append(row)
    return result

def main():
    for ds in DATASETS:
        for stage in STAGES:
            if not completed(RUN/ds/STAGES[stage][0]):raise ValueError('Incomplete stage')
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f5f7;color:#223345;font:16px/1.85 "Microsoft YaHei",Arial,sans-serif}main{max-width:1280px;margin:auto;padding:32px}header,section{background:white;padding:30px 36px;margin-bottom:22px;border:1px solid #dce3e9;border-radius:10px}h1{font-size:32px;line-height:1.4;margin:8px 0 18px}h2{font-size:25px;border-bottom:2px solid #244d6d;padding-bottom:10px}h3{font-size:20px;color:#244d6d}p{max-width:1000px}a{color:#245e91}.tag{font-size:13px;letter-spacing:2px;color:#597185}.note{background:#f1f6fa;border-left:4px solid #42789d;padding:15px 20px}.warning{background:#fff7ed;border-left:4px solid #c88d36;padding:15px 20px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;margin:14px 0}th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #dfe5eb}th{background:#edf3f7;color:#244d6d}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f4f8fb}nav{display:flex;gap:16px;flex-wrap:wrap}img{width:100%;max-width:1000px;display:block;margin:20px auto}details{border-top:1px solid #dce3e9;margin-top:18px;padding-top:14px}summary{cursor:pointer;font-weight:bold;color:#245e91}button,.download{background:#245a80;color:white;padding:10px 18px;border:0;border-radius:5px;text-decoration:none;cursor:pointer;display:inline-block;margin:8px 8px 8px 0}small{color:#586d7c}code{overflow-wrap:anywhere}select{padding:9px;font-size:15px}footer{text-align:center;color:#687b8a;padding:20px}@media(max-width:700px){main{padding:10px}header,section{padding:20px}h1{font-size:25px}table{font-size:12px}}@media print{body{background:white}main{padding:0;max-width:none}header,section{border:0;border-radius:0;padding:10px 0;break-before:page}header{break-before:auto}.tools{display:none}.scroll{overflow:visible}table{font-size:10px;white-space:normal}img{max-height:340px;object-fit:contain}}'''
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>实验结果｜偏差来源与模型曝光放大</title><style>'+css+'</style></head><body><main>',
    '<header><div class="tag">FAIRNESS-RECOMMEND · EXPLORATORY STUDY · SEED 2024</div><h1>偏差在哪、程度多大、来自数据还是模型？</h1><p>三个数据集、六组探索性实验的结果与解释。统计批次：20261027；报告整理：2026-10-28。18项统计均完成并通过输出哈希校验。</p><p class="note"><strong>核心发现：</strong>原始E0出现严重曝光集中与推荐同质化。Algebra2005、XES的规则标签已经集中，模型进一步放大；Eedi的数据标签整体较分散，模型放大的证据尤其突出。学生状态接图的CompGCN和MAED可以缓解集中与需求偏离，但没有消除严格同知识点条件下的频率偏好。</p><nav><a href="#definitions">实验与指标</a><a href="#headline">关键对照</a>'+''.join(f'<a href="#{ds}">{ds}</a>' for ds in DATASETS)+'<a href="#limits">研究结论与边界</a></nav><p class="tools"><button onclick="document.querySelectorAll(\'details\').forEach(x=>x.open=true)">展开全部附表</button><button onclick="window.print()">打印 / 保存PDF</button></p><small>本文件含全部图表与数据附件，无外部网络、字体、脚本或文件依赖。附表可折叠；表格中的“—”表示缺失，不表示零。</small></header>']
    p.append('<section id="definitions"><h2>实验设置与指标</h2><p>固定已有seed2024、历史末端状态快照、相同测试学生与全题库，比较Top-5至50（步长5）。本轮只统计已有数据、分数和机制缓存，不重新训练、不新增模型推断。Eedi：701/234名训练/测试学生、948题；Algebra2005：430/144名、1084题；XES：727/241名、1606题。</p>'+table([
    {'模型':'R-test','定义':'原教育距离规则排序，需求参照而非训练模型'},
    {'模型':'E0','定义':'原SemanticConvE feature_only，无图传播、Q和曝光优化'},
    {'模型':'C0-A','定义':'CompGCN+ConvE，无Q/E；测试学生不接状态邻居'},
    {'模型':'C0-B','定义':'与C0-A同checkpoint，逐学生独立接入合法掌握/遗忘状态边'},
    {'模型':'M4','定义':'原ConvE + 教育评分Q + 需求参照曝光优化'},
    {'模型':'C4-B','定义':'CompGCN+ConvE + Q/曝光优化，B协议推断'}],['模型','定义'])+
    table([{'实验':i,'内容':STAGES[i][1]} for i in STAGES],['实验','内容'])+
    '<ul><li><strong>Gini：</strong>越高曝光越集中；低Gini不是公平的充分条件。</li><li><strong>Coverage：</strong>全部学生Top-N共同覆盖的题库比例；KC为知识点。</li><li><strong>DED：</strong>模型与同群体规则曝光分布的总变差距离（0–1），越低越接近参照；不能解释为“不公平百分比”。</li><li><strong>CFP：</strong>教育匹配题对中高频题胜出比例，先学生内平均再学生宏平均，同分0.5；接近0.5表示无单向偏好，不是越低越好。</li><li><strong>Ada / NOV / Ep：</strong>教育适配性、KG4Ex-NOV-Set知识点集合新颖性、Ep@0.5学习增益模拟，均越高越好。相对E0的参考下降预算为Ada 0.01、NOV 0.03，Ep无硬阈值。</li><li><strong>不同题集比例：</strong>不同Top-N习题集合数 / 测试学生数，越高表示同质化较弱，但不自动证明推荐更合适。</li></ul><p>训练标签头部组与历史热度头部组分别由训练侧频率确定，取题库前20%阈值并保留正频率边界并列项，实际组大小可能超过20%。历史热度仅用训练学生练习人数。</p></section>')
    label=[];expo=[];cfp=[]
    for ds in DATASETS:
        label += [{'数据集':ds,**x} for x in rows(ds,1,'concentration.csv') if x['source'] in ('history_unique_users','actual_train_rec50')]
        expo += [{'数据集':ds,**x} for x in rows(ds,3,'model_exposure_summary.csv') if x['N']=='10']
        cfp += [{'数据集':ds,**x} for x in rows(ds,5,'conditional_frequency_summary.csv') if x['subset']=='original_fixed_pairs']
    p.append('<section id="headline"><h2>三个数据集的关键对照</h2><h3>训练前：标签集中程度并不相同</h3>'+table(label,['数据集','source','Gini','Coverage'])+'<p>Eedi标签Gini与历史相近；Algebra2005和XES经教育规则生成的rec50标签明显更集中。集中可能包含真实教育需求差异，不能仅由Gini断言不公平。训练rec50与测试Top10不是相同口径，不能将两者Gini相减作为数据/模型的因果贡献。</p><h3>同测试群体Top10：E0覆盖范围显著收缩</h3>'+table(expo,['数据集','model','Gini','Coverage','DED','UniqueSetRatio'])+'<p>E0相对规则的覆盖范围分别仅约4.2%、18.4%、10.6%。C0-B在三个数据集全部10个N上，Gini和DED均低于E0及C0-A。其作用依赖学生状态接图，不能归结为图网络结构本身天然公平。</p><h3>匹配条件下仍有高频偏好</h3>'+table(cfp,['数据集','model','eligible_students','CFP'])+'<p class="warning">宽松匹配仅保证KC数量一致，不保证KC内容一致。严格同KC且属性匹配后，C4-B的CFP分别为0.9669、0.9934、0.9933；因此不能宣称频率偏差已被消除。</p></section>')
    interpretations={
    'Eedi':('训练标签整体并不高度集中，E0却将测试Top10覆盖压缩到2%，模型额外集中最突出。C0-B覆盖提升至52.53%；MAED需求对齐方面，M4的DED@10为0.1808，优于C4-B的0.2949，不能宣称加入图网络后全面提升。',
             'C4-B在全部N上Ada/NOV均满足参考预算；但Top10仍有约29.5%学生的Ada下降超过0.01，最大下降0.1450。'),
    'algebra2005':('规则标签本身高度集中，E0又进一步缩小覆盖。C0-B减轻集中但Ada并不稳定；C4-B在全部N的DED和Gini均优于M4。C4-B的DED@10为0.1562，但相对C0-B的Gini反而更高，说明接近需求参照不等于曝光均匀。',
             'C4-B的Ada全部N满足预算；NOV在N=20、45、50超出下降0.03参考预算，这是接受的质量取舍，不能写成全部达标。Top10约31.2%学生Ada下降超过0.01，最大下降0.2909。'),
    'XES3G5M-sub-small':('历史练习较均匀，rec50标签已经明显集中，E0再次放大。C4-B的DED在9/10个N上优于M4，Gini在全部N上更低。但Top10两者DED差值的学生bootstrap区间包含零，不能表述为稳定显著优势。',
             'C4-B全部N的Ada/NOV满足参考预算。Top10约11.2%学生Ada下降超过0.01，最大下降0.0980；严格同KC子集CFP由E0的0.9213升至0.9933，频率偏好仍是重要限制。')}
    for ds in DATASETS:
        p.append(f'<section id="{ds}"><h2>{ds}｜六组实验结果</h2><p class="note">{interpretations[ds][0]}</p>')
        p.append('<h3>1—2 标签来源、需求解释与边界敏感性</h3>'+table([x for x in rows(ds,1,'concentration.csv') if x['source']!='rule_prefix'],['source','Gini','Coverage','KCGini','KCCoverage'])+chart(ds,1)+table([x for x in rows(ds,2,'alternative_rule_summary.csv') if x['N']=='50' and x['cohort']=='train'],['epsilon','Gini_mean','mean_distance_increase_mean','mean_rule_set_overlap_mean'])+'<p>边界方案只随机选择教育距离边界附近习题；ε=0只打破同分。范围是随机方案敏感性，不是训练模型效果或学习增益。规则与距离共享生成机制，规则DED=0不能证明公平。</p>'+detail('全部N的训练/测试边界敏感性',table(rows(ds,2,'alternative_rule_summary.csv'),['cohort','N','epsilon','Gini_mean','mean_distance_increase_mean','mean_rule_set_overlap_mean']))+detail('需求解释关联（描述性，非因果）',table(rows(ds,2,'conditional_associations.csv'),['cohort','epsilon','label_vs_opportunity_spearman','label_vs_history_partial_rank_corr'])))
        exposure=rows(ds,3,'model_exposure_summary.csv')
        p.append('<h3>3 模型曝光放大与MAED缓解</h3>'+chart(ds,3)+table([x for x in exposure if x['N']=='10'],['model','Gini','Coverage','DED','LabelHeadMass','HistoryHeadMass','UniqueSetRatio'])+detail('全部Top5—50的模型曝光',table(exposure,['model','N','Gini','Coverage','DED','KCGini','KCCoverage','UniqueSetRatio','ListJaccardDistance']))+detail('配对学生bootstrap差值区间（N=5/10/50）',table(rows(ds,3,'paired_exposure_bootstrap.csv'),['new','reference','N','metric','point_delta','CI95_low','CI95_high'])))
        p.append('<h3>4 同checkpoint的传播机制干预</h3>'+table([x for x in rows(ds,4,'intervention_exposure.csv') if x['N']=='10'],['model','Gini','Coverage','DED','UniqueSetRatio'])+'<p>完整邻居消息优于关闭邻居的需求对齐。B_no_neighbors保留查询图/度数、自环与关系更新；semantic_current_C0为当前C0权重语义旁路，不是重训E0。干预没有重算Ep，缺失不代表零。</p>'+detail('全部N传播干预及教育指标',table(rows(ds,4,'intervention_exposure.csv'),['model','N','Gini','Coverage','DED'])+table(rows(ds,4,'intervention_quality.csv'),['variant','N','Ada','KG4Ex-NOV-Set','RuleOverlap'])))
        p.append('<h3>5 教育条件下的频率偏好与支持范围</h3>'+table(rows(ds,5,'conditional_frequency_summary.csv'),['subset','model','eligible_students','pairs','CFP','CI95_low','CI95_high'])+table([x for x in rows(ds,5,'matching_support.csv') if x['model']=='E0'],['subset','student_coverage','Top10_mass_on_student_matched_item','KC_jaccard_distance_mean'])+'<p>CFP仅对有效题对学生成立。严格子集样本较少，不能外推全体；全局题目并集覆盖不等于每名学生自己的推荐受到题对覆盖。匹配指标改善不足以证明真实Top-N曝光改善。</p>')
        q=quality(ds)
        p.append('<h3>6 教育质量与学生级风险</h3><p>'+interpretations[ds][1]+'</p>'+table([x for x in q if x['N']==10],['model','Ada','Ada ΔE0','KG4Ex-NOV-Set','KG4Ex-NOV-Set ΔE0','Ep_t0.5','Ep_t0.5 ΔE0'])+detail('全部N质量及参考预算',table(q,['model','N','Ada','Ada ΔE0','Ada预算','KG4Ex-NOV-Set','KG4Ex-NOV-Set ΔE0','KG4Ex-NOV-Set预算','Ep_t0.5']))+detail('C4-B Top10各组Ada风险',table([x for x in rows(ds,6,'group_quality_risk.csv') if x['model']=='C4-B' and x['N']=='10' and x['metric']=='Ada'],['axis','group','students','mean_delta_vs_E0','individual_budget_exceed_rate','MaxLoss']))+detail('训练固定分组阈值及测试人数',table(rows(ds,6,'training_fixed_group_thresholds.csv'),['axis','training_q1_3','training_q2_3'])+'<p>阈值仅由训练侧确定，并列不拆分。Eedi/Algebra2005测试能力低组为空，XES低组仅9人；不能据此比较全部能力层或声称低能力群体已公平受益。</p>')+'</section>')
    p.append('<section id="limits"><h2>可以主张什么，以及仍未解决什么</h2><ol><li><strong>已观察到：</strong>规则标签与模型两阶段集中，且原E0存在额外覆盖收缩与同质化。</li><li><strong>机制支持：</strong>逐学生状态接图及邻居消息对推荐差异和需求对齐有实际作用；只是同checkpoint干预证据，不是完整因果分解。</li><li><strong>方法效果：</strong>MAED显著改善相对E0的需求曝光对齐，但C4-B不在所有数据集、所有指标优于M4或C0-B。</li><li><strong>尚不能主张：</strong>严格同知识点条件下频率偏好消失、曝光均匀等于公平、已实现人口群体公平或严格未来预测。</li></ol><p>建议将研究定位为“学生认知状态感知的教育需求曝光对齐与过度集中缓解”。保留严格匹配结果、Algebra2005 NOV超预算位置和个体损失，作为透明的边界与后续改进重点。</p><p>单种子结果；bootstrap为同seed内学生配对重采样200次，不代表跨种子稳定性，也未经多重比较校正。全部N点估计均报告，不根据Top10单点概括全部结果。</p></section>')
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for ds in DATASETS:
            for file in sorted((RUN/ds).rglob('*')):
                if file.is_file() and file.suffix in ('.csv','.json'):
                    z.write(file,file.relative_to(RUN).as_posix())
        for name in ('protocol.json','report_manifest.json','last_invocation.json'):z.write(RUN/name,name)
    payload=base64.b64encode(archive.getvalue()).decode()
    p.append('<section><h2>随文件携带的完整数据与来源</h2><p>下方压缩包已嵌入本HTML，包含三数据集全部统计CSV、方法说明、数据来源哈希与阶段完成记录，可离线下载核对。包含学生匿名编号及学生级统计，不含模型参数或原始作答明细。</p><button id="download">下载完整统计CSV与来源记录（ZIP）</button><p><small>原统计批次：bias_origin_amplification_seed2024_20261027。正文表格显示4位小数；CSV保留原精度。质量均值由官方逐学生结果重组，按单一分组轴去重，未把三种分组重复计作独立学生。</small></p></section><footer>Fairness-Recommend · 2026-10-28 · 单文件离线报告</footer></main><script type="application/octet-stream" id="archive">'+payload+'</script><script>document.getElementById("download").onclick=function(){const s=atob(document.getElementById("archive").textContent.trim());const a=Uint8Array.from(s,c=>c.charCodeAt(0));const u=URL.createObjectURL(new Blob([a],{type:"application/zip"}));const link=document.createElement("a");link.href=u;link.download="exploratory_results_seed2024.zip";link.click();setTimeout(()=>URL.revokeObjectURL(u),10000);};</script></body></html>')
    target=RUN/'实验结果.html';target.write_text('\n'.join(p),encoding='utf-8')
    print(target);print(f'HTML bytes={target.stat().st_size}; ZIP bytes={len(archive.getvalue())}; verified stages=18')

if __name__=='__main__':main()
