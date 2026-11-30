"""Paper-style tables for retrospective full-KC JSD calibration evaluation."""
import csv
from html import escape
from pathlib import Path
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from debias.io import ROOT,read_json,write_json,sha256
from paper_popularity_report import table,image,data_link,DS_NAMES

NAMES={'JSD_need':'规则需求知识点 JSD ↓','JSD_history':'历史练习知识点 JSD ↓','JSD_wrong':'历史错误知识点 JSD ↓'}
CSS='body{font:15px/1.75 "Microsoft YaHei",Arial,sans-serif;color:#192c3d;background:#edf1f5;margin:0}main{max-width:1480px;margin:24px auto;padding:30px 38px;background:white}h1{font-size:29px;line-height:1.4}h2{margin-top:38px;border-bottom:2px solid #284d70;padding-bottom:8px}h3{margin-top:26px}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;border-bottom:1px solid #dfe5eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f1f5fa}.scroll{overflow:auto}.note{border-left:4px solid #bf8826;background:#fff8e9;padding:12px 18px}.meta,.caption{font-size:13px;color:#5a6b79}.ref{background:#f4f4f4;color:#687582}img{width:100%;height:auto;display:block}summary{cursor:pointer;font-weight:bold}details{margin:20px 0}a{color:#155b9e}@media(max-width:700px){main{margin:0;padding:16px}h1{font-size:23px}}'


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [{k:(None if v=='' else v) for k,v in r.items()} for r in csv.DictReader(f)]


def fmt(v):return 'NA' if v is None else f'{float(v):.4f}'


def metric_table(rows,models,key):
    lookup={(r['model'],int(r['N'])):r for r in rows}
    head='<div class="scroll"><table><thead><tr><th>N</th>'+''.join('<th>'+escape(m)+'</th>' for m in models)+'</tr></thead><tbody>'
    for n in range(5,51,5):
        vals={m:lookup[m,n].get(key) for m in models}
        levels=sorted({round(float(v),4) for m,v in vals.items() if v is not None and m!='Rule'})
        head+='<tr><td>'+str(n)+'</td>'
        for m in models:
            v=vals[m];text=fmt(v)
            if m!='Rule' and v is not None:
                level=round(float(v),4)
                if levels and level==levels[0]:text='<b>'+text+'</b>'
                elif len(levels)>1 and level==levels[1]:text='<u>'+text+'</u>'
            head+=('<td class="ref">' if m=='Rule' else '<td>')+text+'</td>'
        head+='</tr>'
    return head+'</tbody></table></div>'


def plot(out,ds,rows):
    selected=['E0','E1-v1','M4','C0-B','C4-B','MP2']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(13,4.2))
    colors=['#222222','#a575c1','#168c73','#d19415','#1672c4','#d94f47']
    lookup={(r['model'],int(r['N'])):r for r in rows}
    for ax,key,title in zip(axs,NAMES,['Rule-demand reference','Practice-history reference','Error-history reference']):
        for m,c in zip(selected,colors):
            a=[lookup[m,n].get(key) for n in range(5,51,5)]
            ax.plot(range(5,51,5),[float(v) if v is not None else np.nan for v in a],label=m,color=c,marker='o',ms=3,lw=1.6)
        ax.set(title=title,xlabel='Number of recommended exercises (N)',ylabel='Mean student-level JSD (bits)')
        ax.set_ylim(0,1);ax.grid(alpha=.15)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',frameon=False,bbox_to_anchor=(.5,0))
    fig.suptitle(DS_NAMES[ds]+' | Frozen seed2024 models | Lower = closer to the chosen KC reference',fontsize=12,y=.98)
    fig.subplots_adjust(left=.055,right=.985,bottom=.23,top=.82,wspace=.30)
    target=out/ds;target.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(target/f'KC_JSD_comparison.{ext}',dpi=180,facecolor='white')
    plt.close(fig)


def dataset_tables(ds,rows,models):
    p=['<h2>'+DS_NAMES[ds]+'：逐 N 完整统计</h2>']
    for key,title in NAMES.items():
        p.append('<h3>'+title+'</h3>'+metric_table(rows,models,key))
    top=[r for r in rows if int(r['N'])==10]
    lookup={r['model']:r for r in top}
    p.append('<h3>Top-10 教育质量与参照预算</h3>')
    p.append(table(['模型','Ada','Ada ΔE0','KG4Ex-NOV-Set','NOV ΔE0','参考预算'],
        [[m,fmt(lookup[m]['Ada']),f"{float(lookup[m]['Ada_delta_vs_E0']):+.4f}",fmt(lookup[m]['KG4Ex-NOV-Set']),
          f"{float(lookup[m]['NOV_delta_vs_E0']):+.4f}",'参照' if m=='Rule' else '通过' if lookup[m]['quality_reference_budget_pass']=='True' else '超出'] for m in models]))
    p.append('<details><summary>全部 N 的质量变化和参考预算</summary>')
    p.append(table(['模型','N','Ada ΔE0','NOV ΔE0','参考预算'],
        [[r['model'],r['N'],f"{float(r['Ada_delta_vs_E0']):+.4f}",f"{float(r['NOV_delta_vs_E0']):+.4f}",
          '参照' if r['model']=='Rule' else '通过' if r['quality_reference_budget_pass']=='True' else '超出'] for r in rows if r['model'] in models]))
    p.append('</details>')
    return p


def render(out):
    cfg=read_json(out/'config.json');rows=read_rows(out/'all_models_all_N.csv');support=read_rows(out/'reference_support.csv')
    inventory=read_rows(out/'model_inventory.csv');models=cfg['primary_models']
    paper=ROOT/'runs/论文格式文档统计'/out.name;paper.mkdir(parents=True,exist_ok=True)
    for ds in cfg['datasets']:plot(paper,ds,[r for r in rows if r['dataset']==ds])
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
       '<title>现有模型的逐学生知识点参照JSD评价</title><style>'+CSS+'</style></head><body><main>',
       '<h1>现有去偏与图改造模型，是否更符合学生知识点画像？</h1>',
       '<p class="meta">2026-11-28 · 三数据集 · seed2024 · Top-5至Top-50 · 冻结已有结果的事后新增评价</p>',
       '<p>本次对所有模型使用相同的测试学生、题库和三类知识点参照，逐学生计算完整知识点分布的 Jensen–Shannon 散度，再取学生平均。主分析采用原(0.8,0.8)联合规则需求参照；历史练习、历史错误是两种不同含义的补充参照，没有将三者加权合成一个总分。</p>']
    p.append('<p><strong>本次主分析的结果支持需求校准收益，而非所有画像同时改善：</strong>M4在三个数据集Top-10的规则需求JSD均为主比较最低值，并在全部10个N上低于E0；C4-B在需求参照下也全面低于E0。MP2并未稳定优于MP0/MP1，Algebra2005的Top-10需求JSD还高于E0。M4在Eedi与XES的Top-10历史/错误JSD反而高于E0，说明不能把“更贴近规则需求”解释成“更贴近历史练习或历史错误”。</p>')
    p.append('<h2>1. Top-10 主结果</h2>')
    for ds in cfg['datasets']:
        selected=[r for r in rows if r['dataset']==ds and r['model'] in models and int(r['N'])==10]
        best=sorted([r for r in selected if r['model']!='Rule'],key=lambda r:float(r['JSD_need']))
        p.append('<p><strong>'+DS_NAMES[ds]+'：</strong>主比较模型中，需求 JSD 最低的三个为 '+
                 '、'.join(r['model']+'（'+fmt(r['JSD_need'])+'）' for r in best[:3])+'。这是与规则需求的接近程度，不表示三个模型在教育质量或其他参照上也最优。</p>')
        p.append(table(['模型','需求 JSD ↓','历史 JSD ↓','错误 JSD ↓','需求 JSD ΔE0','Ada','NOV'],
            [[r['model'],fmt(r['JSD_need']),fmt(r['JSD_history']),fmt(r['JSD_wrong']),
              f"{float(r['JSD_need_delta_vs_E0']):+.4f}",fmt(r['Ada']),fmt(r['KG4Ex-NOV-Set'])] for m in models for r in selected if r['model']==m]))
    p.append('<div class="note">JSD 为以2为底的散度，范围0–1，越低越符合所选参照；不是平方根JS距离。不同参照并无统一优劣关系。Rule 的需求 JSD=0 是定义导致，不能作为算法胜出证据，也不参与最优/次优标记。</div>')
    p.append('<h2>2. 指标的具体定义</h2>')
    p.append(table(['参照','P(u)定义','解释'],[
        ['规则需求（主）','原联合距离最优Top-N习题，经Q投影为知识点分布；与模型采用相同N','更低=更接近人工教育需求规则，不等同于真实学习收益最优'],
        ['练习历史','测试学生全部历史作答知识点计数，包括对错与重复记录','更低=更接近历史内容接触分布，不一定更适合补弱或探索'],
        ['错误历史','同一学生response=0的作答知识点计数','更低=更关注过去错误内容，不保证学生当前仍然薄弱']]))
    p.append('<p>Q(u) 对所有模型定义一致：推荐一题，关联k个知识点，每个获得1/k，再将Top-N的总知识点曝光归一化。P与Q都在同一个完整知识点坐标上计算，不是H/M/T三维画像；这里的Q(u)概率分布也不要与模型中的Q教育评分或Q矩阵混淆。先算每个学生JSD，再平均，不先合并全体学生分布。</p>')
    p.append('<p>历史主口径使用作答行实际concepts；字段为空时使用习题Q。Algebra2005的行标签是步骤知识点，整题Q是更大集合，因此额外保留“整题Q投影历史”的核验结果。历史练习按次数加权，不是将练习过的知识点集合均匀赋权；错误历史同理。一条多知识点记录答错，也不能断言其中每个知识点都未掌握；错误画像仅是历史错误内容的代理。</p>')
    p.append(table(['数据集','测试学生','知识点维度','历史有效学生','错误有效学生','无错误排除学生','空行标签Q回退记录','步骤标签不同于整题Q记录'],
        [[DS_NAMES[r['dataset']],r['test_students'],r['KC_dimensions'],r['history_eligible_students'],r['wrong_eligible_students'],
          r['students_without_wrong_history'],r['event_concepts_missing_Q_fallback_rows'],r['event_tags_differ_from_problem_Q_rows']] for r in support]))
    p.append('<p class="caption">无错误历史的学生在错误参照下记为NA并统一排除，不填0或均匀画像；其他参照仍保留。各模型采用完全相同的有效学生集合。数据为已有历史快照，不宣称严格未来预测。</p>')
    p.append('<h2>3. 从 E0 到后续模型的需求匹配变化</h2>')
    compare=[]
    for ds in cfg['datasets']:
        for m in ('E1-v1','E2-prob','Q-fixed','M3','M4','C0-B','C3-B','C4-B','MP0','MP1','MP2'):
            a=[r for r in rows if r['dataset']==ds and r['model']==m]
            delta=[float(r['JSD_need_delta_vs_E0']) for r in a]
            compare.append([DS_NAMES[ds],m,sum(v<-1e-12 for v in delta),len(a),
                            f'{min(delta):+.4f}',f'{max(delta):+.4f}',sum(r['quality_reference_budget_pass']=='True' for r in a)])
    p.append(table(['数据集','模型','需求JSD降低的N数','全部N数','最小ΔE0','最大ΔE0','Ada/NOV预算通过N数'],compare))
    p.append('<p>参考预算沿用Ada绝对下降≤0.01、KG4Ex-NOV-Set绝对下降≤0.03，逐N报告；超出位置保留原值。降低JSD和维持教育质量应共同解读，不能用历史校准替代需求校准，也不能以平均值掩盖某个N的损失。</p>')
    for ds in cfg['datasets']:
        p.append(image(paper/ds/'KC_JSD_comparison.png',DS_NAMES[ds]+'三个知识点参照的逐N对比'))
        p.append('<p class="caption">需求参照随N采用对应的规则Top-N，因此只在相同N下直接比较模型；历史和错误参照对各N固定。三图统一使用JSD的0–1纵轴。</p>')
        p.append('<p>'+data_link(paper/ds/'KC_JSD_comparison.pdf',DS_NAMES[ds]+' 曲线PDF')+'</p>')
    p.append('<h2>4. 论文格式完整表格：每个参照一个表</h2><p>加粗为该行主比较模型最低值，下划线为次低不同值，按显示的4位小数判断并列；Rule不参与。仅seed2024，没有跨种子标准差。</p>')
    for ds in cfg['datasets']:
        dsrows=[r for r in rows if r['dataset']==ds]
        body=dataset_tables(ds,dsrows,models)
        p.extend(body)
        (paper/f'{ds}_one_metric_per_table.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>'+CSS+'</style><title>'+DS_NAMES[ds]+' 知识点JSD</title></head><body><main><h1>'+DS_NAMES[ds]+' 逐学生知识点JSD</h1><p>种子2024，JSD越低越符合所选参照；Rule为定义参照。各行主比较最优加粗、次优下划线，按显示值保留并列。指标定义和来源见同目录完整统计报告。</p>'+''.join(body)+'</main></body></html>',encoding='utf-8')
    p.append('<h2>5. 附录：图结构与采样改造对照</h2><p>包含已完成的E3/E4、A协议对照、G0–G3/F0–F1以及Rich-R0–R5；保留不同实验身份，不把所有方法都称为去偏算法。各模型来源和说明见清单。</p>')
    for ds in cfg['datasets']:
        p.append('<details><summary>'+DS_NAMES[ds]+' 所有存档模型 Top-10</summary>')
        a=[r for r in rows if r['dataset']==ds and int(r['N'])==10]
        p.append(table(['模型','需求 JSD','历史 JSD','错误 JSD','Ada','NOV'],
            [[r['model'],fmt(r['JSD_need']),fmt(r['JSD_history']),fmt(r['JSD_wrong']),fmt(r['Ada']),fmt(r['KG4Ex-NOV-Set'])] for r in a]))
        p.append('</details>')
    p.append('<details><summary>历史参照定义核验：实际作答标签 vs 整题Q投影（Top-10）</summary>')
    sa=read_rows(out/'history_definition_sensitivity.csv')
    p.append(table(['数据集','模型','参照','实际标签JSD','整题Q投影JSD'],
        [[DS_NAMES[r['dataset']],r['model'],r['reference'],fmt(r['JSD_main_event_tags']),fmt(r['JSD_Q_projected_history'])] for r in sa if int(r['N'])==10 and r['model'] in ('E0','M4','C4-B','MP2')]))
    p.append('</details><h2>6. 模型与来源说明</h2>')
    seen={}
    for r in inventory:seen[r['model']]=r['description']
    p.append(table(['模型','说明'],list(seen.items())))
    p.append('<p>旧版本MAED/CompGCN采用原best目录，图改造和元路径采用其既定完成结果；没有根据本次JSD重选checkpoint或参数。该表是跨版本的回顾性评价，不将不同训练目标、图、采样、深度同时变化的差异解释成单一模块因果贡献。本次不读取checkpoint，也不运行GPU推断。</p>')
    p.append('<p>新指标借鉴用户画像与推荐分布校准的思想，但已将坐标换成完整知识点，不沿用“User Popularity Deviation”名称。JSD变化本身不能证明消除了流行度偏差、历史曝光机制偏差或学生不公平待遇。</p>')
    archive=paper/'知识点JSD统计与复现源码.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.json','.npz') and f.name not in ('complete.json','quality_checks.json'):
                z.write(f,f.relative_to(out).as_posix())
        for rel in ('knowledge_calibration.py','knowledge_calibration_report.py','scripts/evaluate_kc_profile_jsd.py',
                    'scripts/validate_kc_profile_jsd.py','scripts/validate_e0_paper_fig1.py',
                    'tests/test_knowledge_calibration.py','kc_popularity_audit.py','paper_popularity.py',
                    'scripts/analyze_e0_paper_fig1.py','scripts/run_final_dropzero_three_seeds.py','debias/io.py'):
            z.write(ROOT/rel,'复现源码/'+rel)
    p.append('<h2>7. 下载与复现</h2><p>'+data_link(archive,'下载全部N、逐学生JSD、固定参照、模型来源哈希与源码ZIP')+'</p>')
    p.append('<p>来源分数、评价指标和Top50排名均已核验SHA-256/完成回执；numpy分数的UID顺序与已保存排名逐行核对。原始分数和历史数据均未覆盖。单独发送本HTML即可查看图片、下载PDF和统计ZIP。</p></main></body></html>')
    (paper/'统计结果.html').write_text(''.join(p),encoding='utf-8')
    for filename in ('all_models_all_N.csv','model_inventory.csv','reference_support.csv'):
        (paper/filename).write_bytes((out/filename).read_bytes())
    write_json(out/'report_location.json',{'directory':paper.relative_to(ROOT).as_posix(),'report':'统计结果.html'})
    files=[f for f in out.rglob('*') if f.is_file() and f.name!='complete.json']
    files.extend(f for f in paper.rglob('*') if f.is_file())
    write_json(out/'complete.json',{'outputs':{f.relative_to(ROOT).as_posix():sha256(f) for f in files},
                                  'renderer_sha256':sha256(Path(__file__))})
    from scripts.validate_kc_profile_jsd import validate
    validate(out)
