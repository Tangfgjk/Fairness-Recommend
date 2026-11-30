"""Compare frozen E0 recommendations with the original (0.8,0.8) joint rule.

Only the five agreed analyses: Top-N overlap, rule-Top50 membership,
mastery/forgetting distributions, original-distance regret, and concentration.
No model fitting, inference, changed labels or new debiasing mechanism.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
from html import escape
import io
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import DATASETS, TOP_NS, digest, read_json, sha256, write_json
from e0_rule_fidelity import (TARGET, TOL, compare_rankings, joint_states,
                              regions, state_distribution)
from scripts.analyze_e0_demand_alignment import load_frozen, track, write_csv

DEFAULT_RUN = 'e0_joint_rule_fidelity_seed2024_20261128'


def selected_values(matrix, rank, n):
    return np.take_along_axis(matrix, rank[:, :n], axis=1)


def analyze(dataset, folder):
    print(f'{dataset}: validate frozen E0 and original joint-rule states', flush=True)
    ctx, scores, archived, _, _, _, sources = load_frozen(dataset)
    front = ctx.data_root / dataset / 'front_features'
    mpath, fpath = front/'stu2know_mastery.json', front/'stu2know_forget.json'
    for path in (mpath, fpath):
        track(sources, path)
    mastery, forgetting, rebuilt = joint_states(read_json(mpath), read_json(fpath), ctx.q)
    error = float(np.max(np.abs(rebuilt-ctx.distance)))
    if error > 1e-10:
        raise ValueError(f'Original full-precision joint rule cannot be reproduced: {dataset}/{error}')
    # Authoritative ranking uses the same saved full-precision distance as label construction.
    mastery, forgetting, distance = mastery[ctx.test], forgetting[ctx.test], ctx.distance[ctx.test]
    rule = np.argsort(distance, axis=1, kind='stable')
    model = np.argsort(-scores, axis=1, kind='stable')
    rule_positions = np.argsort(rule, axis=1)+1
    folder.mkdir(parents=True, exist_ok=True)
    summary, student, distributions, region_rows, histogram, item_rows = [], [], [], [], [], []
    cases, points = [], []
    for name, rank in [('rule', rule), ('E0', model)]:
        for i, uid in enumerate(ctx.test):
            for j, e in enumerate(rank[i, :50]):
                points.append({'dataset': dataset, 'source': name, 'uid': int(uid), 'source_rank': j+1,
                               'exercise': int(e), 'rule_rank': int(rule_positions[i, e]),
                               'mastery_product': float(mastery[i, e]), 'forgetting_mean': float(forgetting[i, e]),
                               'original_distance': float(distance[i, e]), 'E0_score': float(scores[i, e]),
                               'KCs': ' '.join(map(str, np.flatnonzero(ctx.q[e])))})
    bins = np.linspace(0., 1., 21)
    for n in TOP_NS:
        people = compare_rankings(distance, model, ctx.test, n)
        student.extend({'dataset': dataset, **r} for r in people)
        row = {'dataset': dataset, 'N': n, 'test_students': len(ctx.test), 'candidate_items': len(ctx.q)}
        for key in ('overlap_count','overlap_share','tie_aware_overlap_share','in_rule_top50_share',
                    'in_rule_top50_tie_share','in_rule_top50_not_topN_share','outside_rule_top50_share',
                    'rule_distance_mean','E0_distance_mean','distance_gap'):
            row[key] = float(np.mean([p[key] for p in people]))
        row.update({'zero_overlap_student_share': float(np.mean([p['overlap_count']==0 for p in people])),
                    'all_in_rule_top50_student_share': float(np.mean([p['in_rule_top50_share']==1 for p in people])),
                    'distance_gap_student_q50': float(np.median([p['distance_gap'] for p in people])),
                    'distance_gap_student_q95': float(np.quantile([p['distance_gap'] for p in people], .95))})
        exposure = {}
        selected = {}
        for name, rank in [('rule', rule), ('E0', model)]:
            a, b, d = [selected_values(x, rank, n) for x in (mastery, forgetting, distance)]
            selected[name] = (a,b,d)
            stat = {'dataset': dataset, 'N': n, 'source': name, **state_distribution(a,b,d)}
            distributions.append(stat)
            region_rows.extend({'dataset': dataset, 'N': n, 'source': name, 'band': .05, **r} for r in regions(a,b))
            counts = np.bincount(rank[:, :n].ravel(), minlength=len(ctx.q))
            exposure[name] = counts
            row[name+'_covered_items'] = int(np.count_nonzero(counts))
            row[name+'_top10_item_mass'] = float(np.sort(counts)[-10:].sum()/counts.sum())
            for key in ('mastery_mean','forgetting_mean','mastery_abs_offset','forgetting_abs_offset',
                        'mastery_squared_offset','forgetting_squared_offset','both_within_0.05','both_within_0.10'):
                row[name+'_'+key] = stat[key]
            grid, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=[bins,bins])
            if grid.sum() != a.size:
                raise ValueError('M/F histogram lost recommendations')
            for mi in range(20):
                for fi in range(20):
                    histogram.append({'dataset':dataset,'N':n,'source':name,'mastery_low':float(bins[mi]),
                                      'mastery_high':float(bins[mi+1]),'forgetting_low':float(bins[fi]),
                                      'forgetting_high':float(bins[fi+1]),'slots':int(grid[mi,fi]),
                                      'share':float(grid[mi,fi]/a.size)})
        if abs(row['distance_gap']-(row['E0_distance_mean']-row['rule_distance_mean'])) > TOL:
            raise ValueError('Paired distance regret does not reconcile')
        if abs(row['overlap_share']+row['in_rule_top50_not_topN_share']+row['outside_rule_top50_share']-1) > TOL:
            raise ValueError('Exact rank strata do not cover all recommended slots')
        # A fixed group of E0's ten most-exposed items, evaluated in BOTH lists.
        top_model = np.argsort(-exposure['E0'], kind='stable')[:10]
        top_rule = np.argsort(-exposure['rule'], kind='stable')[:10]
        row['rule_mass_on_E0_top10_items'] = float(exposure['rule'][top_model].sum()/(len(ctx.test)*n))
        row['E0_mass_on_rule_top10_items'] = float(exposure['E0'][top_rule].sum()/(len(ctx.test)*n))
        for e in range(len(ctx.q)):
            value = {'dataset':dataset,'N':n,'exercise':e,'KCs':' '.join(map(str,np.flatnonzero(ctx.q[e]))),
                     'KC_count':int(ctx.q[e].sum()),'rule_count':int(exposure['rule'][e]),
                     'E0_count':int(exposure['E0'][e]),'count_difference':int(exposure['E0'][e]-exposure['rule'][e]),
                     'rule_share':float(exposure['rule'][e]/(len(ctx.test)*n)),
                     'E0_share':float(exposure['E0'][e]/(len(ctx.test)*n)),
                     'in_E0_top10_items':bool(e in top_model),'in_rule_top10_items':bool(e in top_rule)}
            for name, rank in [('rule',rule),('E0',model)]:
                ids = np.flatnonzero((rank[:, :n]==e).any(1))
                for suffix, matrix in [('mastery_mean',mastery),('forgetting_mean',forgetting),('distance_mean',distance)]:
                    value[name+'_'+suffix] = float(matrix[ids,e].mean()) if len(ids) else None
            item_rows.append(value)
        summary.append(row)
        if n==10:
            ordered = sorted(people, key=lambda x:(x['distance_gap'],x['uid']))
            picked = {'small_gap':ordered[:3], 'middle_gap':ordered[max(0,len(ordered)//2-1):len(ordered)//2+2],
                      'large_gap':ordered[-3:]}
            for tag, selection in picked.items():
                for person in selection:
                    i = int(np.flatnonzero(ctx.test==person['uid'])[0])
                    for name, rank in [('rule',rule),('E0',model)]:
                        for j,e in enumerate(rank[i,:10]):
                            cases.append({'case_group':tag, 'dataset':dataset,'uid':person['uid'],'source':name,
                                          'rank':j+1,'exercise':int(e),'rule_rank':int(rule_positions[i,e]),
                                          'mastery_product':float(mastery[i,e]),'forgetting_mean':float(forgetting[i,e]),
                                          'original_distance':float(distance[i,e]),'E0_score':float(scores[i,e])})
    data = {'summary':summary,'per_student':student,'distributions':distributions,'regions':region_rows,
            'histogram_2d':histogram,'item_concentration':item_rows,'recommendation_points_top50':points,
            'illustrative_students_top10':cases}
    for name, values in data.items():
        write_csv(folder/(name+'.csv'),values)
    write_json(folder/'source_manifest.json',{'files':sources,'dataset':dataset,'context_hash':ctx.fingerprint,
        'formula':'sqrt((0.8-product(KC mastery))**2+(0.8-mean(KC forgetting))**2)',
        'front_state_to_saved_full_precision_distance_max_abs_error':error,
        'rule_rank_source':'saved full-precision joint distances; stable exercise ID ties',
        'E0_rank_source':'frozen E0 score matrix; stable exercise ID ties; full catalog',
        'pool_size':50,'target_mastery':.8,'target_forgetting':.8,'training':False,'recommender_forward':False})
    print(f'{dataset}: completed five analyses at Top5..50',flush=True)
    return data,sources,(mastery,forgetting,distance,rule,model)


LABELS = {'dataset':'数据集','N':'N','source':'列表','test_students':'测试学生数',
          'overlap_share':'最优Top-N交集占比','tie_aware_overlap_share':'接受并列替代后的交集占比',
          'in_rule_top50_share':'落在人工Top-50内','in_rule_top50_tie_share':'Top-50门槛内(含并列)',
          'in_rule_top50_not_topN_share':'人工Top-N外、Top-50内','outside_rule_top50_share':'人工Top-50外',
          'rule_distance_mean':'理论最优平均距离','E0_distance_mean':'E0平均距离','distance_gap':'距离差(E0−最优)',
          'rule_mastery_mean':'最优平均掌握度','E0_mastery_mean':'E0平均掌握度',
          'rule_forgetting_mean':'最优平均遗忘度','E0_forgetting_mean':'E0平均遗忘度',
          'rule_covered_items':'理论覆盖题数','E0_covered_items':'E0覆盖题数',
          'rule_top10_item_mass':'最优列表自身最常推10题占比','E0_top10_item_mass':'E0自身最常推10题占比',
          'rule_mass_on_E0_top10_items':'同10题在最优列表中的占比',
          'mastery_mean':'掌握度均值','mastery_median':'掌握度中位数','forgetting_mean':'遗忘度均值',
          'forgetting_median':'遗忘度中位数','mastery_abs_offset':'掌握度绝对偏离','forgetting_abs_offset':'遗忘度绝对偏离',
          'distance_mean':'平均人工距离','distance_median':'人工距离中位数','both_within_0.05':'两维均在0.8±0.05',
          'both_within_0.10':'两维均在0.8±0.10','mastery_region':'掌握度区域','forgetting_region':'遗忘度区域',
          'share':'推荐位置占比','slots':'推荐位置数','exercise':'习题ID','KCs':'知识点',
          'rule_count':'理论推荐次数','E0_count':'E0推荐次数','count_difference':'次数差(E0−理论)',
          'E0_mastery_mean':'E0平均掌握度','E0_forgetting_mean':'E0平均遗忘度',
          'uid':'学生ID','overlap_count':'交集题数'}
WORDS = {'rule':'人工函数最优','E0':'E0模型推荐','low':'低于0.75','near':'0.75至0.85','high':'高于0.85'}
PERCENT = {'overlap_share','tie_aware_overlap_share','in_rule_top50_share','in_rule_top50_tie_share',
           'in_rule_top50_not_topN_share','outside_rule_top50_share','rule_top10_item_mass','E0_top10_item_mass',
           'rule_mass_on_E0_top10_items','share','both_within_0.05','both_within_0.10'}


def table(rows, keys):
    def cell(key,value):
        if value is None:return '—'
        if isinstance(value,str):return escape(WORDS.get(value,value))
        if key in PERCENT:return f'{value:.2%}'
        if isinstance(value,(int,np.integer)):return str(value)
        return f'{value:.4f}'
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(LABELS.get(k,k))+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(k,row.get(k))+'</td>' for k in keys)+'</tr>' for row in rows)+'</tbody></table></div>'


def state_figures(folder, states):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    m,f,d,r,e = states
    data=[]
    bins=np.linspace(0,1,21)
    for rank in (r,e):
        x,y=selected_values(m,rank,10),selected_values(f,rank,10)
        hist,_,_=np.histogram2d(x.ravel(),y.ravel(),bins=[bins,bins])
        data.append(hist/x.size*100)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',sharex=True,sharey=True)
    high=max(x.max() for x in data)
    for ax,hist,title in zip(axes,data,['Original-rule optimal Top-10','E0 model Top-10']):
        im=ax.pcolormesh(bins,bins,hist.T,cmap='Blues',vmin=0,vmax=high,shading='flat')
        ax.axvline(.8,color='#9b4a2b',lw=.8,ls='--');ax.axhline(.8,color='#9b4a2b',lw=.8,ls='--')
        ax.scatter([.8],[.8],marker='*',s=90,facecolor='#b84425',edgecolor='white',linewidth=.6,zorder=5)
        ax.add_patch(Rectangle((.75,.75),.1,.1,fill=False,edgecolor='#b84425',linewidth=1.1))
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Exercise mastery (KC product)',title=title,aspect='equal')
    axes[0].set_ylabel('Exercise forgetting (KC mean)')
    fig.colorbar(im,ax=axes,label='Recommendation slots (%)',shrink=.85)
    fig.suptitle(folder.name+' | same test students, full candidate catalog',fontsize=11)
    state=folder/'mastery_forgetting_top10.png';fig.savefig(state,dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.0),layout='constrained')
    for rank,name,color in [(r,'Rule optimum','#245f85'),(e,'E0 model','#ad542f')]:
        values=np.sort(selected_values(d,rank,10).ravel())
        ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=f'{name} (mean={values.mean():.4f})',color=color)
    ax.set(xlim=(0,float(max(d[np.arange(len(d))[:,None],r[:,:10]].max(),d[np.arange(len(d))[:,None],e[:,:10]].max()))*1.04),
           ylim=(0,1.02),xlabel='Original joint distance to (0.8, 0.8)',ylabel='Cumulative slot share',title=folder.name+' | Top-10 distance distribution')
    ax.legend(loc='lower right');ax.grid(alpha=.18)
    cdf=folder/'original_distance_cdf_top10.png';fig.savefig(cdf,dpi=170);plt.close(fig)
    return [p.name for p in (state,cdf)]


def image_tag(path, alt):
    return '<img alt="'+escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def report(root, datasets, data, figures):
    css='''*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#253748;font:16px/1.85 "Microsoft YaHei",Arial,sans-serif}main{max-width:1360px;margin:auto;padding:30px}header,section{background:white;margin-bottom:22px;padding:28px 34px;border:1px solid #dce3e9;border-radius:8px}h1{font-size:30px;line-height:1.45}h2{font-size:23px;border-bottom:2px solid #2a5878;padding-bottom:10px}h3{font-size:19px;color:#2a5878}.scroll{overflow:auto}table{font-size:13px;white-space:nowrap;border-collapse:collapse;width:100%;margin:14px 0}th,td{text-align:right;padding:9px 11px;border-bottom:1px solid #dce3e9}th{background:#edf3f7}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f5f8fa}a{color:#245f85}nav{display:flex;gap:20px;flex-wrap:wrap}.note{background:#f0f6fa;padding:13px 18px;border-left:4px solid #5382a0}.warning{background:#fff7ed;padding:13px 18px;border-left:4px solid #ba843c}img{width:100%;max-width:1050px;display:block;margin:20px auto}details{border-top:1px solid #dce3e9;margin-top:18px;padding-top:12px}summary{color:#245f85;cursor:pointer;font-weight:bold}.download{display:inline-block;background:#245f85;color:white;padding:9px 16px;border-radius:5px;text-decoration:none}small{color:#5b7080}code{overflow-wrap:anywhere}@media(max-width:700px){main{padding:10px}header,section{padding:18px}h1{font-size:24px}table{font-size:12px}}@media print{body{background:white}main{max-width:none;padding:0}header,section{border:0;padding:10px 0}h2{break-after:avoid}.download,nav{display:none}.scroll{overflow:visible}table{white-space:normal;font-size:9px}img{max-height:450px;object-fit:contain}}'''
    p=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E0是否学到了人工推荐规则？</title><style>'+css+'</style></head><body><main>',
       '<header><h1>E0是否学到了人工推荐规则？</h1><p>原始联合函数目标 (0.8, 0.8) · 三数据集 · seed 2024 · 2026-11-28</p><h2>结果摘要</h2>']
    top=[next(r for r in data[ds]['summary'] if r['N']==10) for ds in datasets]
    p.append(table(top,['dataset','overlap_share','tie_aware_overlap_share','in_rule_top50_share','rule_distance_mean','E0_distance_mean','distance_gap']))
    for row in top:
        ds=row['dataset']
        p.append(f'<p><strong>{escape(ds)}：</strong>E0平均每10题找回人工最优Top10中的{row["overlap_count"]:.2f}题，{row["in_rule_top50_share"]:.2%}落在规则Top50优质候选池；'
                 f'平均人工距离由最优的{row["rule_distance_mean"]:.4f}增至{row["E0_distance_mean"]:.4f}。'
                 f'E0推荐的掌握度/遗忘度均值为({row["E0_mastery_mean"]:.4f}, {row["E0_forgetting_mean"]:.4f})，'
                 f'人工最优列表为({row["rule_mastery_mean"]:.4f}, {row["rule_forgetting_mean"]:.4f})。</p>')
    p+=['<p class="note">这里“理论最优”严格指：在相同测试学生、完整题库和既定状态下，使原人工函数平均距离最小的Top-N；不是单独Ada最大，也不是实际学习收益的唯一最优解。</p>',
        '<nav><a href="#definition">公式与比较口径</a>'+''.join(f'<a href="#{ds}">{escape(ds)}</a>' for ds in datasets)+'<a href="#interpretation">如何解释</a><a href="#sources">来源与明细</a></nav></header>',
        '<section id="definition"><h2>比较的是同一人工目标，而非另外定义的去偏指标</h2>'
        '<p>每位学生u、每道习题e的人工距离为：<strong>d(u,e) = √[(0.8−M(u,e))² + (0.8−F(u,e))²]</strong>。M为Q矩阵指定知识点掌握度的乘积；F为这些知识点遗忘度的平均值。距离越小越符合原推荐规则。</p>'
        '<p>人工列表按全精度距离升序；E0按冻结模型分数降序。候选题库、学生群体和N一致，均无重复选题。分析全部Top-5至50（步长5）；主表展示Top10。两个0.8是目标坐标，模型分数不要求数值等于人工距离。</p>'
        '<p>训练时人工Top50是等标签正例，原BCE没有直接回归距离或监督这50题的内部次序。因此，找回Top50与排序至最优Top-N是两个不同检查。</p>'
        '<p>精确交集使用原代码的题号并列打破规则；并列替代交集保留严格更优题的份额，只允许边界同分题替换，不能用多道边界题抵消漏掉严格优选题。Top50门槛内占比则仅用于判断候选池资格。</p>'
        '<p>均值/中位数之外，提供逐学生结果及完整分布。总体比例以推荐位置计；因所有学生同N，也等于学生内比例的宏平均。区域0.75—0.85是描述性“0.8±0.05”区间，不是新增训练阈值。</p></section>']
    for ds in datasets:
        t=data[ds];row=next(r for r in t['summary'] if r['N']==10)
        small=[r for r in t['summary'] if r['N'] in (5,10,50)]
        dist=[r for r in t['distributions'] if r['N']==10]
        items=[r for r in t['item_concentration'] if r['N']==10]
        p += [f'<section id="{ds}"><h2>{escape(ds)}</h2><h3>1. 人工最优Top-N与模型选题有多少重合？</h3>',
              table(small,['N','overlap_share','tie_aware_overlap_share','in_rule_top50_share','in_rule_top50_tie_share']),
              '<h3>2. 是优质候选池没找回，还是池内排序不够好？</h3>',
              table(small,['N','overlap_share','in_rule_top50_not_topN_share','outside_rule_top50_share']),
              '<p>本表三列互斥且合计100%。第一列为人工Top-N内；第二列为Top-N之外但仍在人工Top50内；第三列为人工Top50之外。N=50时第二列必为零。后两种情形不能混为同一种训练问题。</p>',
              '<h3>3. 推荐的掌握度和遗忘度是否靠近(0.8,0.8)？</h3>',
              table(dist,['source','mastery_mean','mastery_median','forgetting_mean','forgetting_median','mastery_abs_offset','forgetting_abs_offset','both_within_0.05','both_within_0.10']),
              image_tag(root/ds/figures[ds][0],'人工最优与E0 Top10在掌握度、遗忘度平面上的分布；同色标，星号为0.8目标，方框为±0.05。'),
              '<p>颜色为该列表全部推荐位置的占比，两幅图共享色标。红星为目标(0.8,0.8)，红框为两维均在0.75—0.85的区域。有限题库下，人工最优本身也可能偏离目标；应比较两种列表，而非要求模型每题都到0.8。</p>',
              '<details><summary>二维九区域占比（低于0.75／0.75—0.85／高于0.85）</summary>',
              table([r for r in t['regions'] if r['N']==10],['source','mastery_region','forgetting_region','slots','share']),'</details>',
              '<h3>4. 模型推荐离原人工函数的最优解差多少？</h3>',
              table(small,['N','rule_distance_mean','E0_distance_mean','distance_gap']),
              image_tag(root/ds/figures[ds][1],'原人工距离累计分布；在相同分位，越靠左越接近目标。'),
              '<p>距离差先对同一学生的两种列表求均值之差，再对学生汇总；因为每个学生同N，也等于总体推荐位置均值之差。它在同一候选题库下不能为负。CSV另含学生差距的中位数、95%分位及逐学生值；这些描述分布，不是多随机种子置信区间。</p>',
              '<h3>5. 模型和规则是否集中在相同的题、相同的区域？</h3>',
              table(small,['N','rule_covered_items','E0_covered_items','rule_top10_item_mass','E0_top10_item_mass','rule_mass_on_E0_top10_items']),
              '<p>前两种“最常推10题占比”分别使用各列表自身的前10题。最后一列固定为E0最常推的同一组10题，查看它们在理论列表中应占多少，可避免比较不同题目组。</p>',
              '<h4>E0最常推荐的10道题：与理论推荐对照</h4>',
              table(sorted([r for r in items if r['in_E0_top10_items']],key=lambda r:(-r['E0_count'],r['exercise'])),
                    ['exercise','KCs','rule_count','E0_count','count_difference','E0_mastery_mean','E0_forgetting_mean']),
              '<p>表中掌握度、遗忘度按实际获得该题推荐的学生计算。同一道题对不同学生的状态不同，不能给它一个固定的全局教育距离。完整CSV同时保存理论列表的对应状态均值。</p>',
              '<details><summary>规则最常推荐的10道题</summary>',
              table(sorted([r for r in items if r['in_rule_top10_items']],key=lambda r:(-r['rule_count'],r['exercise'])),
                    ['exercise','KCs','rule_count','E0_count','count_difference']),'</details>',
              '<details><summary>全部Top-5至50的主要结果</summary>',
              table(t['summary'],['N','overlap_share','tie_aware_overlap_share','in_rule_top50_share','rule_distance_mean','E0_distance_mean','distance_gap','rule_mastery_mean','E0_mastery_mean','rule_forgetting_mean','E0_forgetting_mean']),'</details></section>']
    p += ['<section id="interpretation"><h2>如何解释这些结果？</h2>'
          '<p><strong>先判断原规则有没有被实现。</strong>Top-N交集低但Top50命中较高，意味着需要关注候选池内部排序；Top50命中也低，则优质候选找回同样不足。模型训练并未直接回归人工分数，因此排序偏离不能自动称为因果偏差。</p>'
          '<p><strong>再判断集中是否有规则依据。</strong>理论列表本身也可能集中；如果E0覆盖更窄、反复推荐的题在理论列表占比却很小，且推荐状态和人工距离更差，才构成原目标下的额外集中证据。这里没有将训练与测试不同群体的集中度直接相减归因。</p>'
          '<p class="warning">本轮只检查既定人工目标的复现程度。KT/遗忘估计、Q矩阵和目标0.8均是参照前提；不能把规则最优等同于实际学习收益最优，也不能只凭重合率宣称已经识别了流行度或因果偏差。未训练、未调整参数，原数据、分数与历史报告保持不变。</p></section>',
          '<section id="sources"><h2>来源和明细</h2><p>来源为当前项目正式数据、前置掌握/遗忘文件及冻结E0 seed2024推荐分数。前置状态重建的联合距离与原全精度距离逐元素核对，模型Top50与归档逐学生核对。</p>']
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*.csv'))+sorted(root.rglob('source_manifest.json'))+[root/'analysis_config.json']:
            z.write(path,path.relative_to(root).as_posix())
    p.append('<p><a class="download" download="E0人工规则五项核对明细.zip" href="data:application/zip;base64,'+base64.b64encode(mem.getvalue()).decode()+'">下载全部CSV及来源记录</a></p>')
    p.append('<details><summary>复算命令与文件说明</summary><p><code>python -u scripts/analyze_e0_rule_fidelity.py</code></p><p>summary为全部N汇总；per_student为逐学生核对；recommendation_points_top50为两种列表的逐题M/F/距离/模型分数；distributions和histogram_2d为完整分布；item_concentration为逐习题曝光；illustrative_students_top10选距离差最小、中间、最大各3名学生作例子，不作为总体结论依据。</p><p>本HTML内嵌全部图和CSV压缩包，可以单独发送，无外部网络或同目录文件依赖。原始统计脚本与来源哈希保存在本地项目。</p></details></section></main></body></html>')
    (root/'实验结果.html').write_text('\n'.join(p),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',default=','.join(DATASETS))
    parser.add_argument('--run-id',default=DEFAULT_RUN)
    args=parser.parse_args()
    datasets=list(dict.fromkeys(x.strip() for x in args.datasets.split(',') if x.strip()))
    if not datasets or any(x not in DATASETS for x in datasets):parser.error('Unsupported dataset')
    if not args.run_id or args.run_id in ('.','..') or any(c in args.run_id for c in '/\\:<>"|?*'):parser.error('Invalid run-id')
    root=ROOT/'runs/探索性实验'/args.run_id;root.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'e0_rule_fidelity.py',ROOT/'scripts/analyze_e0_demand_alignment.py',
           ROOT/'debias/context.py',ROOT/'front_pipeline/build_er_graph.py']
    code={p.relative_to(ROOT).as_posix():sha256(p) for p in files}
    config={'version':'E0_joint_rule_fidelity_v1','datasets':datasets,'top_ns':list(TOP_NS),'pool_size':50,
            'target':[.8,.8],'seed':2024,'descriptive_region_band':.05,'code_sha256':code,
            'training':False,'recommender_forward':False}
    cp=root/'analysis_config.json'
    if cp.exists() and read_json(cp)!=config:raise ValueError('Existing run has a different contract; choose another run-id')
    write_json(cp,config)
    data,figures,sources={}, {}, dict(code)
    for ds in datasets:
        data[ds],src,states=analyze(ds,root/ds);sources.update(src)
        figures[ds]=state_figures(root/ds,states)
    for name in ('summary','distributions','regions'):
        write_csv(root/('all_datasets_'+name+'.csv'),[r for ds in datasets for r in data[ds][name]])
    for rel,expected in sources.items():
        if sha256(ROOT/rel)!=expected:raise ValueError('Input changed during analysis: '+rel)
    write_json(root/'source_manifest.json',{'files':sources,'formula':'sqrt((0.8-M_product)^2+(0.8-F_mean)^2)',
                                          'training':False,'recommender_forward':False})
    report(root,datasets,data,figures)
    write_json(root/'complete.json',{'completed_at_UTC':datetime.now(timezone.utc).isoformat(),
        'contract_hash':digest(config),'training':False,'recommender_forward':False,'optimizer_updates':0,
        'outputs':{p.relative_to(root).as_posix():sha256(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='complete.json'}})
    for ds in datasets:
        row=next(r for r in data[ds]['summary'] if r['N']==10)
        print(ds, {k:round(row[k],6) for k in ('overlap_share','in_rule_top50_share','rule_distance_mean','E0_distance_mean','distance_gap')},flush=True)
    print('Report:',root/'实验结果.html',flush=True)


if __name__=='__main__':
    main()
