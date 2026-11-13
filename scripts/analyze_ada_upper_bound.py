"""Exact Ada-only Top-N optimum under the current fixed evaluation snapshot."""
from pathlib import Path
import sys
import csv
from html import escape
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,read_json,write_json,sha256
from debias.context import load_context
from debias.metrics import evaluate

OUT=ROOT/'runs/探索性实验/ada_upper_bound_20261109'


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def analyze(dataset):
    ctx=load_context(dataset)
    mastery=np.array([[ctx.ada_mastery[int(u)][k] for k in range(ctx.q.shape[1])] for u in ctx.test])
    products=np.column_stack([np.prod(mastery[:,row>0],axis=1) for row in ctx.q])
    ada=1-np.abs(products-.8)
    rank=np.argsort(-ada,axis=1,kind='stable')
    ordered=np.take_along_axis(ada,rank,axis=1)
    bound=np.cumsum(ordered,axis=1)/np.arange(1,len(ctx.q)+1)
    # Same scoring matrix through the existing metric implementation must attain
    # these bounds, including rounded mastery and multi-KC products.
    verified=evaluate(ctx,ada,np.empty((0,3),dtype=int))
    models={}
    sources={}
    for arm in ('G0','G1','G2','G3','F0','F1'):
        p=ROOT/'runs/graph_causal_20261105'/dataset/arm/'seed2024/metrics.json'
        models[arm]=read_json(p);sources[str(p.relative_to(ROOT))]=sha256(p)
    p=ROOT/'runs/merit_frequency_20261022'/dataset/'E0/seed2024/eval/metrics.json'
    models['E0']=read_json(p);sources[str(p.relative_to(ROOT))]=sha256(p)
    summaries=[];individual=[];comparison=[]
    for n in range(5,51,5):
        values=bound[:,n-1]
        if not np.isclose(values.mean(),verified['top_n'][str(n)]['Ada'],atol=1e-12,rtol=0):
            raise ValueError('Bound differs from original evaluator')
        perfect=(np.abs(products-.8)<=1e-12).sum(1)
        summaries.append({'dataset':dataset,'N':n,'upper_Ada':float(values.mean()),
            'min_student_upper':float(values.min()),'median_student_upper':float(np.median(values)),
            'max_student_upper':float(values.max()),'students':len(ctx.test),
            'students_attaining_1':int((perfect>=n).sum())})
        for row,uid in enumerate(ctx.test):
            individual.append({'uid':int(uid),'N':n,'upper_Ada':float(values[row]),
                'perfect_items':int(perfect[row]),'best_single_item_Ada':float(ordered[row,0]),
                'selected_exercises':' '.join(map(str,rank[row,:n]))})
        for arm,m in models.items():
            if m['context_hash']!=ctx.fingerprint:raise ValueError('Model evaluation context differs')
            lookup={r['uid']:r['Ada'] for r in m['per_user'] if r['N']==n}
            actual=np.array([lookup[int(u)] for u in ctx.test])
            if (actual>values+1e-10).any():raise ValueError('Model exceeds per-student bound')
            comparison.append({'dataset':dataset,'N':n,'model':arm,'Ada':float(actual.mean()),
                'upper_Ada':float(values.mean()),'remaining_gap':float((values-actual).mean()),
                'median_student_gap':float(np.median(values-actual)),
                'students_gap_gt_001':float(np.mean(values-actual>.01)),
                'students_gap_gt_005':float(np.mean(values-actual>.05))})
    folder=OUT/dataset;folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'student_upper_bounds.csv',individual)
    write_csv(folder/'model_gaps.csv',comparison)
    write_json(folder/'source_receipt.json',{'context_hash':ctx.fingerprint,'data_files':ctx.files,
        'model_metrics':sources,'target_mastery':.8,'candidate_policy':'entire catalog; unique exercises; no additional constraints',
        'Ada_mastery':'rounded mlkc relations in test_triples.txt, matching original evaluator',
        'ranking':'descending 1-abs(0.8-product of required KC mastery), stable exercise ID ties',
        'perfect_tolerance':1e-12,'verified_original_evaluator':True})
    print(dataset,[(r['N'],round(r['upper_Ada'],6),r['students_attaining_1']) for r in summaries],flush=True)
    return summaries,comparison


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[];comparison=[]
    for dataset in DATASETS:
        s,c=analyze(dataset);summary.extend(s);comparison.extend(c)
    write_csv(OUT/'upper_bounds.csv',summary)
    write_csv(OUT/'model_gaps.csv',comparison)
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ada可达上限</title><style>body{font:16px/1.8 Arial,"Microsoft YaHei";max-width:1300px;margin:30px auto;padding:20px;color:#23364a}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:10px;border-bottom:1px solid #ccd6df;text-align:right}th{background:#edf3f8}h2{margin-top:40px}.scroll{overflow:auto}</style><h1>固定教育状态下的Ada可达上限</h1><p>逐学生、逐题计算 1−|0.8−该题所需知识点掌握度乘积|，选取最高N题。使用原评价中test_triples.txt的两位小数掌握关系，候选范围为完整题库。优化仅针对Ada，其他指标及曝光约束另行评价。</p><p>固定KT状态与题库下的精确上限，与无约束的数值上限1区分。Top-N达到1需要至少N道不同习题的掌握乘积等于0.8。计算与现有评价函数逐N核对，所有模型逐学生得分均未超上限。</p>']
    for dataset in DATASETS:
        html.append('<h2>'+escape(dataset)+'</h2><div class="scroll"><table><tr><th>N</th><th>可达上限</th><th>E0</th><th>G0</th><th>G1</th><th>G2</th><th>G3</th><th>F0</th><th>F1</th><th>可达1学生数</th></tr>')
        for row in [r for r in summary if r['dataset']==dataset]:
            vals=[row['N'],f"{row['upper_Ada']:.6f}"]
            vals.extend(f"{next(r['Ada'] for r in comparison if r['dataset']==dataset and r['N']==row['N'] and r['model']==arm):.6f}" for arm in ('E0','G0','G1','G2','G3','F0','F1'))
            vals.append(f"{row['students_attaining_1']}/{row['students']}")
            html.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in vals)+'</tr>')
        html.append('</table></div>')
    html.append('<p>完整精度及学生级选题清单见同目录CSV。报告日期2026-11-09。</p></html>')
    (OUT/'Ada上限与模型对照.html').write_text('\n'.join(html),encoding='utf-8')


if __name__=='__main__':main()
