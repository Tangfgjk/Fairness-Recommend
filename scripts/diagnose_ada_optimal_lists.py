"""Offline Ada-optimal ranking and exposure diagnostics; no model training."""
from analyze_ada_upper_bound import ROOT, write_csv
from debias.io import DATASETS, read_json, write_json, sha256
from debias.context import load_context
from debias.metrics import evaluate
import numpy as np
from html import escape

OUT=ROOT/'runs/探索性实验/ada_optimal_diagnostics_20261113'
KEYS=['Ada','KG4Ex-NOV-Set','DED','ItemGini','KCGini','ItemCoverage','KCCoverage','UniqueSetRatio','ListJaccardDistance']

def table(rows):
    cols=list(rows[0])
    def fmt(x): return f'{x:.4f}' if isinstance(x,float) else escape(str(x))
    return '<table><tr>'+''.join('<th>'+escape(k)+'</th>' for k in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k in cols)+'</tr>' for r in rows)+'</table>'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    all_metrics=[];all_ranks=[];sources={}
    for ds in DATASETS:
        c=load_context(ds); folder=OUT/ds;folder.mkdir(exist_ok=True)
        mastery=np.array([[c.ada_mastery[int(u)][k] for k in range(c.q.shape[1])] for u in c.test])
        a=1-np.abs(.8-np.column_stack([np.prod(mastery[:,q>0],axis=1) for q in c.q]))
        optimal=np.argsort(-a,axis=1,kind='stable')
        # Independent random tie-breaking only; never changes Ada optimality.
        rng=np.random.default_rng(20261113)
        metrics={'Ada-optimal':evaluate(c,a,np.empty((0,3),int))}
        tie_runs=[]
        for rep in range(5):
            order=np.lexsort((rng.random(a.shape),-a),axis=1)
            synthetic=np.empty_like(a)
            np.put_along_axis(synthetic,order,np.broadcast_to(np.arange(a.shape[1],0,-1),a.shape),axis=1)
            m=evaluate(c,synthetic,np.empty((0,3),int));tie_runs.append(m)
            for n in m['top_n']:
                assert abs(m['top_n'][n]['Ada']-metrics['Ada-optimal']['top_n'][n]['Ada'])<1e-12
        write_json(folder/'optimal_metrics.json',metrics['Ada-optimal'])
        write_json(folder/'tie_sensitivity.json',[m['top_n'] for m in tie_runs])
        for name in ['E0','C0-B','G0','G1','G2','G3','F0','F1']:
            if name=='E0': base=ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024'; mp=base/'eval/metrics.json';sp=base/'uid_ex_scores.json'
            elif name=='C0-B': base=ROOT/'runs/maed_v2_semantic_compgcn_seed2024_20261024_provenance'/ds/'C0/seed2024/best/inference_B';mp=base/'eval/metrics.json';sp=base/'uid_ex_scores.json'
            else: base=ROOT/'runs/graph_causal_20261105'/ds/name/'seed2024';mp=base/'metrics.json';sp=base/'logits.npy'
            m=read_json(mp);assert m['context_hash']==c.fingerprint
            if sp.suffix=='.npy': scores=np.load(sp)
            else:
                mapping={int(r['uid'].replace('uid','')):r['scores'] for r in read_json(sp)}
                scores=np.array([mapping[int(u)] for u in c.test])
            assert scores.shape==a.shape and np.isfinite(scores).all()
            order=np.argsort(-scores,axis=1,kind='stable'); ranks=np.argsort(order,axis=1)+1
            assert all(list(order[i,:50])==r['exercises'] and int(c.test[i])==r['uid'] for i,r in enumerate(m['ranked_top50']))
            metrics[name]=m;sources[str(sp.relative_to(ROOT))]=sha256(sp)
            for n in range(5,51,5):
                chosen=optimal[:,:n];positions=np.take_along_axis(ranks,chosen,axis=1)
                cutoff=np.take_along_axis(a,optimal[:,n-1:n],axis=1)
                # Tie-aware recall: any equally good boundary item is acceptable.
                picked_a=np.take_along_axis(a,order[:,:n],axis=1)
                all_ranks.append(dict(dataset=ds,model=name,N=n,mean_rank=float(positions.mean()),median_rank=float(np.median(positions)),optimal_in_topN=float((positions<=n).mean()),optimal_in_top50=float((positions<=50).mean()),optimal_in_top100=float((positions<=100).mean()),tie_aware_topN=float((picked_a>=cutoff-1e-12).mean()),Ada_gap=metrics['Ada-optimal']['top_n'][str(n)]['Ada']-m['top_n'][str(n)]['Ada']))
        for name,m in metrics.items():
            for n,v in m['top_n'].items(): all_metrics.append(dict(dataset=ds,model=name,N=int(n),**{k:v[k] for k in KEYS}))
        for n in range(5,51,5):
            for agg,fn in [('tie-min',np.min),('tie-max',np.max)]:
                all_metrics.append(dict(dataset=ds,model=agg,N=n,**{k:float(fn([m['top_n'][str(n)][k] for m in tie_runs])) for k in KEYS}))
        write_json(folder/'context_receipt.json',{'hash':c.fingerprint,'files':c.files})
        print(ds,'complete',flush=True)
    write_csv(OUT/'metrics.csv',all_metrics);write_csv(OUT/'optimal_item_ranks.csv',all_ranks)
    write_json(OUT/'source_hashes.json',sources)
    parts=['<meta charset="utf-8"><title>Ada最优列表诊断</title><style>body{font:15px/1.7 Arial; margin:30px}table{border-collapse:collapse;font-size:13px}th,td{padding:7px;border-bottom:1px solid #ccc}th{background:#edf3f8}</style><h1>Ada最优列表：模型排名与曝光诊断</h1><p>固定KT状态与完整候选题库，逐学生最大化Ada；NOV为KG4Ex-NOV-Set。Ada/NOV/覆盖率/列表差异越高越好，Gini和DED越低越好。DED参照原教育规则（含遗忘），所以Ada最优不保证DED最小。没有训练新模型。</p><p>最优题可能并列，固定题号选出的最优集合不是唯一答案。tie-min/max为5次随机并列打破的逐指标范围，不是置信区间，也不是同时可达的最优组合。排名表同时给出tie_aware_topN：模型Top-N中达到Ada第N题门槛的比例，避免将同样优质的替代题误判为漏推荐。</p>']
    for ds in DATASETS:
        parts+=['<h2>'+ds+'</h2><h3>Top-10汇总</h3>',table([r for r in all_metrics if r['dataset']==ds and r['N']==10]),'<h3>Ada最优题在模型中的排名（Top-10）</h3>',table([r for r in all_ranks if r['dataset']==ds and r['N']==10]),'<details><summary>全部Top-5至50指标</summary>',table([r for r in all_metrics if r['dataset']==ds]),'</details>']
    (OUT/'实验结果.html').write_text('\n'.join(parts),encoding='utf-8')

if __name__=='__main__':main()
