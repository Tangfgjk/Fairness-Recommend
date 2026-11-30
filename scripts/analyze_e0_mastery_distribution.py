"""Mastery distribution of frozen E0 recommended KCs and exercise KC-products."""
import csv
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,TOP_NS,read_json,write_json,sha256
from mastery_distribution import distribution,EDGES
from scripts.analyze_e0_paper_fig1 import read_dataset,write_csv,PRIOR
from scripts.run_final_dropzero_three_seeds import dataset_config

RUN_ID='e0_recommended_kc_mastery_seed2024_20261130'


def main():
    out=ROOT/'runs/探索性实验'/RUN_ID;out.mkdir(parents=True,exist_ok=True)
    summaries,histograms,pairs,exercises,audits=[],[],[],[],[]
    sources={}
    for p in (Path(__file__),ROOT/'mastery_distribution.py',ROOT/'scripts/analyze_e0_paper_fig1.py',ROOT/'scripts/run_final_dropzero_three_seeds.py'):
        sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    prior_sources=read_json(PRIOR/'source_manifest.json')['files']
    for ds in DATASETS:
        print(ds+': frozen E0 mastery distributions',flush=True)
        _,_,_,uids,ranked,_=read_dataset(ds,sources)
        cfg=dataset_config(ds)
        q=np.loadtxt(cfg.graph/'Q.txt',delimiter=',',dtype=int)
        front=cfg.data_root/ds/'front_features/stu2know_mastery.json'
        sources[front.relative_to(ROOT).as_posix()]=sha256(front)
        if sources[front.relative_to(ROOT).as_posix()]!=prior_sources[front.relative_to(ROOT).as_posix()]:raise ValueError('Front mastery changed from rule-fidelity audit')
        full=np.asarray(read_json(front),float)
        quant=np.full(full.shape,np.nan)
        test_triples=cfg.graph/'test_triples.txt'
        sources[test_triples.relative_to(ROOT).as_posix()]=sha256(test_triples)
        filled=set()
        with test_triples.open(encoding='utf-8-sig') as f:
            for line in f:
                h,r,t=line.split()
                if r.startswith('mlkc'):
                    k,u=int(h[2:]),int(t[3:])
                    if (u,k) in filled:raise ValueError('Duplicate evaluation mastery state')
                    filled.add((u,k));quant[u,k]=float(r[4:])
        if full.ndim!=2 or full.shape[1]!=q.shape[1] or not np.isfinite(full).all() or not np.isfinite(quant[uids]).all():raise ValueError('Incomplete student mastery')
        if (full<0).any() or (full>1).any():raise ValueError('Mastery out of bounds')
        official_path=ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/eval/metrics.json'
        sources[official_path.relative_to(ROOT).as_posix()]=sha256(official_path)
        official=read_json(official_path)
        with (PRIOR/ds/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
            prior={int(r['N']):r for r in csv.DictReader(f)}
        sources[(PRIOR/ds/'summary.csv').relative_to(ROOT).as_posix()]=sha256(PRIOR/ds/'summary.csv')
        for precision,matrix in [('full_precision',full),('Ada_relation_2dp',quant)]:
            for n in TOP_NS:
                selected=ranked['E0'][:,:n]
                values=[];weights=[];products=[]
                for i,u in enumerate(uids):
                    for j,e in enumerate(selected[i]):
                        ks=np.flatnonzero(q[e]);v=matrix[u,ks]
                        values.extend(v.tolist());weights.extend([1/len(ks)]*len(ks));products.append(float(np.prod(v)))
                        if n==50 and precision=='full_precision':
                            for k in ks:
                                pairs.append({'dataset':ds,'uid':int(u),'rank':j+1,'exercise':int(e),'KC':int(k),
                                    'KC_count_in_exercise':len(ks),'fractional_weight':1/len(ks),
                                    'mastery_full_precision':float(full[u,k]),'mastery_Ada_relation_2dp':float(quant[u,k])})
                            exercises.append({'dataset':ds,'uid':int(u),'rank':j+1,'exercise':int(e),'KC_count':len(ks),
                                'mastery_product_full_precision':float(np.prod(full[u,ks])),
                                'mastery_product_Ada_relation_2dp':float(np.prod(quant[u,ks]))})
                for mode,x,w in [('KC_fractional',values,weights),('KC_full_associations',values,None),('exercise_product',products,None)]:
                    stats,shares,counts=distribution(x,w)
                    if mode!='KC_full_associations' and abs(stats['total_weight']-len(uids)*n)>1e-7:raise ValueError('Weighted slots do not reconcile')
                    summaries.append({'dataset':ds,'N':n,'test_students':len(uids),'recommended_exercise_slots':len(uids)*n,
                                      'precision':precision,'mode':mode,**stats})
                    for b in range(10):
                        label=f'[{EDGES[b]:.1f}, {EDGES[b+1]:.1f}'+(']' if b==9 else ')')
                        histograms.append({'dataset':ds,'N':n,'precision':precision,'mode':mode,'bin':label,
                            'lower':float(EDGES[b]),'upper':float(EDGES[b+1]),'weighted_count':float(counts[b]),'share':float(shares[b])})
                    # Independent Boolean-mask histogram, including exact decimal endpoints.
                    x=np.asarray(x);w=np.ones_like(x) if w is None else np.asarray(w)
                    for b in range(10):
                        mask=(x>=EDGES[b])&((x<=EDGES[b+1]) if b==9 else (x<EDGES[b+1]))
                        if abs(w[mask].sum()-counts[b])>1e-7:raise ValueError('Independent mastery bin check failed')
                if precision=='Ada_relation_2dp':
                    ada=float((1-np.abs(.8-np.array(products))).mean())
                    if abs(ada-official['top_n'][str(n)]['Ada'])>1e-11:raise ValueError('Official Ada regression failed')
                else:
                    if abs(float(np.mean(products))-float(prior[n]['E0_mastery_mean']))>1e-11:raise ValueError('Prior full-precision exercise mastery differs')
        audits.append({'dataset':ds,'test_students':len(uids),'candidate_exercises':len(q),'KCs':q.shape[1],
            'full_precision_shape':list(full.shape),'max_difference_full_vs_relation_2dp':float(np.abs(full[uids]-quant[uids]).max()),
            'all_N_Ada_regression':True,'all_N_full_precision_product_regression':True,'all_N_independent_bin_check':True})
    for rel,value in sources.items():
        if sha256(ROOT/rel)!=value:raise ValueError('Input changed during mastery audit')
    write_csv(out/'summary_all_N.csv',summaries)
    write_csv(out/'mastery_bins_all_N.csv',histograms)
    write_csv(out/'recommended_KC_associations_Top50.csv',pairs)
    write_csv(out/'recommended_exercise_products_Top50.csv',exercises)
    write_json(out/'source_manifest.json',{'files':sources})
    write_json(out/'verification.json',{'datasets':audits,'all_source_hashes_unchanged':True,'new_training':False,'new_inference':False})
    write_json(out/'config.json',{'seed':2024,'datasets':DATASETS,'N':TOP_NS,'bins':EDGES.tolist(),
        'intervals':'left-closed right-open except final bin includes1; exact floating input values, not rounded displays',
        'primary':'full-precision per-KC mastery from front_features; 1/k weight per KC per recommended exercise',
        'association_sensitivity':'one full weight per KC association',
        'product_supplement':'product of associated KC mastery per exercise, not individual-KC mastery',
        'precision_sensitivity':'mastery from test-triple mlkc relation strings used by existing Ada evaluation'})
    from mastery_distribution_report import render
    render(out)
    print('Saved: '+str(out),flush=True)


if __name__=='__main__':main()
