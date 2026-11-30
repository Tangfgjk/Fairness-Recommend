"""Original-history-record vs frozen E0 forgetting distributions, zeros retained."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,TOP_NS,read_json,write_json,sha256
from mastery_distribution import distribution,EDGES
from kc_popularity_audit import projection
from scripts.analyze_e0_paper_fig1 import read_dataset,write_csv,PRIOR
from scripts.run_final_dropzero_three_seeds import dataset_config
from scripts.analyze_e0_kc_popularity import event_history

RUN_ID='history_E0_forgetting_seed2024_20261130'


def summarize(values,weights):
    s,p,c=distribution(values,weights)
    x=np.asarray(values).ravel();w=np.asarray(weights).ravel()
    s['positive_support_cells']=s.pop('associations')
    s['zero_share']=float(w[x==0].sum()/w.sum())
    s['positive_share']=float(w[x>0].sum()/w.sum())
    return s,p,c


def main():
    out=ROOT/'runs/探索性实验'/RUN_ID;out.mkdir(parents=True,exist_ok=True)
    sources={};stats=[];bins=[];audits=[];details=[];supports=[]
    expected=read_json(PRIOR/'source_manifest.json')['files']
    for p in (Path(__file__),ROOT/'mastery_distribution.py',ROOT/'kc_popularity_audit.py',ROOT/'scripts/analyze_e0_paper_fig1.py',
              ROOT/'scripts/analyze_e0_kc_popularity.py',ROOT/'scripts/run_final_dropzero_three_seeds.py',
              ROOT/'front_pipeline/build_er_graph.py',ROOT/'front_pipeline/generate_forgetting.py'):
        sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    def track(p,prior=False):
        rel=p.relative_to(ROOT).as_posix();value=sha256(p);sources[rel]=value
        if prior and expected[rel]!=value:raise ValueError('Different original source: '+rel)
    for ds in DATASETS:
        print(ds+': history records and frozen E0 forgetting',flush=True)
        h,ti,train,uids,ranked,_=read_dataset(ds,sources)
        cfg=dataset_config(ds);raw=cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
        q=np.loadtxt(cfg.graph/'Q.txt',delimiter=',');w=projection(q)
        fp=cfg.data_root/ds/'front_features/stu2know_forget.json';track(fp,True)
        fk=np.asarray(read_json(fp),float)
        if fk.shape!=(len(h),q.shape[1]) or not np.isfinite(fk).all() or (fk<0).any() or (fk>1).any():raise ValueError('Invalid forgetting snapshot')
        exercise=np.clip(fk@w.T,0,1)
        saved=cfg.graph/'stu2ex_forget.json';track(saved,True)
        error=float(np.abs(exercise-np.asarray(read_json(saved),float)).max())
        if error>5.00001e-7:raise ValueError('Saved exercise forgetting differs from KC mean')
        graphfk=cfg.graph/'stu2know_forget.json';track(graphfk,True)
        if not np.array_equal(fk,np.asarray(read_json(graphfk),float)):raise ValueError('Front/graph KC forgetting differs')
        seen=(h@q)>0;event_counts,event_audit=event_history(raw,q,np.arange(q.shape[1]))
        manifest=cfg.data_root/ds/'front_features/forgetting/forgetting_manifest.json'
        if manifest.exists():track(manifest)
        summaries=PRIOR/ds/'summary.csv';track(summaries)
        with summaries.open(encoding='utf-8-sig',newline='') as f:old={int(r['N']):r for r in csv.DictReader(f)}
        def add(source,cohort,n,mode,x,mass,record_count):
            s,p,c=summarize(x,mass)
            stats.append({'dataset':ds,'source':source,'cohort':cohort,'N':n,'mode':mode,
                          'record_or_recommendation_slots':record_count,**s})
            for b in range(10):
                label=f'[{EDGES[b]:.1f}, {EDGES[b+1]:.1f}'+(']' if b==9 else ')')
                bins.append({'dataset':ds,'source':source,'cohort':cohort,'N':n,'mode':mode,'bin':label,
                             'weighted_count':float(c[b]),'share':float(p[b])})
                mask=(x>=EDGES[b])&((x<=EDGES[b+1]) if b==9 else (x<EDGES[b+1]))
                if abs(mass[mask].sum()-c[b])>1e-6:raise ValueError('Independent forgetting bin check failed')
            return s
        for cohort,ids in [('all',np.arange(len(h))),('train',np.flatnonzero(train)),('test',ti)]:
            count=int(h[ids].sum())
            a=add('history',cohort,'','exercise_mean',exercise[ids],h[ids],count)
            kc_mass=h[ids]@w
            b=add('history',cohort,'','KC_fractional',fk[ids],kc_mass,count)
            add('history',cohort,'','KC_actual_event_tags',fk[ids],event_counts[ids],count)
            if abs(a['mean']-b['mean'])>1e-11:raise ValueError('KC projection mean and exercise mean differ')
            if abs(a['total_weight']-count)>1e-7:raise ValueError('History repetitions lost')
            if cohort=='test':
                per_user=h[ids]/h[ids].sum(1,keepdims=True)
                add('history','test_student_macro','','exercise_mean',exercise[ids],per_user,count)
        for source in ('E0','rule'):
            for n in TOP_NS:
                chosen=ranked[source][:,:n];mass=np.ones(chosen.shape)
                vals=np.take_along_axis(exercise[uids],chosen,axis=1)
                a=add(source,'test',n,'exercise_mean',vals,mass,len(uids)*n)
                count=np.zeros((len(uids),len(q)))
                for i,row in enumerate(chosen):np.add.at(count[i],row,1)
                b=add(source,'test',n,'KC_fractional',fk[uids],count@w,len(uids)*n)
                if abs(a['mean']-b['mean'])>1e-11:raise ValueError('Recommended KC mean mismatch')
                prior_value=float(old[n]['E0_forgetting_mean' if source=='E0' else 'rule_forgetting_mean'])
                if abs(a['mean']-prior_value)>1e-11:raise ValueError('Prior forgetting regression failed')
                if n==50:
                    for i,u in enumerate(uids):
                        for j,e in enumerate(chosen[i]):
                            ks=np.flatnonzero(q[e]);value=exercise[u,e]
                            details.append({'dataset':ds,'source':source,'uid':int(u),'rank':j+1,'exercise':int(e),
                                'KC_count':len(ks),'exercise_forgetting':float(value),
                                'KCs_in_retained_history':int(seen[u,ks].sum()),'zero_forgetting':bool(value==0)})
        counts=h.sum(1)
        for u in range(len(h)):
            supports.append({'dataset':ds,'uid':u,'split':'train' if train[u] else 'test','history_records':int(counts[u]),
                'unique_exercises':int((h[u]>0).sum()),'history_exercise_forgetting_mean':float(np.dot(h[u],exercise[u])/counts[u]),
                'history_zero_share':float(h[u,exercise[u]==0].sum()/counts[u])})
        audits.append({'dataset':ds,'all_history_records':int(h.sum()),'train_history_records':int(h[train].sum()),
            'test_history_records':int(h[ti].sum()),'test_students':len(uids),'zero_KC_cells':int((fk==0).sum()),
            'zero_exercise_cells':int((exercise==0).sum()),'positive_forgetting_KCs_absent_from_retained_history':int(((fk>0)&~seen).sum()),
            'exercise_mean_vs_saved_max_error':error,'history_repetitions_retained':True,'zero_values_retained':True,
            'all_N_E0_and_rule_forgetting_regression':True,'all_independent_histogram_checks':True,'actual_event_tag_audit':event_audit})
    for rel,value in sources.items():
        if sha256(ROOT/rel)!=value:raise ValueError('Original source changed during forgetting audit')
    write_csv(out/'summary.csv',stats);write_csv(out/'forgetting_bins.csv',bins)
    write_csv(out/'recommended_forgetting_Top50.csv',details);write_csv(out/'per_student_history_summary.csv',supports)
    write_json(out/'source_manifest.json',{'files':sources});write_json(out/'verification.json',{'datasets':audits,'originals_unchanged':True,'training':False,'inference':False})
    write_json(out/'config.json',{'datasets':DATASETS,'primary':'exercise forgetting = mean saved KC forgetting across exercise Q links',
        'history':'every original response row, correct/wrong and repeats retained; all/train/test separately',
        'recommendation':'frozen E0 seed2024 Top5..50; manual rule supplementary reference',
        'snapshot':'fixed post-history snapshot, not forgetting at each historical response time',
        'zero':'retain zeros; zero graph-edge filtering is not a filter on this analysis',
        'supplement':'per-KC 1/k distribution, actual event concepts for history, equal-test-student history weighting',
        'bins':EDGES.tolist(),'intervals':'left closed, right open except final bin includes1'})
    from forgetting_distribution_report import render
    render(out)
    print('Saved: '+str(out),flush=True)


if __name__=='__main__':main()
