"""KC-level companion to the frozen E0 paper-Figure-1 exercise audit."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,read_json,sha256,write_json
from debias.metrics import gini,total_variation
from paper_popularity import category_profiles,cumulative_curve,student_groups,js_divergence
from kc_popularity_audit import projection,mass_partition,list_exposure,probabilities,row_tv,set_overlap
from scripts.analyze_e0_paper_fig1 import read_dataset,write_csv,serial,DEFAULT_RUN
from scripts.run_final_dropzero_three_seeds import dataset_config

VIEWS=('all_attempts','train_attempts','all_unique_items','all_full_associations','all_event_concepts')


def analyze(ds,view,h,ti,train,uids,ranked,q,names,kcids,out,event_counts=None):
    fractional=view!='all_full_associations'
    w=projection(q,fractional)
    hist=(h>0).astype(float) if view=='all_unique_items' else h
    kc_history=event_counts if view=='all_event_concepts' else hist@w
    reference=kc_history[train].sum(0) if view=='train_attempts' else kc_history.sum(0)
    own=kc_history[ti]
    part=mass_partition(reference)
    cat,order=part['category'],part['order']
    profiles=category_profiles(own,cat)
    groups,ties=student_groups(profiles,uids)
    folder=out/view/ds
    folder.mkdir(parents=True,exist_ok=True)
    grouped,students,kcs,summaries,curves=[],[],[],[],[]
    audit=[]
    for g in range(3):
        ix=groups==g
        audit.append({'group':f'G{g+1}','students':int(ix.sum()),'history_H_min':float(profiles[ix,0].min()),
                      'history_H_max':float(profiles[ix,0].max()),'history_H_median':float(np.median(profiles[ix,0]))})
    bars={'History':[profiles[groups==g].mean(0).tolist() for g in range(3)]}
    plot_curves={}
    for n in (10,50):
        exp={name:list_exposure(ranked[name][:,:n],w) for name in ranked}
        if fractional:
            if not np.allclose(own.sum(1),hist[ti].sum(1),atol=1e-8,rtol=1e-12):raise ValueError('History mass not preserved')
            for name in ranked:
                if not np.allclose(exp[name].sum(1),n,atol=1e-12,rtol=0):raise ValueError('Recommendation mass not preserved')
        # Independently aggregate via exercise exposure counts; do not count unions as exposure.
        for name in ranked:
            aggregate=np.bincount(ranked[name][:,:n].ravel(),minlength=len(q))@w
            if not np.allclose(exp[name].sum(0),aggregate,atol=1e-9,rtol=1e-12):raise ValueError('KC projection mismatch')
        qe,qr=[category_profiles(exp[name],cat) for name in ('E0','rule')]
        pe,pr=probabilities(exp['E0']),probabilities(exp['rule'])
        je,jr=js_divergence(profiles,qe),js_divergence(profiles,qr)
        recovery,jaccard=set_overlap(exp['E0'],exp['rule'])
        individual_tv=row_tv(exp['E0'],exp['rule'])
        aggregate={name:exp[name].sum(0) for name in ranked}
        row={'dataset':ds,'view':view,'N':n,'students':len(uids),'active_KCs':len(kcids),
             'history_KCGini':gini(reference),'rule_KCGini':gini(aggregate['rule']),'E0_KCGini':gini(aggregate['E0']),
             'rule_KCCoverage':float((aggregate['rule']>0).mean()),'E0_KCCoverage':float((aggregate['E0']>0).mean()),
             'rule_covered_KCs':int((aggregate['rule']>0).sum()),'E0_covered_KCs':int((aggregate['E0']>0).sum()),
             'KC_TV_to_rule_aggregate':total_variation(aggregate['E0'],aggregate['rule']),
             'KC_TV_to_rule_student_mean':float(individual_tv.mean()),
             'KC_rule_set_recovery_mean':float(recovery.mean()),'KC_set_jaccard_mean':float(jaccard.mean()),
             'rule_KCs_per_student':float((exp['rule']>0).sum(1).mean()),'E0_KCs_per_student':float((exp['E0']>0).sum(1).mean()),
             'rule_KCs_per_recommended_item':float(q[ranked['rule'][:,:n]].sum(2).mean()),
             'E0_KCs_per_recommended_item':float(q[ranked['E0'][:,:n]].sum(2).mean()),
             'E0_minus_history_H':float((qe[:,0]-profiles[:,0]).mean()),'E0_minus_rule_H':float((qe[:,0]-qr[:,0]).mean()),
             'JS_history_E0':float(je.mean()),'JS_history_rule':float(jr.mean())}
        for label,v in [('reference',part['mass']),('history',profiles.mean(0)),('E0',qe.mean(0)),('rule',qr.mean(0))]:
            row.update({label+'_'+c:float(v[j]) for j,c in enumerate('HMT')})
        summaries.append(row)
        for label,values in [('E0',qe),('Rule',qr)]:bars[f'{label}@{n}']=[values[groups==g].mean(0).tolist() for g in range(3)]
        for g in range(3):
            ix=groups==g
            r={'N':n,'group':f'G{g+1}','students':int(ix.sum())}
            for label,v in [('history',profiles),('E0',qe),('rule',qr)]:
                r.update({label+'_'+c:float(v[ix,j].mean()) for j,c in enumerate('HMT')})
            r.update({'KC_TV_to_rule_student_mean':float(individual_tv[ix].mean()),'JS_history_E0':float(je[ix].mean())})
            grouped.append(r)
        for i,u in enumerate(uids):
            r={'N':n,'uid':int(u),'group':f'G{groups[i]+1}','KC_rule_set_recovery':float(recovery[i]),
               'KC_set_jaccard':float(jaccard[i]),'KC_TV_to_rule':float(individual_tv[i]),
               'JS_history_E0':float(je[i]),'JS_history_rule':float(jr[i])}
            for label,v in [('history',profiles),('E0',qe),('rule',qr)]:
                r.update({label+'_'+c:float(v[i,j]) for j,c in enumerate('HMT')})
            students.append(r)
        exp_dist={name:counts/counts.sum() for name,counts in aggregate.items()}
        for k,kcid in enumerate(kcids):
            kcs.append({'N':n,'KC':int(kcid),'name':names[k],'historical_rank':int(np.flatnonzero(order==k)[0]+1),
                        'historical_popularity':float(reference[k]),'HMT':'HMT'[cat[k]],
                        'reference_share':float(reference[k]/reference.sum()),
                        'rule_exposure':float(aggregate['rule'][k]),'E0_exposure':float(aggregate['E0'][k]),
                        'rule_share':float(exp_dist['rule'][k]),'E0_share':float(exp_dist['E0'][k]),
                        'E0_minus_rule_share':float(exp_dist['E0'][k]-exp_dist['rule'][k])})
        cdfs={'Reference history':cumulative_curve(reference,order),'Test history':cumulative_curve(own.sum(0),order),
              'E0':cumulative_curve(aggregate['E0'],order),'Rule':cumulative_curve(aggregate['rule'],order)}
        for label,values in cdfs.items():
            counts=reference if label=='Reference history' else own.sum(0) if label=='Test history' else aggregate[label if label=='E0' else 'rule']
            expected=category_profiles(counts[None],cat)[0]
            if not np.allclose(values[part['cuts']],[expected[0],expected[:2].sum()],atol=1e-10,rtol=0):raise ValueError('CDF/HMT mismatch')
        plot_curves[str(n)]={label:v.tolist() for label,v in cdfs.items()}
        for i in range(len(kcids)+1):
            curves.append({'N':n,'rank':i,'KC':int(kcids[order[i-1]]) if i else '',**{label:float(v[i]) for label,v in cdfs.items()}})
    for filename,rows in [('summary.csv',summaries),('per_student.csv',students),('per_KC.csv',kcs),
                          ('group_summary.csv',grouped),('group_audit.csv',audit),('boundary_ties.csv',ties),('curves.csv',curves)]:
        write_csv(folder/filename,rows)
    d={'dataset':ds,'view':view,'partition':part,'summaries':summaries,'group_summary':grouped,'group_audit':audit,
       'boundary_ties':ties,'curves':plot_curves,'bars':bars,'per_KC':kcs,'KC_ids':kcids,'KC_names':names,
       'Q_KCs_per_item_min':int(q.sum(1).min()),'Q_KCs_per_item_max':int(q.sum(1).max()),
       'Q_KCs_per_item_mean':float(q.sum(1).mean())}
    write_json(folder/'plot_data.json',serial(d))
    return summaries


def event_history(raw,q,kcids):
    """Audit actual step tags; fall back to Q only when a row has no concepts."""
    with (raw/'student_split.csv').open(encoding='utf-8-sig',newline='') as f:
        users=sorted(int(r['entity_id'][3:]) for r in csv.DictReader(f))
    lookup={u:i for i,u in enumerate(users)}
    concept_lookup={int(k):i for i,k in enumerate(kcids)}
    counts=np.zeros((len(users),len(kcids)))
    qsets=[set(np.flatnonzero(row).tolist()) for row in q]
    cache={};rows=missing=differ=0
    forrows=(raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='')
    with forrows as f:
        for r in csv.DictReader(f):
            u,e=int(r['entity_id'][3:]),int(r['question'])
            text=r['concepts'].strip();rows+=1
            if text:
                if text not in cache:
                    original=set(map(int,text.split('_')))
                    cache[text]=set(concept_lookup[k] for k in original)
                ks=cache[text]
                if not ks.issubset(qsets[e]):raise ValueError('Event concepts outside exercise Q')
                differ+=ks!=qsets[e]
            else:
                ks=qsets[e];missing+=1
            k=np.array(sorted(ks),dtype=int)
            counts[lookup[u],k]+=1/len(k)
    if not np.isclose(counts.sum(),rows,atol=1e-7,rtol=1e-12):raise ValueError('Event KC mass not preserved')
    return counts,{'history_rows':rows,'empty_event_concepts_Q_fallback_rows':missing,
                   'nonempty_event_concepts_different_from_Q_rows':int(differ),
                   'definition':'Use actual row concepts; missing concepts fall back to exercise Q; split one unit across row concepts'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('run','report'),default='run')
    args=p.parse_args()
    parent=ROOT/'runs/探索性实验'/DEFAULT_RUN
    out=parent/'知识点分析'
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=='run':
        # Verify all parent results first. The original report and its receipt remain untouched.
        before=read_json(parent/'complete.json')['outputs']
        for rel,value in before.items():
            if sha256(parent/rel)!=value:raise ValueError('Parent result changed: '+rel)
        sources={}
        for f in (Path(__file__),ROOT/'kc_popularity_audit.py',ROOT/'paper_popularity.py',
                  ROOT/'scripts/analyze_e0_paper_fig1.py',ROOT/'debias/metrics.py',ROOT/'scripts/run_final_dropzero_three_seeds.py'):
            sources[f.relative_to(ROOT).as_posix()]=sha256(f)
        allrows=[];source_audits=[]
        for ds in DATASETS:
            print(ds+': frozen E0 -> KC exposure',flush=True)
            h,ti,train,uids,ranked,audit=read_dataset(ds,sources)
            cfg=dataset_config(ds)
            q=np.loadtxt(cfg.graph/'Q.txt',delimiter=',')
            valid=q.sum(0)>0
            kcids=np.flatnonzero(valid)
            q=q[:,valid]
            raw=cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
            meta=raw/'concept_metadata.json'
            sources[meta.relative_to(ROOT).as_posix()]=sha256(meta)
            mapping={int(r['concept_index']):r.get('name',r['entity_id']) for r in read_json(meta)['concepts']}
            if not set(kcids).issubset(mapping):raise ValueError('KC metadata incomplete')
            names=[mapping[int(k)] for k in kcids]
            event_counts,event_audit=event_history(raw,q,kcids)
            source_audits.append({'dataset':ds,**event_audit})
            for view in VIEWS:
                print('  '+view,flush=True)
                allrows.extend(analyze(ds,view,h,ti,train,uids,ranked,q,names,kcids,out,event_counts))
            official=ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/eval/metrics.json'
            sources[official.relative_to(ROOT).as_posix()]=sha256(official)
            metrics=read_json(official)['top_n']
            for row in [r for r in allrows if r['dataset']==ds and r['view']=='all_attempts']:
                for key in ('KCGini','KCCoverage'):
                    if abs(row['E0_'+key]-metrics[str(row['N'])][key])>1e-10:raise ValueError('Official E0 KC metric regression failed')
        for rel,value in sources.items():
            if sha256(ROOT/rel)!=value:raise ValueError('Source changed during KC analysis')
        for rel,value in before.items():
            if sha256(parent/rel)!=value:raise ValueError('Parent modified by KC analysis')
        write_csv(out/'summary_all_views.csv',allrows)
        write_json(out/'historical_concept_source_audit.json',{'datasets':source_audits})
        write_json(out/'source_manifest.json',{'files':sources})
        write_json(out/'config.json',{'datasets':DATASETS,'views':VIEWS,'N':[10,50],
            'primary':'Each exercise contributes one unit equally split over associated KCs',
            'unique_sensitivity':'Deduplicate student-exercise pairs BEFORE projecting to KCs',
            'full_association_sensitivity':'Each linked KC gets one unit; macro and pooled may differ',
            'event_concept_sensitivity':'Actual row concepts with Q fallback for missing tags; recommendations still use exercise Q',
            'HMT':'20/60/20 cumulative KC historical mass; whole ties',
            'parent_complete_sha256':sha256(parent/'complete.json'),'parent_report_sha256':sha256(parent/'实验结果.html')})
        files=list(out.rglob('*.csv'))+list(out.rglob('plot_data.json'))+[out/'source_manifest.json',out/'config.json',out/'historical_concept_source_audit.json']
        write_json(out/'data_complete.json',{'outputs':{f.relative_to(out).as_posix():sha256(f) for f in files}})
    for rel,value in read_json(out/'data_complete.json')['outputs'].items():
        if sha256(out/rel)!=value:raise ValueError('Saved KC statistics changed')
    from kc_popularity_report import render
    render(out)
    from scripts.validate_e0_kc_popularity import validate
    validate(out)
    print('KC report: '+str(out/'知识点分析.html'),flush=True)


if __name__=='__main__':main()
