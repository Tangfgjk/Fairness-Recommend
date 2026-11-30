"""Historical mastery distributions, weighting every original response record.

Uses the fixed saved cognitive snapshot, NOT states at the time of each response.
"""
import csv
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,read_json,write_json,sha256
from kc_popularity_audit import projection
from mastery_distribution import distribution,EDGES
from scripts.analyze_e0_paper_fig1 import write_csv,PRIOR
from scripts.run_final_dropzero_three_seeds import dataset_config

RUN_ID='history_record_kc_mastery_seed2024_20261130'


def main():
    out=ROOT/'runs/探索性实验'/RUN_ID;out.mkdir(parents=True,exist_ok=True)
    sources={};summaries=[];bins=[];audits=[];students=[]
    expected=read_json(PRIOR/'source_manifest.json')['files']
    for p in (Path(__file__),ROOT/'mastery_distribution.py',ROOT/'kc_popularity_audit.py',ROOT/'scripts/run_final_dropzero_three_seeds.py'):
        sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    for ds in DATASETS:
        print(ds+': count every original history record',flush=True)
        cfg=dataset_config(ds);raw=cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
        qpath=cfg.graph/'Q.txt';mpath=cfg.data_root/ds/'front_features/stu2know_mastery.json'
        for p in (raw/'student_split.csv',raw/'interactions_all.csv',qpath,mpath):
            rel=p.relative_to(ROOT).as_posix();sources[rel]=sha256(p)
            if sources[rel]!=expected[rel]:raise ValueError('History/mastery differs from verified E0 data')
        q=np.loadtxt(qpath,delimiter=',');w=projection(q)
        mastery=np.asarray(read_json(mpath),float)
        if mastery.ndim!=2 or mastery.shape[1]!=q.shape[1] or not np.isfinite(mastery).all() or (mastery<0).any() or (mastery>1).any():raise ValueError('Invalid mastery snapshot')
        with (raw/'student_split.csv').open(encoding='utf-8-sig',newline='') as f:
            split={int(r['entity_id'][3:]):r['split'].lower() for r in csv.DictReader(f)}
        if set(split)!=set(range(len(mastery))) or set(split.values())!={'train','test'}:raise ValueError('UID mapping differs')
        history=np.zeros((len(mastery),len(q)),dtype=np.int64)
        events=np.zeros_like(mastery)
        qsets=[set(np.flatnonzero(row)) for row in q];cache={};rowcounts={'train':0,'test':0};empty=different=0
        with (raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                u,e=int(r['entity_id'][3:]),int(r['question'])
                if u not in split or not 0<=e<len(q) or split[u]!=r['split'].lower() or r['response'] not in ('0','1'):raise ValueError('Bad history mapping')
                # Repeated rows increment the count each time. No unique(), drop_duplicates(), or filtering.
                history[u,e]+=1;rowcounts[split[u]]+=1
                text=r['concepts'].strip()
                if text:
                    if text not in cache:cache[text]=sorted(set(map(int,text.split('_'))))
                    ks=cache[text]
                    if not set(ks).issubset(qsets[e]):raise ValueError('Event concepts outside Q')
                    different+=set(ks)!=qsets[e]
                else:ks=sorted(qsets[e]);empty+=1
                events[u,ks]+=1/len(ks)
        totals=history.sum(1)
        if (totals==0).any() or history.sum()!=sum(rowcounts.values()) or not np.allclose(events.sum(1),totals,atol=1e-7,rtol=1e-12):raise ValueError('Record counts lost')
        # Matrix multiplication is a count-weighted aggregation, preserving all repeated records.
        fractional=history@w
        full_associations=history@q
        product=np.column_stack([np.prod(mastery[:,row>0],axis=1) for row in q])
        for cohort in ('all','train','test'):
            ids=np.array([u for u in split if cohort=='all' or split[u]==cohort],int)
            record_total=int(totals[ids].sum())
            modes=[('KC_fractional',mastery[ids],fractional[ids]),
                   ('KC_full_associations',mastery[ids],full_associations[ids]),
                   ('KC_actual_event_tags',mastery[ids],events[ids]),
                   ('exercise_product',product[ids],history[ids])]
            if cohort=='test':modes.append(('KC_test_student_macro',mastery[ids],fractional[ids]/totals[ids,None]))
            for mode,x,mass in modes:
                stat,shares,counts=distribution(x,mass)
                stat['positive_support_cells']=stat.pop('associations')
                if mode not in ('KC_full_associations','KC_test_student_macro') and abs(stat['total_weight']-record_total)>1e-6:raise ValueError('Record-weighted KC mass lost')
                summaries.append({'dataset':ds,'cohort':cohort,'mode':mode,'students':len(ids),'original_record_count':record_total,**stat})
                for b in range(10):
                    label=f'[{EDGES[b]:.1f}, {EDGES[b+1]:.1f}'+(']' if b==9 else ')')
                    bins.append({'dataset':ds,'cohort':cohort,'mode':mode,'bin':label,'lower':float(EDGES[b]),'upper':float(EDGES[b+1]),
                                 'weighted_count':float(counts[b]),'share':float(shares[b])})
                    direct=(x>=EDGES[b])&((x<=EDGES[b+1]) if b==9 else (x<EDGES[b+1]))
                    if abs(mass[direct].sum()-counts[b])>1e-6:raise ValueError('Independent bin reconciliation failed')
        for u in split:
            stat,_,_=distribution(mastery[u],fractional[u])
            students.append({'dataset':ds,'uid':u,'split':split[u],'history_records':int(totals[u]),
                'unique_exercises':int((history[u]>0).sum()),'KC_mastery_mean_record_weighted':stat['mean'],
                'below_0p8_share':stat['below_0p8_share'],'within_0p75_0p85_share':stat['within_0p75_0p85_share']})
        audits.append({'dataset':ds,'all_records':int(history.sum()),'train_records':rowcounts['train'],'test_records':rowcounts['test'],
            'all_students':len(split),'unique_student_exercise_pairs':int((history>0).sum()),
            'repeated_records_beyond_unique_pairs':int(history.sum()-(history>0).sum()),
            'missing_event_concepts_Q_fallback_records':empty,'event_concepts_differ_from_whole_exercise_Q_records':int(different),
            'repeated_records_retained':True,'all_record_counts_and_bin_masses_reconciled':True})
    for rel,value in sources.items():
        if sha256(ROOT/rel)!=value:raise ValueError('Source changed during history audit')
    write_csv(out/'summary.csv',summaries);write_csv(out/'mastery_bins.csv',bins)
    write_csv(out/'per_student_record_weighted_summary.csv',students)
    write_json(out/'verification.json',{'datasets':audits,'original_sources_unchanged':True,'training':False,'inference':False})
    write_json(out/'source_manifest.json',{'files':sources})
    write_json(out/'config.json',{'datasets':DATASETS,'cohorts':['all','train','test'],
        'primary':'all original attempt rows, correct and wrong and repeated retained; project each exercise to Q KCs with 1/k weight',
        'mastery':'same saved full-precision post-history cognitive snapshot as E0 analysis, NOT historical per-step mastery',
        'record_weighting':'sum per-row contributions; long-history students contribute more in the primary analysis',
        'supplements':['raw event concepts with Q fallback','full KC associations','exercise mastery product',
                       'test-student macro averaging for cohort-matched E0 comparison'],
        'bins':EDGES.tolist(),'intervals':'left closed, right open except final bin includes1'})
    from history_mastery_report import render
    render(out)
    print('Saved: '+str(out),flush=True)


if __name__=='__main__':main()
