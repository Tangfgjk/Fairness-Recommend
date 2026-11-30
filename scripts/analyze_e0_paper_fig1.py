"""Frozen E0 popularity diagnostics inspired by UMAP 2021 Figure 1.

No checkpoint loading, training, or inference. --stage report only redraws.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import DATASETS, digest, read_json, sha256, write_json
from paper_popularity import (LABELS, category_profiles, cumulative_curve,
                              hmt_partition, js_divergence,
                              recommendation_profiles, student_groups)
from scripts.run_final_dropzero_three_seeds import dataset_config

DEFAULT_RUN = 'e0_paper_fig1_popularity_seed2024_20261128'
PRIOR = ROOT/'runs/探索性实验/e0_joint_rule_fidelity_seed2024_20261128'
VIEWS = ('all_attempts', 'train_attempts', 'all_unique_users')


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: serial(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [serial(v) for v in value]
    return value


def read_dataset(ds, sources):
    cfg = dataset_config(ds)
    raw = cfg.data_root/ds/('raw_compact' if ds=='XES3G5M-sub-small' else 'raw')
    prior_sources = read_json(PRIOR/'source_manifest.json')['files']
    receipt = read_json(PRIOR/'complete.json')['outputs']
    def track(p, expected=None):
        rel = p.relative_to(ROOT).as_posix()
        actual = sha256(p)
        sources[rel] = actual
        if expected is not None and expected != actual:
            raise ValueError('Source differs from verified rule-fidelity archive: '+rel)
    paths = [raw/'student_split.csv',raw/'interactions_all.csv',cfg.graph/'Q.txt',
             cfg.graph/'stu2ex_recommend_full_precision.json',
             ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/uid_ex_scores.json']
    for p in paths: track(p, prior_sources[p.relative_to(ROOT).as_posix()])
    with paths[0].open(encoding='utf-8-sig', newline='') as f:
        split = {int(r['entity_id'][3:]):r['split'].lower() for r in csv.DictReader(f)}
    if set(split.values()) != {'train','test'}: raise ValueError('Unexpected split')
    all_uids = sorted(split)
    lookup = {u:i for i,u in enumerate(all_uids)}
    q = np.loadtxt(paths[2], delimiter=',')
    history = np.zeros((len(split),len(q)),dtype=np.int64)
    rows = 0
    with paths[1].open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            u,e=int(r['entity_id'][3:]),int(r['question'])
            if u not in split or not 0<=e<len(q) or split[u]!=r['split'].lower() or r['response'] not in ('0','1'):
                raise ValueError('History ID, response or split mismatch')
            history[lookup[u],e] += 1
            rows += 1
    test = np.array([u for u in all_uids if split[u]=='test'])
    ti = np.array([lookup[u] for u in test])
    train_mask = np.array([split[u]=='train' for u in all_uids])
    if history.sum()!=rows or (history[ti].sum(1)==0).any(): raise ValueError('Invalid history counts')
    score_records = read_json(paths[4])
    if len(score_records)!=len(test): raise ValueError('E0 duplicate/missing student')
    by_uid = {int(str(r['uid']).removeprefix('uid')):r['scores'] for r in score_records}
    if set(by_uid)!=set(test.tolist()): raise ValueError('E0 test cohort differs')
    scores = np.asarray([by_uid[u] for u in test],float)
    distance = np.asarray(read_json(paths[3]),float)[test]
    if scores.shape!=(len(test),len(q)) or distance.shape!=scores.shape or not np.isfinite(scores).all() or not np.isfinite(distance).all():
        raise ValueError('Invalid full catalog scores/distance')
    ranked = {'E0':np.argsort(-scores,axis=1,kind='stable')[:,:50],
              'rule':np.argsort(distance,axis=1,kind='stable')[:,:50]}
    ppath = PRIOR/ds/'recommendation_points_top50.csv'
    track(ppath, receipt[ppath.relative_to(PRIOR).as_posix()])
    cache = defaultdict(list)
    with ppath.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            cache[int(r['uid']),r['source']].append((int(r['source_rank']),int(r['exercise'])))
    if set(cache)!={(int(u),name) for u in test for name in ranked}: raise ValueError('Cached recommendation cohort differs')
    for name in ranked:
        for i,u in enumerate(test):
            pairs = sorted(cache[int(u),name])
            if [r for r,e in pairs]!=list(range(1,51)) or not np.array_equal([e for r,e in pairs],ranked[name][i]):
                raise ValueError('Frozen recommendation ranking mismatch')
    provenance = paths[4].with_name('score_provenance.json')
    track(provenance)
    if read_json(provenance)['score_sha256']!=sha256(paths[4]): raise ValueError('E0 score provenance mismatch')
    return history, ti, train_mask, test, ranked, {'dataset':ds,'all_students':len(split),
        'train_students':int(train_mask.sum()),'test_students':len(test),'candidate_items':len(q),
        'history_rows':rows,'unique_student_item_pairs':int((history>0).sum()),
        'repeat_rows_beyond_unique_pairs':int(rows-(history>0).sum()),
        'min_test_history_rows':int(history[ti].sum(1).min()),'max_test_history_rows':int(history[ti].sum(1).max()),
        'E0_and_rule_Top50_match_verified_archive':True,
        'E0_checkpoint_sha256_from_provenance':read_json(provenance)['checkpoint_sha256']}


def analyze_view(ds, view, h, ti, train_mask, uids, ranked, out):
    hist = (h>0).astype(np.int64) if view=='all_unique_users' else h
    pop = hist[train_mask].sum(0) if view=='train_attempts' else hist.sum(0)
    test_hist = hist[ti]
    part = hmt_partition(pop)
    cat,order = part['category'],part['order']
    profile = category_profiles(test_hist,cat)
    groups,ties = student_groups(profile,uids)
    folder = out/view/ds
    folder.mkdir(parents=True,exist_ok=True)
    lengths = test_hist.sum(1)
    users = [{'uid':int(u),'group':f'G{groups[i]+1}','history_units':int(lengths[i]),
              **{f'history_{c}':float(profile[i,j]) for j,c in enumerate(LABELS)}} for i,u in enumerate(uids)]
    write_csv(folder/'user_groups.csv',users)
    write_csv(folder/'boundary_ties.csv',ties)
    group_audit = []
    for g in range(3):
        ix=groups==g
        group_audit.append({'group':f'G{g+1}','students':int(ix.sum()),'H_share_min':float(profile[ix,0].min()),
            'H_share_max':float(profile[ix,0].max()),'H_share_median':float(np.median(profile[ix,0])),
            'history_units_min':int(lengths[ix].min()),'history_units_max':int(lengths[ix].max()),
            'history_units_median':float(np.median(lengths[ix]))})
    write_csv(folder/'group_audit.csv',group_audit)
    ranks = np.argsort(order)+1
    write_csv(folder/'item_groups.csv',[{'exercise':e,'historical_rank':int(ranks[e]),'popularity':int(pop[e]),
        'category':LABELS[cat[e]],'reference_history_count':int(pop[e]),'test_history_count':int(test_hist[:,e].sum())}
        for e in range(len(pop))])
    summaries, people, grouped, curve_rows = [],[],[],[]
    pooled_test = test_hist.sum(0)
    curves, bars = {}, {'History':[profile[groups==g].mean(0).tolist() for g in range(3)]}
    for n in (10,50):
        qe,qr = [recommendation_profiles(ranked[name][:,:n],cat) for name in ('E0','rule')]
        je,jr,jre = js_divergence(profile,qe),js_divergence(profile,qr),js_divergence(qr,qe)
        exps = {name:np.bincount(ranked[name][:,:n].ravel(),minlength=len(pop)) for name in ranked}
        cs = {'Reference history':cumulative_curve(pop,order),'Test history':cumulative_curve(pooled_test,order),
              'E0':cumulative_curve(exps['E0'],order),'Rule':cumulative_curve(exps['rule'],order)}
        for label, cdf in cs.items():
            direct = (part['history_mass'] if label=='Reference history' else
                      category_profiles(pooled_test[None],cat)[0] if label=='Test history' else
                      qe.mean(0) if label=='E0' else qr.mean(0))
            if not np.allclose(cdf[part['cuts']], [direct[0],direct[:2].sum()],atol=1e-12,rtol=0):
                raise ValueError('CDF boundaries do not reconcile with category shares')
        curves[str(n)] = {k:v.tolist() for k,v in cs.items()}
        for rank in range(len(pop)+1):
            curve_rows.append({'N':n,'rank':rank,'exercise':int(order[rank-1]) if rank else '',
                               **{k:float(v[rank]) for k,v in cs.items()}})
        group_js=[]
        for g in range(3):
            ix=groups==g
            row={'dataset':ds,'view':view,'N':n,'group':f'G{g+1}','students':int(ix.sum())}
            for name,values in [('history',profile),('E0',qe),('rule',qr)]:
                row.update({f'{name}_{c}':float(values[ix,j].mean()) for j,c in enumerate(LABELS)})
            row.update({'E0_minus_history_H':float((qe[ix,0]-profile[ix,0]).mean()),
                        'E0_minus_rule_H':float((qe[ix,0]-qr[ix,0]).mean()),
                        'JS_history_E0':float(je[ix].mean()),'JS_history_rule':float(jr[ix].mean()),
                        'JS_rule_E0':float(jre[ix].mean())})
            grouped.append(row)
            group_js.append(je[ix].mean())
        for name,values in [('E0',qe),('Rule',qr)]:
            bars[f'{name}@{n}'] = [values[groups==g].mean(0).tolist() for g in range(3)]
        for i,u in enumerate(uids):
            row={'dataset':ds,'view':view,'N':n,'uid':int(u),'group':f'G{groups[i]+1}','history_units':int(lengths[i])}
            for name,values in [('history',profile),('E0',qe),('rule',qr)]:
                row.update({f'{name}_{c}':float(values[i,j]) for j,c in enumerate(LABELS)})
            row.update({'E0_minus_history_H':float(qe[i,0]-profile[i,0]),'E0_minus_rule_H':float(qe[i,0]-qr[i,0]),
                        'JS_history_E0':float(je[i]),'JS_history_rule':float(jr[i]),'JS_rule_E0':float(jre[i])})
            people.append(row)
        row={'dataset':ds,'view':view,'N':n,'test_students':len(uids),'candidate_items':len(pop),
             'E0_minus_history_H':float((qe[:,0]-profile[:,0]).mean()),'E0_minus_rule_H':float((qe[:,0]-qr[:,0]).mean()),
             'JS_history_E0_student_macro':float(je.mean()),'JS_history_E0_group_macro':float(np.mean(group_js)),
             'JS_history_rule_student_macro':float(jr.mean()),'JS_rule_E0_student_macro':float(jre.mean())}
        for name,values in [('history_macro',profile.mean(0)),('history_pooled',category_profiles(pooled_test[None],cat)[0]),
                            ('reference',part['history_mass']),('E0',qe.mean(0)),('rule',qr.mean(0))]:
            row.update({f'{name}_{c}':float(values[j]) for j,c in enumerate(LABELS)})
        for name in ranked:
            row[name+'_ARP']=float(pop[ranked[name][:,:n]].mean())
            row[name+'_zero_history_share']=float((pop[ranked[name][:,:n]]==0).mean())
        summaries.append(row)
    write_csv(folder/'per_student.csv',people)
    write_csv(folder/'group_summary.csv',grouped)
    write_csv(folder/'summary.csv',summaries)
    write_csv(folder/'curves.csv',curve_rows)
    plot={'dataset':ds,'view':view,'partition':part,'group_audit':group_audit,'boundary_ties':ties,
          'curves':curves,'bars':bars,'summaries':summaries,'group_summary':grouped,
          'history_mass':int(pop.sum()),'zero_history_items':int((pop==0).sum())}
    write_json(folder/'plot_data.json',serial(plot))
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default=DEFAULT_RUN)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--stage',choices=('run','report'),default='run')
    args=p.parse_args()
    if Path(args.run_id).name!=args.run_id: raise ValueError('run-id must be a folder name')
    out=ROOT/'runs/探索性实验'/args.run_id
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=='run':
        sources={}
        for path in (Path(__file__),ROOT/'paper_popularity.py',PRIOR/'source_manifest.json',PRIOR/'complete.json'):
            sources[path.relative_to(ROOT).as_posix()]=sha256(path)
        config={'version':1,'datasets':args.datasets,'views':VIEWS,'N':[10,50],
                'head':'cumulative historical mass20%, head+middle80%; whole frequency ties',
                'grouping':'test profile H descending, uid tie-break, three equal-sized groups',
                'JS':'base2 divergence, per-student then averaged','seed':2024}
        if (out/'config.json').exists() and read_json(out/'config.json')!=serial(config):
            raise ValueError('Different analysis configuration: use another run-id')
        write_json(out/'config.json',serial(config))
        summaries,audits=[],[]
        for ds in args.datasets:
            print(ds+': verify frozen scores, history and Rule rankings',flush=True)
            h,ti,train,uids,ranked,audit=read_dataset(ds,sources)
            audits.append(audit)
            for view in VIEWS:
                print('  '+view,flush=True)
                summaries.extend(analyze_view(ds,view,h,ti,train,uids,ranked,out))
        # Independent regression against the prior six ARP results (different head definition).
        arp_path=ROOT/'runs/探索性实验/e0_all_student_attempt_popularity_seed2024_20261128/summary.csv'
        sources[arp_path.relative_to(ROOT).as_posix()]=sha256(arp_path)
        with arp_path.open(encoding='utf-8-sig',newline='') as f:
            prior={(r['dataset'],int(r['N'])):r for r in csv.DictReader(f)}
        for r in summaries:
            if r['view']=='all_attempts':
                for name in ('E0','rule'):
                    if abs(r[name+'_ARP']-float(prior[r['dataset'],r['N']][name+'_ARP']))>1e-9:
                        raise ValueError('Independent ARP regression failed')
        for rel,value in sources.items():
            if sha256(ROOT/rel)!=value: raise ValueError('Source changed during analysis: '+rel)
        write_csv(out/'summary_all_views.csv',summaries)
        write_json(out/'source_manifest.json',{'files':sources})
        write_json(out/'verification.json',{'datasets':audits,'all_source_hashes_unchanged':True,
            'independent_ARP_regression':True,'CDF_category_reconciliation':True,'training_or_inference':False})
        datafiles=[out/'config.json',out/'source_manifest.json',out/'verification.json',out/'summary_all_views.csv']
        for view in VIEWS:
            for ds in args.datasets:
                datafiles.extend((out/view/ds).glob('*.csv'))
                datafiles.append(out/view/ds/'plot_data.json')
        write_json(out/'data_complete.json',{'outputs':{f.relative_to(out).as_posix():sha256(f) for f in datafiles}})
    receipt=read_json(out/'data_complete.json')
    for rel,value in receipt['outputs'].items():
        if sha256(out/rel)!=value: raise ValueError('Saved analysis changed: '+rel)
    from paper_popularity_report import render_report
    render_report(out)
    print('Report: '+str(out/'实验结果.html'),flush=True)


if __name__=='__main__':main()
