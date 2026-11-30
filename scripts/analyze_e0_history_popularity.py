"""Top10/50 E0 popularity, counting ALL students' historical attempts.

Every interactions_all.csv row counts once, including repeated attempts by the
same student. Train+test history is used only for this offline diagnostic.
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import DATASETS, read_json, sha256, write_json
from scripts.analyze_e0_demand_alignment import write_csv
from scripts.run_final_dropzero_three_seeds import dataset_config

PRIOR = ROOT/'runs/探索性实验/e0_joint_rule_fidelity_seed2024_20261128'
OUT = ROOT/'runs/探索性实验/e0_all_student_attempt_popularity_seed2024_20261128'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, people, item_rows, sources, audits = [], [], [], {}, []
    def track(path):
        rel = Path(path).relative_to(ROOT).as_posix()
        sources[rel] = sha256(path)
        return sources[rel]
    receipt = read_json(PRIOR/'complete.json')
    track(PRIOR/'complete.json')
    prior_sources = read_json(PRIOR/'source_manifest.json')['files']
    for ds in DATASETS:
        cfg = dataset_config(ds)
        raw = cfg.data_root/ds/('raw_compact' if ds=='XES3G5M-sub-small' else 'raw')
        qpath, ipath, spath = cfg.graph/'Q.txt', raw/'interactions_all.csv', raw/'student_split.csv'
        q = np.loadtxt(qpath, delimiter=',')
        for path in (qpath, ipath, spath):
            if track(path) != prior_sources[path.relative_to(ROOT).as_posix()]:
                raise ValueError('Input differs from the verified rule-fidelity report: '+str(path))
        with spath.open(encoding='utf-8-sig', newline='') as stream:
            split = {int(r['entity_id'][3:]):r['split'].lower() for r in csv.DictReader(stream)}
        test_users = sorted(u for u,s in split.items() if s=='test')
        counts = {'all':np.zeros(len(q),dtype=np.int64), 'train':np.zeros(len(q),dtype=np.int64),
                  'test':np.zeros(len(q),dtype=np.int64)}
        unique_users = [set() for _ in q]
        rows = 0
        with ipath.open(encoding='utf-8-sig', newline='') as stream:
            for r in csv.DictReader(stream):
                u,e = int(r['entity_id'][3:]), int(r['question'])
                if u not in split or not 0<=e<len(q) or split[u]!=r['split'].lower():
                    raise ValueError('History ID or cohort mismatch')
                counts['all'][e] += 1
                counts[split[u]][e] += 1
                unique_users[e].add(u)
                rows += 1
        if not np.array_equal(counts['all'],counts['train']+counts['test']) or counts['all'].sum()!=rows:
            raise ValueError('Attempt counts do not reconcile')
        pop = counts['all']
        # Midrank percentiles have mean 0.5 over the full catalog, including ties.
        percentile = (rankdata(pop, method='average')-.5)/len(q)
        boundary = np.sort(pop)[::-1][max(0,int(np.ceil(.2*len(q)))-1)]
        head = (pop>=boundary)&(pop>0)
        ppath = PRIOR/ds/'recommendation_points_top50.csv'
        if track(ppath) != receipt['outputs'][ppath.relative_to(PRIOR).as_posix()]:
            raise ValueError('Recommendation list archive changed')
        lists = defaultdict(list)
        with ppath.open(encoding='utf-8-sig', newline='') as stream:
            for r in csv.DictReader(stream):
                lists[int(r['uid']),r['source']].append((int(r['source_rank']),int(r['exercise'])))
        ranked = {}
        for name in ('rule','E0'):
            if {u for u,s in lists if s==name}!=set(test_users):
                raise ValueError('Recommendation test population differs')
            a = []
            for u in test_users:
                v = sorted(lists[u,name])
                if [r for r,e in v]!=list(range(1,51)) or len({e for r,e in v})!=50:
                    raise ValueError('Invalid Top50 list')
                a.append([e for r,e in v])
            ranked[name] = np.asarray(a, int)
        score_path = ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/uid_ex_scores.json'
        if track(score_path)!=prior_sources[score_path.relative_to(ROOT).as_posix()]:
            raise ValueError('Original E0 score hash differs')
        by_uid = {int(str(r['uid']).removeprefix('uid')):r['scores'] for r in read_json(score_path)}
        if set(by_uid)!=set(test_users):raise ValueError('E0 score population differs')
        original = np.asarray([by_uid[u] for u in test_users])
        if not np.array_equal(np.argsort(-original,axis=1,kind='stable')[:,:50],ranked['E0']):
            raise ValueError('E0 score ranking differs from cached lists')
        catalog_mean = float(pop.mean())
        active_mean = float(pop[pop>0].mean())
        for n in (10,50):
            measures = {}
            exposures = {}
            for name in ('rule','E0'):
                selected = ranked[name][:,:n]
                exposures[name] = np.bincount(selected.ravel(),minlength=len(q))
                selected_pop = pop[selected]
                measures[name] = {'ARP':float(selected_pop.mean()), 'median_slot_popularity':float(np.median(selected_pop)),
                                  'mean_popularity_percentile':float(percentile[selected].mean()),
                                  'head_share':float(head[selected].mean())}
                assert abs(np.dot(exposures[name],pop)/selected.size-measures[name]['ARP'])<1e-10
                for i,u in enumerate(test_users):
                    people.append({'dataset':ds,'N':n,'source':name,'uid':u,
                                   'mean_item_attempts':float(selected_pop[i].mean()),
                                   'head_share':float(head[selected[i]].mean()),
                                   'mean_popularity_percentile':float(percentile[selected[i]].mean())})
            delta = pop[ranked['E0'][:,:n]].mean(1)-pop[ranked['rule'][:,:n]].mean(1)
            summaries.append({'dataset':ds,'N':n,'test_students':len(test_users),'candidate_items':len(q),
                'all_history_attempts':rows,'catalog_mean_attempts':catalog_mean,'active_catalog_mean_attempts':active_mean,
                'zero_history_items':int((pop==0).sum()),'head_items':int(head.sum()),'head_catalog_share':float(head.mean()),
                'head_attempt_threshold':int(boundary),'rule_ARP':measures['rule']['ARP'],'E0_ARP':measures['E0']['ARP'],
                'E0_vs_catalog_ratio':measures['E0']['ARP']/catalog_mean,
                'E0_vs_rule_ratio':measures['E0']['ARP']/measures['rule']['ARP'] if measures['rule']['ARP'] else None,
                'E0_minus_rule_ARP':float(delta.mean()),'students_E0_more_popular_than_rule':float((delta>1e-12).mean()),
                'rule_head_share':measures['rule']['head_share'],'E0_head_share':measures['E0']['head_share'],
                'rule_mean_popularity_percentile':measures['rule']['mean_popularity_percentile'],
                'E0_mean_popularity_percentile':measures['E0']['mean_popularity_percentile']})
            for e in range(len(q)):
                item_rows.append({'dataset':ds,'N':n,'exercise':e,'all_student_attempts':int(pop[e]),
                                  'train_student_attempts':int(counts['train'][e]),'test_student_attempts':int(counts['test'][e]),
                                  'all_student_unique_users':len(unique_users[e]),
                                  'popularity_midrank_percentile':float(percentile[e]),'is_head':bool(head[e]),
                                  'rule_exposure':int(exposures['rule'][e]),'E0_exposure':int(exposures['E0'][e])})
        audits.append({'dataset':ds,'history_rows':rows,'sum_attempts':int(pop.sum()),
                       'split_reconciliation':True,'repeat_attempts_beyond_unique_student_item':int(rows-sum(map(len,unique_users))),
                       'test_students':len(test_users),'ranking_matches_original_scores':True})
    write_csv(OUT/'summary.csv',summaries)
    write_csv(OUT/'per_student.csv',people)
    write_csv(OUT/'per_item_popularity_and_exposure.csv',item_rows)
    for rel,h in sources.items():
        if sha256(ROOT/rel)!=h:raise ValueError('Input changed while analyzing: '+rel)
    sources[Path(__file__).relative_to(ROOT).as_posix()] = sha256(__file__)
    write_json(OUT/'source_manifest.json',{'files':sources,'audits':audits,
        'popularity':'All rows of the current processed interactions_all.csv, train+test, per exercise; repeated attempts count repeatedly.',
        'ARP':'Mean historical attempt count of each recommended slot, macro averaged over the same students at a fixed N.',
        'head':'Top ceil(20% of full catalog) by all-student attempt count, including positive-frequency boundary ties; report actual group size.',
        'reference':'Original joint mastery/forgetting rule at targets (0.8,0.8), same students, catalog and N.',
        'purpose':'Offline descriptive analysis only; test histories are not used for fitting or tuning.',
        'training':False,'recommender_forward':False})
    write_json(OUT/'results.json',{'summary':summaries})
    for r in summaries:
        print({k:r[k] for k in ('dataset','N','catalog_mean_attempts','rule_ARP','E0_ARP','E0_vs_rule_ratio','head_catalog_share','rule_head_share','E0_head_share')})
    print('Output:',OUT)


if __name__=='__main__':main()
