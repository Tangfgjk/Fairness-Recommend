"""Compare frozen original baselines and current models against the same rule.

Reads scores only: no training, checkpoints, or neural inference. Historical
archives stay read-only; all outputs are written to a new dated run directory.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import DATASETS, TOP_NS, read_json, write_json, sha256
from e0_rule_fidelity import joint_states
from need_alignment import score_ranking, tie_audit, evaluate_ranking
from scripts.analyze_e0_paper_fig1 import read_dataset, write_csv
from scripts.evaluate_kc_profile_jsd import model_folders, load_model, PRIMARY, DESCRIPTIONS
from scripts.run_final_dropzero_three_seeds import dataset_config

RUN_ID = 'model_need_alignment_seed2024_20261130'
BASELINES = ('EB-CF', 'SB-CF', 'CBF', 'TransE', 'TransE-adv', 'RotatE', 'DistMult', 'ComplEx')
MODELS = ('E0', *BASELINES, *[m for m in PRIMARY if m != 'E0'])
OLD = ROOT.parent / 'Fairness-Recommend/Code'
ARCHIVE = OLD / 'historical_kg4er_results_20261015/完整运行结果20261011'
REFS = ROOT / 'runs/探索性实验/kc_profile_jsd_seed2024_20261128'


def archive_root(ds):
    name = 'Algebra2005' if ds == 'algebra2005' else ds
    run = 'resplit_seed20261007_modelseed2024' if ds == 'Eedi' else 'forgetting_rec50_seed2024'
    return ARCHIVE / name / 'comparison' / run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('run', 'report'), default='run')
    args = parser.parse_args()
    out = ROOT / 'runs/探索性实验' / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'report':
        for rel, expected in read_json(out/'complete.json')['outputs'].items():
            if sha256(out/rel) != expected:
                raise ValueError('Output fingerprint differs: '+rel)
        from need_alignment_report import render
        render(out)
        return
    sources, inventory, all_rows, all_kcs, mappings, checks = {}, [], [], [], [], []
    payload = {'models': MODELS, 'datasets': {}, 'descriptions': {**DESCRIPTIONS,
        'EB-CF': '习题协同过滤', 'SB-CF': '学生协同过滤', 'CBF': '内容推荐',
        'TransE': '平移式知识图谱嵌入', 'TransE-adv': 'TransE加自对抗负采样',
        'RotatE': '复数空间旋转式知识图谱嵌入', 'DistMult': '对角双线性知识图谱嵌入',
        'ComplEx': '复数双线性知识图谱嵌入'}}

    def track(path):
        path = path.resolve()
        actual = sha256(path)
        sources[str(path)] = actual
        return actual

    for path in [Path(__file__), ROOT/'need_alignment.py', ROOT/'need_alignment_report.py',
                 ROOT/'knowledge_calibration.py', ROOT/'kc_popularity_audit.py',
                 ROOT/'debias/metrics.py', ROOT/'e0_rule_fidelity.py', ROOT/'paper_popularity.py',
                 ROOT/'scripts/evaluate_kc_profile_jsd.py', ROOT/'scripts/analyze_e0_paper_fig1.py']:
        track(path)
    with (REFS/'all_models_all_N.csv').open(encoding='utf-8-sig', newline='') as f:
        prior = {(r['dataset'], r['model'], int(r['N'])): r for r in csv.DictReader(f)}
    track(REFS/'all_models_all_N.csv')
    ref_receipt = read_json(REFS/'data_complete.json')['outputs']
    track(REFS/'data_complete.json')
    for ds in DATASETS:
        print(ds+': verifying immutable inputs and frozen score inventories', flush=True)
        _, _, _, uids, base_ranks, _ = read_dataset(ds, sources)
        cfg = dataset_config(ds); graph = cfg.graph
        raw = cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
        q = np.loadtxt(graph/'Q.txt', delimiter=',', dtype=np.int8)
        # Check mappings, actual supervision graph and educational snapshots, not
        # merely matching row counts. Provenance paths from other PCs are metadata.
        old_graph = OLD/'Data_Fin_New'/graph.relative_to(ROOT/'Data_Fin_New')
        for name in ('Q.txt', 'entities.dict', 'relations.dict', 'triples.txt', 'test_triples.txt',
                     'stu2know_mastery.json', 'stu2ex_forget.json', 'stu2ex_recommend_full_precision.json'):
            current, historic = graph/name, old_graph/name
            h, old_h = track(current), track(historic)
            if h != old_h:
                raise ValueError('Historical/current graph data differ: '+str(current))
            mappings.append({'dataset': ds, 'file': name, 'same_sha256': True, 'sha256': h})
        old_raw = OLD/'Data_Fin_New'/raw.relative_to(ROOT/'Data_Fin_New')
        for name in ('student_split.csv', 'interactions_all.csv'):
            h, old_h = track(raw/name), track(old_raw/name)
            if h != old_h:
                raise ValueError('Historical/current raw history differs')
            mappings.append({'dataset': ds, 'file': 'raw/'+name, 'same_sha256': True, 'sha256': h})
        front = cfg.data_root/ds/'front_features'
        for name in ('stu2know_mastery.json', 'stu2know_forget.json'):
            track(front/name)
        mastery, forget, rebuilt = joint_states(read_json(front/'stu2know_mastery.json'),
                                                read_json(front/'stu2know_forget.json'), q)
        distance = np.asarray(read_json(graph/'stu2ex_recommend_full_precision.json'), float)[uids]
        if not np.allclose(rebuilt[uids], distance, atol=1e-10, rtol=0):
            raise ValueError('Original full-precision rule formula differs')
        rule = np.argsort(distance, axis=1, kind='stable')[:, :50]
        if not np.array_equal(rule, base_ranks['rule']):
            raise ValueError('Rule archive differs')
        mastery, forget = mastery[uids], forget[uids]
        # Original Ada uses 2-decimal mlkc strengths from test_triples.txt.
        ada_kc = np.full((len(uids), q.shape[1]), np.nan)
        lookup = {int(u): i for i, u in enumerate(uids)}
        with (graph/'test_triples.txt').open(encoding='utf-8') as f:
            for line in f:
                h, rel, t = line.split()
                if rel.startswith('mlkc'):
                    ada_kc[lookup[int(t[3:])], int(h[2:])] = float(rel[4:])
        if not np.isfinite(ada_kc).all():
            raise ValueError('Incomplete original Ada relation strengths')
        ada_values = 1 - np.abs(.8 - np.column_stack([ada_kc[:, row > 0].prod(1) for row in q]))
        correct = {int(u): set() for u in uids}
        with (raw/'interactions_all.csv').open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                u = int(r['entity_id'][3:])
                if u in correct and int(r['response']) == 1:
                    correct[u].update(np.flatnonzero(q[int(r['question'])]).tolist())
        rp = REFS/ds/'fixed_reference_profiles.npz'
        if track(rp) != ref_receipt[rp.relative_to(REFS).as_posix()]:
            raise ValueError('Frozen reference profiles changed')
        with np.load(rp, allow_pickle=False) as r:
            if not np.array_equal(r['uids'], uids) or not np.array_equal(r['rule_Top50'], rule):
                raise ValueError('Reference UID/rule alignment differs')
            history, wrong = r['history_counts'], r['wrong_counts']
        metadata = read_json(raw/'concept_metadata.json'); track(raw/'concept_metadata.json')
        names = {int(c['concept_index']): c['name'] for c in metadata['concepts']}
        if set(names) != set(range(q.shape[1])):
            raise ValueError('Incomplete concept labels')
        baseline = read_json(ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/eval/metrics.json')
        folders = model_folders(ds)
        summaries, people, exposures, ranks, ties = [], [], {}, {}, []
        for model in MODELS:
            print('  '+model, flush=True)
            scores = None
            if model in BASELINES:
                root = archive_root(ds)
                source = root/('traditional_baselines/outputs' if model in BASELINES[:3] else model+'/seed2024/scores')/(model+'_uid_ex_scores.json')
                source_hash = track(source)
                scores, ranking = score_ranking(read_json(source), uids, len(q))
                if model not in BASELINES[:3]:
                    cp = root/model/'seed2024/config.json'; track(cp)
                    config = read_json(cp)
                    rel_graph = graph.relative_to(ROOT/'Data_Fin_New').as_posix().lower()
                    if config['seed'] != 2024 or not config['data_path'].replace('\\', '/').lower().endswith('/'+rel_graph):
                        raise ValueError('KGE source uses different seed/graph')
                    sp = source.parent/'scoring_protocol.json'; track(sp)
                else:
                    track(root/'traditional_baselines/cf_protocol.json')
                inventory.append({'dataset': ds, 'model': model, 'source': str(source),
                    'score_sha256': source_hash, 'test_students': len(uids), 'candidate_items': len(q),
                    'UID_and_item_count_match': True, 'mapping_and_graph_verified': True})
            else:
                folder, kind = folders[model]
                ranking, metric, meta = load_model(ds, model, folder, kind, uids, len(q),
                                                   baseline['context_hash'], sources)
                inventory.append({'dataset': ds, 'model': model, 'source': meta['folder'],
                    'score_sha256': meta['score_sha256'], 'test_students': len(uids), 'candidate_items': len(q),
                    'UID_and_item_count_match': True, 'mapping_and_graph_verified': True})
                scores = (score_ranking(read_json(folder/'uid_ex_scores.json'), uids, len(q))[0]
                          if kind == 'json' else np.asarray(np.load(folder/'logits.npy', allow_pickle=False), float))
            ranks[model] = ranking
            for n in TOP_NS:
                summary, students, exp = evaluate_ranking(ranking, rule, q, distance, ada_values,
                    correct, uids, n, history, wrong)
                row = {'dataset': ds, 'model': model, 'N': n, 'test_students': len(uids), **summary}
                row.update(tie_audit(scores, n))
                a, b = np.take_along_axis(mastery, ranking[:, :n], 1), np.take_along_axis(forget, ranking[:, :n], 1)
                row.update(mastery_product_mean=float(a.mean()), forgetting_mean=float(b.mean()))
                # New analysis must reproduce the previously audited current models.
                if model not in BASELINES:
                    old = prior[ds, model, n]
                    for k in ('JSD_need', 'JSD_history', 'JSD_wrong', 'Ada', 'KG4Ex-NOV-Set'):
                        error = abs(row[k]-float(old[k]))
                        checks.append({'dataset': ds, 'model': model, 'N': n, 'metric': k, 'absolute_error': error})
                        if error > 1e-10:
                            raise ValueError('Current metric does not reproduce prior audit: '+model+'/'+k)
                    for k in ('DED', 'ItemGini', 'KCGini', 'ItemCoverage', 'KCCoverage'):
                        if abs(row[k]-metric['top_n'][str(n)][k]) > 1e-10:
                            raise ValueError('Current formal evaluation differs: '+model+'/'+k)
                summaries.append(row)
                people.extend({'dataset': ds, 'model': model, 'N': n, **s} for s in students)
                if n in (10, 50):
                    exposures[model, n] = exp
                    kc = exp.sum(0); ref = exposures.get(('Rule', n))
                    for k in range(q.shape[1]):
                        all_kcs.append({'dataset': ds, 'model': model, 'N': n, 'KC': k, 'name': names[k],
                            'exposure': float(kc[k]), 'share': float(kc[k]/kc.sum())})
            ties.append({'dataset': ds, 'model': model, **tie_audit(scores, 10)})
        e0 = {r['N']: r for r in summaries if r['model'] == 'E0'}
        for r in summaries:
            for k in ('Ada', 'KG4Ex-NOV-Set', 'JSD_need', 'KC_TV_population', 'DED'):
                r[k+'_delta_E0'] = r[k]-e0[r['N']][k]
            r['quality_budget_pass'] = r['Ada_delta_E0'] >= -.01-1e-12 and r['KG4Ex-NOV-Set_delta_E0'] >= -.03-1e-12
        baseline_students = sorted([s for s in people if s['model']=='E0' and s['N']==10], key=lambda x: (x['distance_regret'], x['uid']))
        cases = []
        for fraction in (.1, .5, .9):
            chosen = baseline_students[int(round(fraction*(len(uids)-1)))]; uid = chosen['uid']; i = lookup[uid]
            cases.append({'uid': uid, 'label': 'E0规则距离差P'+str(int(fraction*100)),
                          'E0_distance_regret_Top10': chosen['distance_regret'],
                          'profiles': {str(n): {m: exposures[m, n][i].tolist() for m in MODELS} for n in (10, 50)},
                          'metrics': {str(n): {m: next(s for s in people if s['uid']==uid and s['model']==m and s['N']==n)
                                               for m in MODELS} for n in (10, 50)}})
        payload['datasets'][ds] = {
            'students': len(uids), 'items': len(q), 'concepts': q.shape[1], 'names': [names[k] for k in range(q.shape[1])],
            'summaries': summaries, 'cases': cases,
            'population': {str(n): {m: exposures[m, n].mean(0).tolist() for m in MODELS} for n in (10, 50)},
            'personal_jsd': {str(n): {m: [s['JSD_need'] for s in people if s['model']==m and s['N']==n] for m in MODELS}
                             for n in (10, 50)}, 'tie_audit': ties}
        folder = out/ds; folder.mkdir(exist_ok=True)
        write_csv(folder/'per_student.csv', people)
        write_csv(folder/'summary.csv', summaries)
        np.savez_compressed(folder/'ranked_top50.npz', uids=uids, **{m: r for m, r in ranks.items()})
        all_rows.extend(summaries)
    write_csv(out/'all_models_all_N.csv', all_rows)
    write_csv(out/'model_inventory.csv', inventory)
    write_csv(out/'data_mapping_checks.csv', mappings)
    write_csv(out/'existing_metric_regression.csv', checks)
    write_csv(out/'KC_population_exposure.csv', all_kcs)
    write_json(out/'report_data.json', payload)
    write_json(out/'config.json', {'seed': 2024, 'datasets': DATASETS, 'models': MODELS, 'top_ns': TOP_NS,
        'rule': 'ascending original full-precision joint distance; mastery product, mean KC forgetting, targets (.8,.8)',
        'ranking': 'descending archived score; stable exercise ID tie-break; no score transformation',
        'concept_mass': 'one exercise contributes 1/k to each of its k Q concepts',
        'personal': 'base2 JSD divergence [0,1], student macro average',
        'population': 'same students pooled first, then base2 JSD and TV',
        'DED': 'existing item-level TV, distinct from KC-level population TV',
        'case_selection': 'E0 Top10 original-distance regret P10/P50/P90; UID tiebreak; illustrative post-hoc cases',
        'coordinates': 'KC IDs on a fixed grid, categorical position only; no geometric or prerequisite-distance claim',
        'training': False, 'neural_inference': False, 'source_archive': str(ARCHIVE)})
    # The old helper records ROOT-relative paths; new external sources use absolute paths.
    for rel, expected in sources.items():
        p = Path(rel) if Path(rel).is_absolute() else ROOT/rel
        if sha256(p) != expected:
            raise ValueError('Source changed during analysis: '+rel)
    write_json(out/'source_manifest.json', {'files': sources})
    write_json(out/'complete.json', {'outputs': {p.relative_to(out).as_posix(): sha256(p)
        for p in out.rglob('*') if p.is_file() and p.name != 'complete.json'}})
    from need_alignment_report import render
    render(out)
    print('Completed: '+str(out), flush=True)


if __name__ == '__main__':
    main()
