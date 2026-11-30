"""Audit completed MP experiments on two computers; no training or source mutation."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from debias.io import read_json, write_json, sha256
from debias.prepare import prepared
from debias.context import load_scores
from metapath_graph.experiment import verify_complete

OUT = ROOT / 'runs/探索性实验/metapath_three_datasets_seed2024_20261124'
RUNS = {
    'Eedi': 'metapath_compgcn_seed2024_20261122',
    'algebra2005': 'metapath_school_two_datasets_seed2024_20261123',
    'XES3G5M-sub-small': 'metapath_school_two_datasets_seed2024_20261123',
}
NS = tuple(range(5, 51, 5))
KEYS = ('Ada', 'KG4Ex-NOV-Set', 'DED', 'ItemGini', 'KCGini', 'ItemCoverage',
        'KCCoverage', 'UniqueSetRatio', 'ListJaccardDistance')
LOWER = {'DED', 'ItemGini', 'KCGini'}
PAIRS = (('MP1', 'MP0'), ('MP2', 'MP1'), ('MP2', 'MP0'))


def independent_metrics(ctx, scores):
    assert scores.shape == (len(ctx.test), len(ctx.q)) and np.isfinite(scores).all()
    ranking = np.argsort(-scores, axis=1, kind='stable')
    q = ctx.q.astype(float)
    valid_kcs = q.sum(0) > 0
    fraction = q / q.sum(1, keepdims=True)
    rule = np.array([ctx.rule(int(u), 50) for u in ctx.test])
    mastery = np.array([[ctx.ada_mastery[int(u)][k] for k in range(q.shape[1])] for u in ctx.test])
    item_ada = np.empty(scores.shape)
    for e in range(len(q)):
        item_ada[:, e] = 1 - np.abs(.8 - np.prod(mastery[:, q[e] > 0], axis=1))
    metrics = {}
    users = []
    def gini(values):
        # Independent pair-difference implementation, not production's rank-sum formula.
        x = np.asarray(values, dtype=float)
        return float(np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) * x.sum()))
    for n in NS:
        selected = ranking[:, :n]
        exposure = np.bincount(selected.ravel(), minlength=len(q))
        ref = np.bincount(rule[:, :n].ravel(), minlength=len(q))
        kc_exposure = exposure @ fraction
        sets = [set(v.tolist()) for v in selected]
        per = []
        for i, uid in enumerate(ctx.test):
            concepts = set(np.flatnonzero(q[selected[i]].sum(0)).tolist())
            correct = ctx.correct[int(uid)]
            row = {'uid': int(uid), 'N': n, 'Ada': float(item_ada[i, selected[i]].mean()),
                   'KG4Ex-NOV-Set': 1 - len(concepts & correct) / len(concepts | correct)}
            per.append(row)
        users.extend(per)
        metrics[str(n)] = {
            'Ada': float(np.mean([r['Ada'] for r in per])),
            'KG4Ex-NOV-Set': float(np.mean([r['KG4Ex-NOV-Set'] for r in per])),
            'DED': float(np.abs(exposure / exposure.sum() - ref / ref.sum()).sum() / 2),
            'ItemGini': gini(exposure), 'KCGini': gini(kc_exposure[valid_kcs]),
            'ItemCoverage': float((exposure > 0).mean()),
            'KCCoverage': float((kc_exposure[valid_kcs] > 0).mean()),
            'UniqueSetRatio': len(set(map(frozenset, sets))) / len(sets),
            'ListJaccardDistance': float(np.mean([1 - len(a & b) / len(a | b)
                                                 for i, a in enumerate(sets) for b in sets[:i]])),
            'items_exposed': int((exposure > 0).sum()), 'KCs_exposed': int((kc_exposure > 0).sum()),
            'distinct_sets': len(set(map(frozenset, sets))),
        }
    return metrics, users, ranking


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from scripts.run_graph_causal_debias import reference_source_hashes
    portable_hashes = reference_source_hashes()
    analyses, manifest, full, deltas, risks = {}, {}, [], [], []
    for ds, run in RUNS.items():
        print('Checking', ds, flush=True)
        ctx, _, _ = prepared(ds)
        records, configs, graphs, shared, schedules = {}, [], [], [], []
        validation, weights, training, support, sources = {}, {}, {}, {}, {}
        e0 = ROOT / 'runs/merit_frequency_20261022' / ds / 'E0/seed2024/uid_ex_scores.json'
        e0_metrics, _, _ = independent_metrics(ctx, load_scores(e0, ctx))
        manifest[e0.relative_to(ROOT).as_posix()] = sha256(e0)
        for arm in ('MP0', 'MP1', 'MP2'):
            folder = ROOT / 'runs' / run / ds / arm / 'seed2024'
            assert verify_complete(folder), folder
            cfg = read_json(folder / 'run_config.json')
            assert cfg['sources']['frozen'] in portable_hashes.values(), (ds, arm, 'frozen source mismatch')
            record = read_json(folder / 'metrics.json')
            assert cfg['E0_sha256'] == sha256(e0)
            assert cfg['context_hash'] == record['context_hash'] == ctx.fingerprint
            checked, users, ranking = independent_metrics(ctx, np.load(folder / 'logits.npy', allow_pickle=False))
            error = max(abs(checked[str(n)][k] - record['top_n'][str(n)][k]) for n in NS for k in KEYS)
            assert error < 1e-11, (ds, arm, error)
            assert [r['uid'] for r in record['ranked_top50']] == ctx.test.tolist()
            np.testing.assert_array_equal([r['exercises'] for r in record['ranked_top50']], ranking[:, :50])
            for n in NS:
                for k in ('Ada', 'KG4Ex-NOV-Set'):
                    assert abs(record['top_n'][str(n)][k + '_delta_vs_E0'] -
                               (checked[str(n)][k] - e0_metrics[str(n)][k])) < 1e-11
                full.append({'dataset': ds, 'model': arm, 'N': n, **checked[str(n)]})
            record['top_n'] = checked
            record['per_user'] = users
            records[arm] = record
            validation[arm] = {'complete_receipt': True, 'max_independent_metric_error': error}
            configs.append({k: v for k, v in cfg.items() if k != 'arm'})
            sources[arm] = cfg['sources']
            init = read_json(folder / 'initialization.json')
            graphs.append(init['graph_sha256'])
            shared.append(init['shared_state_sha256'])
            epochs = [read_json(folder / 'epochs' / f'{i:03d}.json') for i in range(1, 26)]
            schedules.append([r['sampling_sha256'] for r in epochs])
            training[arm] = {'last_loss': epochs[-1]['loss'],
                             'training_hours': sum(r['training_seconds'] for r in epochs) / 3600}
            diag = read_json(folder / 'diagnostics.json')
            support[arm] = diag['full_test_support']
            if arm != 'MP0':
                with np.load(folder / 'path_weights.npz', allow_pickle=False) as archive:
                    w, valid = archive['weights'], archive['valid']
                    np.testing.assert_array_equal(archive['uids'], ctx.test)
                    np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
                    assert not w[~valid].any()
                    with np.load(folder / 'path_support.npz', allow_pickle=False) as counts:
                        np.testing.assert_array_equal(counts['uids'], ctx.test)
                        np.testing.assert_array_equal(counts['student_instance_counts'] > 0, valid)
                    weights[arm] = {'mean': w.mean(0).tolist(), 'std': w.std(0).tolist(),
                                    'dominant_counts': np.bincount(w.argmax(1), minlength=4).tolist() if arm == 'MP2' else None,
                                    'mean_entropy': diag['weights']['mean_entropy'],
                                    'groups': diag['weights']['groups']}
            for name in ('complete.json', 'metrics.json', 'logits.npy', 'run_config.json', 'initialization.json',
                         'path_weights.npz', 'path_support.npz', 'diagnostics.json'):
                f = folder / name
                manifest[f.relative_to(ROOT).as_posix()] = sha256(f)
        assert all(c == configs[0] for c in configs), (ds, 'config mismatch')
        assert len(set(graphs)) == len(set(shared)) == 1
        assert all(s == schedules[0] for s in schedules)
        validation['same_graph_shared_initialization_sampling_and_config'] = True
        comparisons = {}
        for arm, base in PAIRS:
            name = f'{arm}_minus_{base}'
            by_metric = {k: [records[arm]['top_n'][str(n)][k] - records[base]['top_n'][str(n)][k] for n in NS] for k in KEYS}
            comparisons[name] = {k: {'min_delta': min(v), 'max_delta': max(v),
                                     'improved_N': [n for n, d in zip(NS, v) if d * (-1 if k in LOWER else 1) > 1e-12],
                                     'equal_N': [n for n, d in zip(NS, v) if abs(d) <= 1e-12]}
                                 for k, v in by_metric.items()}
            passed = []
            lookup = {(r['uid'], r['N']): r for r in records[base]['per_user']}
            for i, n in enumerate(NS):
                quality = by_metric['Ada'][i] >= -.01 - 1e-12 and by_metric['KG4Ex-NOV-Set'][i] >= -.03 - 1e-12
                if quality:
                    passed.append(n)
                deltas.append({'dataset': ds, 'comparison': name, 'N': n,
                               **{k: v[i] for k, v in by_metric.items()}, 'quality_pass': quality})
                per = [r for r in records[arm]['per_user'] if r['N'] == n]
                a = np.array([r['Ada'] - lookup[r['uid'], n]['Ada'] for r in per])
                nov = np.array([r['KG4Ex-NOV-Set'] - lookup[r['uid'], n]['KG4Ex-NOV-Set'] for r in per])
                risks.append({'dataset': ds, 'comparison': name, 'N': n, 'users': len(a),
                              'Ada_loss_gt_001': int((a < -.01 - 1e-12).sum()),
                              'NOV_loss_gt_003': int((nov < -.03 - 1e-12).sum()),
                              'Ada_p05': float(np.quantile(a, .05)), 'Ada_median': float(np.median(a)),
                              'Ada_p95': float(np.quantile(a, .95))})
            comparisons[name]['quality_pass_N'] = passed
        analyses[ds] = {'scope': {'users': len(ctx.test), 'items': len(ctx.q), 'KCs': int((ctx.q.sum(0) > 0).sum()),
                                  'run_id': run, 'seed': 2024, 'epochs': 25},
                        'validation': validation, 'sources': sources, 'comparisons': comparisons,
                        'top10': {a: r['top_n']['10'] for a, r in records.items()},
                        'weights': weights, 'training': training, 'support': support,
                        'strict_CFP': {a: {k: r['strict_CFP'][k] for k in ('value', 'users', 'pairs')} for a, r in records.items()},
                        'quality_vs_E0': {a: [n for n in NS if
                            r['top_n'][str(n)]['Ada'] - e0_metrics[str(n)]['Ada'] >= -.01 - 1e-12 and
                            r['top_n'][str(n)]['KG4Ex-NOV-Set'] - e0_metrics[str(n)]['KG4Ex-NOV-Set'] >= -.03 - 1e-12]
                            for a, r in records.items()}}
        print('Verified', ds, 'all three arms; metrics error < 1e-11', flush=True)
    write_csv('all_N_metrics.csv', full)
    write_csv('all_N_deltas.csv', deltas)
    write_csv('student_quality_risk.csv', risks)
    write_json(OUT / 'analysis.json', analyses)
    write_json(OUT / 'source_manifest.json', {'script_sha256': sha256(__file__), 'files': manifest})
    write_json(OUT / 'source_portability.json', {
        'byte_identical_inherited_and_v2_files': True,
        'equivalent_frozen_source_hashes': portable_hashes,
        'difference': 'Windows versus POSIX spelling of maed_v2 source dictionary keys',
        'actual_per_dataset_sources': {ds: a['sources'] for ds, a in analyses.items()},
        'scope': 'Within each dataset all arms use the same code, graph, initialization and sampling schedule',
    })
    print('Saved:', OUT, flush=True)


if __name__ == '__main__':
    main()
