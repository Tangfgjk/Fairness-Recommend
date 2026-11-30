"""Read-only audit and all-N analysis of the three completed frozen MP2 replays."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from debias.io import read_json, write_json, sha256
from debias.prepare import prepared
from metapath_replay_validation import _verify_completed
from scripts.analyze_metapath_three_datasets import independent_metrics, KEYS, NS, LOWER

RUN = ROOT / 'runs/metapath_weight_replay_seed2024_20261125/train'
OUT = ROOT / 'runs/探索性实验/metapath_weight_replay_analysis_seed2024_20261125'
SOURCES = {'Eedi': 'metapath_compgcn_seed2024_20261122',
           'algebra2005': 'metapath_school_two_datasets_seed2024_20261123',
           'XES3G5M-sub-small': 'metapath_school_two_datasets_seed2024_20261123'}
POLICIES = ('original', 'mean', 'equal')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    analyses, manifest, rows, deltas, risks = {}, {}, [], [], []
    for ds, source_run in SOURCES.items():
        print('Checking completed frozen replay:', ds, flush=True)
        folder = RUN / ds
        receipt = read_json(folder / 'complete.json')
        contract = read_json(folder / receipt.get('contract_file', 'run_config.json'))
        _verify_completed(folder, receipt, contract)
        audit = read_json(folder / 'audit.json')
        assert audit['before_state_hash'] == audit['after_state_hash'] and audit['model_unchanged']
        ctx, _, _ = prepared(ds)
        assert contract['context_hash'] == ctx.fingerprint
        manifest[str((folder / 'complete.json').relative_to(ROOT))] = sha256(folder / 'complete.json')
        original_source = ROOT / 'runs' / source_run / ds / 'MP2/seed2024'
        mp0 = read_json(original_source.parent.parent / 'MP0/seed2024/metrics.json')
        checked, validation = {}, {}
        with np.load(original_source / 'path_weights.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['uids'], ctx.test)
            valid = z['valid']
        for policy in POLICIES:
            scores = np.load(folder / policy / 'logits.npy', allow_pickle=False)
            saved = read_json(folder / policy / 'metrics.json')
            recalculated, per_user, rank = independent_metrics(ctx, scores)
            error = max(abs(saved['top_n'][str(n)][k] - recalculated[str(n)][k]) for n in NS for k in KEYS)
            assert error < 1e-11, (ds, policy, error)
            np.testing.assert_array_equal([r['uid'] for r in saved['ranked_top50']], ctx.test)
            np.testing.assert_array_equal([r['exercises'] for r in saved['ranked_top50']], rank[:, :50])
            with np.load(folder / policy / 'path_weights.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['uids'], ctx.test)
                w = z['weights']
            assert w.shape == valid.shape and np.isfinite(w).all() and not (w < 0).any()
            assert not w[~valid].any()
            np.testing.assert_allclose(w.sum(1), valid.any(1).astype(float), rtol=0, atol=1e-6)
            if policy in ('mean', 'equal'):
                prior = np.array(contract['prior'] if policy == 'mean' else [1., 1., 1., 1.])
                weighted = valid * prior
                total = weighted.sum(1, keepdims=True)
                eq = valid / valid.sum(1, keepdims=True).clip(1)
                expected = np.divide(weighted, total, out=eq.copy(), where=total > 0)
                np.testing.assert_allclose(w, expected, atol=1e-6, rtol=0)
            checked[policy] = {'top_n': recalculated, 'per_user': per_user, 'rank': rank, 'saved': saved}
            validation[policy] = {'independent_max_metric_error': error, 'ranking_verified': True, 'weights_verified': True}
            for n in NS:
                row = saved['top_n'][str(n)]
                assert abs(row['Ada_delta_vs_MP0'] - (recalculated[str(n)]['Ada'] - mp0['top_n'][str(n)]['Ada'])) < 1e-11
                for ref in ('MP0', 'E0'):
                    expect = row['Ada_delta_vs_' + ref] >= -.01 - 1e-12 and row['KG4Ex-NOV-Set_delta_vs_' + ref] >= -.03 - 1e-12
                    assert row['quality_pass_vs_' + ref] == expect
                rows.append({'dataset': ds, 'policy': policy, 'N': n, **recalculated[str(n)],
                             'Ada_delta_vs_E0': row['Ada_delta_vs_E0'], 'NOV_delta_vs_E0': row['KG4Ex-NOV-Set_delta_vs_E0'],
                             'quality_pass_vs_E0': row['quality_pass_vs_E0'], 'quality_pass_vs_MP0': row['quality_pass_vs_MP0'],
                             'BaselineOverlap': row.get('BaselineOverlap'), 'ChangedSet': row.get('ChangedSet')})
            for name in ('metrics.json', 'logits.npy', 'path_weights.npz'):
                path = folder / policy / name; manifest[str(path.relative_to(ROOT))] = sha256(path)
        comparisons = {}
        for new, base in (('original', 'mean'), ('mean', 'equal'), ('original', 'equal')):
            name = new + '_minus_' + base
            dv = {k: [checked[new]['top_n'][str(n)][k] - checked[base]['top_n'][str(n)][k] for n in NS] for k in KEYS}
            comparisons[name] = {k: {'improved_N': [n for n, d in zip(NS, v) if d * (-1 if k in LOWER else 1) > 1e-12],
                                    'equal_N': [n for n, d in zip(NS, v) if abs(d) <= 1e-12],
                                    'min_delta': min(v), 'max_delta': max(v)} for k, v in dv.items()}
            passed = []
            lookup = {(r['uid'], r['N']): r for r in checked[base]['per_user']}
            for i, n in enumerate(NS):
                okay = dv['Ada'][i] >= -.01 - 1e-12 and dv['KG4Ex-NOV-Set'][i] >= -.03 - 1e-12
                if okay: passed.append(n)
                a = checked[new]['rank'][:, :n]; b = checked[base]['rank'][:, :n]
                overlap = [len(set(x) & set(y)) / n for x, y in zip(a, b)]
                deltas.append({'dataset': ds, 'comparison': name, 'N': n, **{k: v[i] for k, v in dv.items()},
                               'quality_budget_vs_comparator': okay, 'pair_topN_overlap': float(np.mean(overlap))})
                user_rows = [r for r in checked[new]['per_user'] if r['N'] == n]
                da = np.array([r['Ada'] - lookup[r['uid'], n]['Ada'] for r in user_rows])
                dn = np.array([r['KG4Ex-NOV-Set'] - lookup[r['uid'], n]['KG4Ex-NOV-Set'] for r in user_rows])
                risks.append({'dataset': ds, 'comparison': name, 'N': n, 'users': len(da),
                              'Ada_improved_users': int((da > 1e-12).sum()),
                              'Ada_loss_gt_001': int((da < -.01 - 1e-12).sum()), 'NOV_loss_gt_003': int((dn < -.03 - 1e-12).sum()),
                              'Ada_p05': float(np.quantile(da, .05)), 'Ada_median': float(np.median(da)), 'Ada_p95': float(np.quantile(da, .95))})
            comparisons[name]['quality_budget_pass_N'] = passed
        archive = audit['queries']
        analyses[ds] = {'users': len(ctx.test), 'items': len(ctx.q), 'KCs': int((ctx.q.sum(0) > 0).sum()),
            'mean_prior': contract['prior'], 'mean_source': contract['prior_audit'], 'validation': validation,
            'top10': {p: checked[p]['top_n']['10'] for p in POLICIES}, 'comparisons': comparisons,
            'quality_pass_vs_E0': {p: [n for n in NS if checked[p]['saved']['top_n'][str(n)]['quality_pass_vs_E0']] for p in POLICIES},
            'quality_pass_vs_MP0': {p: [n for n in NS if checked[p]['saved']['top_n'][str(n)]['quality_pass_vs_MP0']] for p in POLICIES},
            'archival_agreement': {'max_absolute_logit_difference': max(r['archive_max_logit_error'] for r in archive),
                                  'ordered_top50_changed_students': sum(not r['archive_top50_identical'] for r in archive),
                                  'top50_set_changed_students': sum(r['archive_top50_set_overlap'] < 1 for r in archive)},
            'interpretation_limits': ['One seed; frozen MP2 inference intervention',
                'Equal on MP2 is not independently trained MP1', 'Training mean prior is not an optimized global gate',
                'Train-base versus test-query distributions differ; cannot attribute all mean/original differences solely to personalization']}
        print('Verified all three policies:', ds, flush=True)
    write_csv('all_N_metrics.csv', rows); write_csv('all_N_deltas.csv', deltas); write_csv('student_quality_risk.csv', risks)
    write_json(OUT / 'analysis.json', analyses)
    write_json(OUT / 'source_manifest.json', {'script_sha256': sha256(__file__), 'files': manifest})
    print('Saved analysis:', OUT, flush=True)


if __name__ == '__main__':
    main()
