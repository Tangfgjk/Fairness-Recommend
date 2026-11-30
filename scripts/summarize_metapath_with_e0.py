"""Same-protocol E0/MP0/MP1/MP2 tables from saved scores and verified results."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import read_json, write_json, sha256
from debias.prepare import prepared
from debias.context import load_scores
from metapath_graph.experiment import verify_complete
from scripts.analyze_metapath_three_datasets import independent_metrics, RUNS

KEYS = ('Ada', 'KG4Ex-NOV-Set', 'ItemGini', 'KCGini', 'ItemCoverage', 'KCCoverage', 'DED')
LOW = {'ItemGini', 'KCGini', 'DED'}
OUT = ROOT / 'runs/探索性实验/metapath_with_E0_seed2024_20261125'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sources = [], {}
    lines = ['| Dataset | Model | Ada ↑ | KG4Ex-NOV-Set ↑ | ItemGini ↓ | KCGini ↓ | ItemCoverage ↑ | KCCoverage ↑ | DED ↓ |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds, run in RUNS.items():
        print('Recomputing E0:', ds, flush=True)
        ctx, _, _ = prepared(ds)
        e0 = ROOT / 'runs/merit_frequency_20261022' / ds / 'E0/seed2024/uid_ex_scores.json'
        models = {'E0': independent_metrics(ctx, load_scores(e0, ctx))[0]}
        sources[str(e0.relative_to(ROOT))] = sha256(e0)
        for arm in ('MP0', 'MP1', 'MP2'):
            folder = ROOT / 'runs' / run / ds / arm / 'seed2024'
            assert verify_complete(folder)
            cfg, m = read_json(folder / 'run_config.json'), read_json(folder / 'metrics.json')
            assert cfg['E0_sha256'] == sha256(e0) and m['context_hash'] == ctx.fingerprint
            models[arm] = m['top_n']
            for n in range(5, 51, 5):
                for k in ('Ada', 'KG4Ex-NOV-Set'):
                    assert abs(m['top_n'][str(n)][k] - models['E0'][str(n)][k] - m['top_n'][str(n)][k + '_delta_vs_E0']) < 1e-11
            sources[str((folder / 'complete.json').relative_to(ROOT))] = sha256(folder / 'complete.json')
        for arm, values in models.items():
            for n, r in values.items():
                rows.append({'dataset': ds, 'model': arm, 'N': int(n), **{k: r[k] for k in KEYS}})
            cells = []
            for k in KEYS:
                levels = [round(v['10'][k], 4) for v in models.values()]
                best = min(levels) if k in LOW else max(levels)
                value = f'{values["10"][k]:.4f}'
                cells.append('**' + value + '**' if round(values['10'][k], 4) == best else value)
            label = {'algebra2005': 'Algebra2005', 'XES3G5M-sub-small': 'XES'}.get(ds, ds)
            lines.append('| ' + label + ' | ' + arm + ' | ' + ' | '.join(cells) + ' |')
    for name, selected in (('all_N_metrics.csv', rows), ('top10_metrics.csv', [r for r in rows if r['N'] == 10])):
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(selected)
    write_json(OUT / 'source_manifest.json', {'script_sha256': sha256(__file__), 'sources': sources})
    (OUT / 'top10_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
