"""Replay three frozen MP2 fusion policies. Never trains or changes source runs."""
import argparse
import csv
import json
from html import escape
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from tqdm import tqdm
from debias.io import read_json, write_json, sha256, digest
from debias.prepare import prepared
from debias.context import load_scores
from debias.metrics import evaluate
from maed.state import load_state
from metapath_graph.experiment import verify_complete, implementation_sources, structural_hash, state_hash, HISTORY
from metapath_graph.model import build_model
from scripts.run_graph_causal_debias import read_reference, verify_reference_graph, reference_source_hashes
from metapath_weight_replay import query_variants, training_mean
from metapath_replay_validation import POLICY, archive_regression, stabilize_prior, replay_contract

RUNS = {'Eedi': 'metapath_compgcn_seed2024_20261122',
        'algebra2005': 'metapath_school_two_datasets_seed2024_20261123',
        'XES3G5M-sub-small': 'metapath_school_two_datasets_seed2024_20261123'}
POLICIES = ('original', 'mean', 'equal')
KEYS = ('Ada', 'KG4Ex-NOV-Set', 'DED', 'ItemGini', 'KCGini', 'ItemCoverage',
        'KCCoverage', 'UniqueSetRatio', 'ListJaccardDistance')


def runtime_query_variants(model, bundle, factory, uid, initial, prior):
    # Cross-device FP32 equivalence assertions belong in the isolated tests,
    # not in the real replay path after numerical differences were accepted.
    return query_variants(model, bundle, factory, uid, initial, prior, reference_check=False)


def source_proof(saved):
    current = implementation_sources()
    equivalents = set(reference_source_hashes().values())
    if saved['frozen'] not in equivalents or current['frozen'] not in equivalents:
        raise ValueError('Frozen implementation differs from archived MP2')
    old, new = saved['extension'], current['extension']
    if old.keys() != new.keys():
        raise ValueError('Model dependency inventory changed')
    changed = [k for k in old if old[k] != new[k]]
    if set(changed) - {'scripts/run_graph_causal_debias.py'}:
        raise ValueError('Training/inference source drift: ' + ', '.join(changed))
    # Only the already audited portability helper pair is allowed to differ.
    allowed = {'501f7f0802bb6f6868cf99604a1ade8d1f8797e5223120f792c1ccfb4a494388',
               'd635852c8380b94de562048d2a8ae3cee88ee49e8b33ce8be4328190175c0fed'}
    if changed and ({old[changed[0]], new[changed[0]]} - allowed):
        raise ValueError('Unreviewed reference helper change')
    return {'current': current, 'archived': saved, 'portability_only_changes': changed}


def lock(path, value):
    value = json.loads(json.dumps(value))
    if path.exists() and read_json(path) != value:
        raise ValueError(f'Replay contract changed: {path}; use a new output ID')
    if not path.exists():
        write_json(path, value)


def save_query(folder, uid, contract_hash, scores, weights, valid, audit):
    path = folder / f'uid{uid}.npz'
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **{p: scores[p] for p in POLICIES},
                            **{p + '_weights': weights[p] for p in POLICIES}, valid=valid)
    tmp.replace(path)
    write_json(path.with_suffix('.json'), {'contract_hash': contract_hash, 'sha256': sha256(path), 'audit': audit})


def read_query(folder, uid, contract_hash, *, accepted_hashes=()):
    path = folder / f'uid{uid}.npz'
    receipt = path.with_suffix('.json')
    if not receipt.exists():
        return None
    r = read_json(receipt)
    if r['contract_hash'] not in {contract_hash, *accepted_hashes} or not path.is_file() or sha256(path) != r['sha256']:
        raise ValueError(f'Partial replay query changed: {uid}')
    with np.load(path, allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    return values, r['audit']


def run_dataset(ds, args):
    source = ROOT / 'runs' / RUNS[ds] / ds / 'MP2/seed2024'
    if not verify_complete(source):
        raise ValueError(f'Incomplete source MP2: {source}')
    cfg = read_json(source / 'run_config.json')
    proof = source_proof(cfg['sources'])
    ctx, arrays, context = prepared(ds)
    state = load_state(ds)
    if cfg['context_hash'] != ctx.fingerprint or cfg['pairs_sha256'] != context['pairs_sha256']:
        raise ValueError('Evaluation dataset or pairs changed')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
    output = ROOT / 'runs' / args.run_id / args.mean_source / ds
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(source / 'last.pt', map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != cfg['config']['epochs'] or checkpoint['contract_hash'] != digest(cfg):
        raise ValueError('Not the final declared MP2 checkpoint')
    reference_path = HISTORY / ds / 'C0/seed2024/best.pt'
    if sha256(reference_path) != cfg['reference_sha256']:
        raise ValueError('Original reference checkpoint changed')
    reference = read_reference(state, reference_path)
    model, bundle, protocol, factory = build_model(state, ctx, cfg['config'], reference['assets']['chunk_size'],
                                                  2024, device, 'MP2', cfg['neighbors'])
    verify_reference_graph(protocol, reference)
    del reference
    if structural_hash(factory.build_training()) != read_json(source / 'initialization.json')['graph_sha256']:
        raise ValueError('Training graph differs from source run')
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    before = state_hash(model)
    with torch.no_grad():
        initial = model.semantic_initials()
        saved_config = output / 'run_config.json'
        if saved_config.exists():
            declared = read_json(saved_config)
            prior, prior_audit = np.asarray(declared['prior'], dtype=float), declared['prior_audit']
        elif args.mean_source == 'train':
            prior, prior_audit = training_mean(model, bundle, factory, state.train, initial)
        else:
            with np.load(source / 'path_weights.npz', allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['uids'], ctx.test)
                valid = archive['valid'].any(1)
                prior = archive['weights'][valid].astype(float).mean(0)
                prior /= prior.sum()
            prior_audit = {'source': 'Post-hoc test-cohort mean; uses other test students states indirectly',
                           'students': len(ctx.test), 'supported_students': int(valid.sum()),
                           'limit': 'Descriptive sensitivity only; not independent-B deployable evaluation'}
    e0_path = ROOT / 'runs/merit_frequency_20261022' / ds / 'E0/seed2024/uid_ex_scores.json'
    if sha256(e0_path) != cfg['E0_sha256']:
        raise ValueError('E0 reference changed')
    mp0_source = source.parent.parent / 'MP0/seed2024'
    if not verify_complete(mp0_source):
        raise ValueError('Missing completed same-experiment MP0 reference')
    mp0 = read_json(mp0_source / 'metrics.json')
    prior = stabilize_prior(output, prior)
    contract = {'version': 'frozen-mp2-weight-replay-v5', 'dataset': ds, 'device': args.device,
        'source': str(source.relative_to(ROOT)), 'source_receipt_sha256': sha256(source / 'complete.json'),
        'checkpoint_sha256': sha256(source / 'last.pt'), 'model_state_hash': before,
        'MP0_receipt_sha256': sha256(mp0_source / 'complete.json'),
        'context_hash': ctx.fingerprint, 'pairs_sha256': context['pairs_sha256'], 'E0_sha256': sha256(e0_path),
        'mean_source': args.mean_source, 'prior': prior.tolist(), 'prior_audit': prior_audit,
        'sources': proof, 'runner_sha256': sha256(__file__), 'intervention_sha256': sha256(ROOT / 'metapath_weight_replay.py'),
        'intervention': 'Current query student final fusion only; candidate and KC encodings unchanged',
        'quality_budgets': {'Ada': .01, 'KG4Ex-NOV-Set': .03}, 'source_seed': 2024,
        'archive_regression_policy': POLICY, 'validation_sha256': sha256(ROOT / 'metapath_replay_validation.py'),
        'runtime_reference_check': False,
        'controls': 'All three scores from the same replay device; no optimizer, training or parameter selection'}
    execution = replay_contract(output, contract)
    contract_hash = execution['contract_hash']
    done = output / 'complete.json'
    if execution['complete']:
        print('Verified completed replay:', ds, flush=True)
        return
    if args.stage == 'prepare':
        print('Prepared frozen replay:', ds, '| prior:', prior.tolist(), '| device:', device, flush=True)
        return
    queries = output / 'queries'
    queries.mkdir(exist_ok=True)
    archived = np.load(source / 'logits.npy', allow_pickle=False)
    collected = {p: [] for p in POLICIES}
    used_weights = {p: [] for p in POLICIES}
    query_audits = []
    started = time.perf_counter()
    for i, uid in enumerate(tqdm(ctx.test, desc=f'{ds}: frozen MP2 weight replay')):
        cached = read_query(queries, int(uid), contract_hash, accepted_hashes=execution['accepted_query_hashes'])
        if cached is None:
            scores, weights, valid, equivalence = runtime_query_variants(model, bundle, factory, int(uid), initial, prior)
            numeric = archive_regression(scores['original'], archived[i])
            rank_old = np.argsort(-archived[i], kind='stable')[:50]
            rank_new = np.argsort(-scores['original'], kind='stable')[:50]
            audit = {'uid': int(uid), 'full_encode_reference': equivalence,
                     'archive_max_logit_error': float(np.abs(scores['original'] - archived[i]).max()),
                     'archive_numeric_regression': numeric,
                     'archive_top50_identical': bool(np.array_equal(rank_old, rank_new)),
                     'archive_top50_set_overlap': len(set(rank_old) & set(rank_new)) / 50}
            save_query(queries, int(uid), contract_hash, scores, weights, valid, audit)
            cached = read_query(queries, int(uid), contract_hash)
        values, audit = cached
        # Legacy cached queries are checked using the current numerical policy too.
        audit = {**audit, 'archive_numeric_regression': archive_regression(values['original'], archived[i])}
        for p in POLICIES:
            collected[p].append(values[p])
            used_weights[p].append(values[p + '_weights'])
        query_audits.append(audit)
    original = np.stack(collected['original'])
    e0 = evaluate(ctx, load_scores(e0_path, ctx), arrays['evaluation'])
    models, flat, changes = {}, [], []
    for policy in POLICIES:
        scores = np.stack(collected[policy])
        folder = output / policy
        folder.mkdir(exist_ok=True)
        np.save(folder / 'logits.npy', scores, allow_pickle=False)
        np.savez_compressed(folder / 'path_weights.npz', uids=ctx.test, weights=np.stack(used_weights[policy]))
        m = evaluate(ctx, scores, arrays['evaluation'], baseline=original)
        for n, row in m['top_n'].items():
            for key in ('Ada', 'KG4Ex-NOV-Set'):
                row[key + '_delta_vs_E0'] = row[key] - e0['top_n'][n][key]
                row[key + '_delta_vs_MP0'] = row[key] - mp0['top_n'][n][key]
            row['quality_pass_vs_E0'] = row['Ada_delta_vs_E0'] >= -.01 - 1e-12 and row['KG4Ex-NOV-Set_delta_vs_E0'] >= -.03 - 1e-12
            row['quality_pass_vs_MP0'] = row['Ada_delta_vs_MP0'] >= -.01 - 1e-12 and row['KG4Ex-NOV-Set_delta_vs_MP0'] >= -.03 - 1e-12
            flat.append({'dataset': ds, 'policy': policy, 'N': int(n), **{k: row[k] for k in KEYS},
                         **{k: row[k] for k in ('Ada_delta_vs_E0', 'KG4Ex-NOV-Set_delta_vs_E0',
                                               'Ada_delta_vs_MP0', 'KG4Ex-NOV-Set_delta_vs_MP0',
                                               'quality_pass_vs_E0', 'quality_pass_vs_MP0')}})
        models[policy] = m
        write_json(folder / 'metrics.json', m)
    for new, base in (('mean', 'original'), ('equal', 'original'), ('original', 'mean')):
        for n in models[new]['top_n']:
            row = {k: models[new]['top_n'][n][k] - models[base]['top_n'][n][k] for k in KEYS}
            changes.append({'dataset': ds, 'comparison': new + '_minus_' + base, 'N': int(n), **row,
                            'quality_pass_vs_comparator': row['Ada'] >= -.01 - 1e-12 and row['KG4Ex-NOV-Set'] >= -.03 - 1e-12})
    for name, rows in (('all_metrics.csv', flat), ('all_deltas.csv', changes)):
        with (output / name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    after = state_hash(model)
    if (before != after or proof['current'] != implementation_sources()
            or sha256(__file__) != contract['runner_sha256']
            or sha256(ROOT / 'metapath_replay_validation.py') != contract['validation_sha256']
            or sha256(ROOT / 'metapath_weight_replay.py') != contract['intervention_sha256']):
        raise ValueError('Model buffers/parameters or source changed during frozen replay')
    write_json(output / 'audit.json', {'before_state_hash': before, 'after_state_hash': after,
        'model_unchanged': True, 'prior': prior.tolist(), 'queries': query_audits,
        'new_query_wall_seconds': time.perf_counter() - started,
        'interpretation': 'Inference sensitivity of trained MP2, not independently trained MP1 or proof of causal debiasing',
        'ranking_anchor': 'Replayed original MP2; archive numerical and Top-50 agreement recorded per query'})
    write_json(done, {'contract_hash': contract_hash, 'contract_file': execution['contract_file'],
               'outputs': {p.relative_to(output).as_posix(): sha256(p)
               for p in output.rglob('*') if p.is_file() and p != done}})
    print('Completed frozen replay:', output, flush=True)


def paper_report(ds, args):
    """Read the new replay metrics only; never overwrite archived paper tables."""
    folder = ROOT / 'runs' / args.run_id / args.mean_source / ds
    models = {p: read_json(folder / p / 'metrics.json') for p in POLICIES}
    labels = {'original': 'MP2 原学习权重', 'mean': 'MP2 固定平均权重', 'equal': 'MP2 有效路径等权'}
    meanings = {
        'Ada': ('掌握适配性', True), 'KG4Ex-NOV-Set': ('知识点集合新颖度', True),
        'DED': ('相对规则教育需求的曝光偏离', False), 'ItemGini': ('习题曝光集中度', False),
        'KCGini': ('知识点曝光集中度', False), 'ItemCoverage': ('习题覆盖率', True),
        'KCCoverage': ('知识点覆盖率', True), 'UniqueSetRatio': ('不同无序推荐题集比例', True),
        'ListJaccardDistance': ('学生间推荐题集距离', True)}
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        f'<title>{escape(ds)} 冻结 MP2 权重替换复算</title>',
        '<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#203249}table{width:100%;border-collapse:collapse;border-top:2px solid;margin:20px 0}th,td{padding:8px;text-align:center}thead{border-bottom:1px solid}tbody tr:nth-child(even){background:#f5f7fa}section{margin:30px 0}@media print{section{break-before:page}@page{size:A4 landscape}}</style>',
        f'<h1>{escape(ds)}：冻结 MP2 权重替换复算</h1>',
        '<p>同一 seed2024 最终 checkpoint；无训练。仅替换当前查询学生的最终路径融合权重，候选习题与知识点表示不变。原学习权重以本次同设备复算为比较锚点。</p>',
        '<p>平均权重来源：' + ('全部训练学生、冻结训练基图；不使用其他测试学生。' if args.mean_source == 'train' else
        '全部测试学生的归档权重；仅为事后群体敏感性诊断，不属于独立 B 推断部署结果。') + '</p>',
        '<p>缺失路径先置零，再对剩余权重归一化；剩余质量为零时退回有效路径等权。最优加粗，次优下划线；四位小数并列。单种子，无方差；Ep本次未计算。</p>']
    for key, (meaning, higher) in meanings.items():
        parts.append(f'<section><h2>{escape(key)}：{meaning}（越{"高" if higher else "低"}越好）</h2><table><thead><tr><th>N</th>' +
                     ''.join(f'<th>{labels[p]}</th>' for p in POLICIES) + '</tr></thead><tbody>')
        for n in range(5, 51, 5):
            values = [models[p]['top_n'][str(n)][key] for p in POLICIES]
            levels = sorted({round(v, 4) for v in values}, reverse=higher)
            cells = []
            for value in values:
                v = f'{value:.4f}'
                rank = levels.index(round(value, 4))
                cells.append('<b>' + v + '</b>' if rank == 0 else '<u>' + v + '</u>' if rank == 1 else v)
            parts.append(f'<tr><td>{n}</td>' + ''.join(f'<td>{v}</td>' for v in cells) + '</tr>')
        parts.append('</tbody></table></section>')
    parts.append('<section><h2>逐 N 教育质量参考预算</h2><p>Ada 绝对下降不超过 0.01，NOV 不超过 0.03。分别相对同轮 MP0 和历史 E0 报告；群体均值通过不代表每位学生无损失。</p><table><thead><tr><th>N</th><th>策略</th><th>ΔAda / MP0</th><th>ΔNOV / MP0</th><th>通过 / MP0</th><th>ΔAda / E0</th><th>ΔNOV / E0</th><th>通过 / E0</th></tr></thead><tbody>')
    for n in range(5, 51, 5):
        for p in POLICIES:
            r = models[p]['top_n'][str(n)]
            values = [str(n), labels[p]]
            for ref in ('MP0', 'E0'):
                values.extend([f'{r["Ada_delta_vs_" + ref]:+.4f}', f'{r["KG4Ex-NOV-Set_delta_vs_" + ref]:+.4f}', str(r['quality_pass_vs_' + ref])])
            parts.append('<tr>' + ''.join(f'<td>{v}</td>' for v in values) + '</tr>')
    parts.append('</tbody></table><p>等权复算仍使用 MP2 训练得到的参数，不等于独立训练的 MP1。平均权重未被单独优化；本对照是推断敏感性分析，不能单独证明个性化或因果去偏。</p></section></html>')
    output = ROOT / 'runs/论文格式文档统计' / args.run_id / args.mean_source
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{ds}_one_metric_per_table.html'
    path.write_text('\n'.join(parts), encoding='utf-8')
    write_json(output / f'{ds}_sources.json', {'replay_complete_sha256': sha256(folder / 'complete.json'),
                                            'replay_folder': str(folder.relative_to(ROOT)), 'html_sha256': sha256(path)})
    print('Paper tables:', path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=tuple(RUNS), default=list(RUNS))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--mean-source', choices=('train', 'test-cohort'), default='train')
    parser.add_argument('--run-id', default='metapath_weight_replay_seed2024_20261125')
    parser.add_argument('--stage', choices=('prepare', 'run'), default='run')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) or len(set(args.datasets)) != len(args.datasets):
        parser.error('Invalid run ID or duplicate datasets')
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
        print('CUDA GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Replay v5 | archive differences: audit only | full-reference assertions: engineering tests only', flush=True)
    for ds in args.datasets:
        run_dataset(ds, args)
        if args.stage == 'run':
            paper_report(ds, args)


if __name__ == '__main__':
    main()
