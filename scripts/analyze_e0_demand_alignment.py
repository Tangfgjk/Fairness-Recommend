"""Frozen E0 versus exact Ada optimum and joint educational-demand reference.

No fitting, checkpoint inference, parameter search or changes to prior results.
Run with the project's Python environment; outputs are confined to runs/探索性实验.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
from html import escape
import io
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.context import load_scores
from debias.io import DATASETS, TOP_NS, digest, read_json, sha256, write_json
from debias.metrics import evaluate, gini, total_variation
from debias.prepare import prepared
from e0_demand_audit import (TOL, allocation_audit, boundary_support, exposure,
                             group_bounds, quality_rows)
from exploratory_bias.core import corr, head_mask, partial_rank_corr

EPSILONS = (0., .01, .02)
DEFAULT_RUN = 'e0_demand_alignment_seed2024_20261125'
SOURCE_NAMES = {'train_rec50': '训练实际rec50标签', 'train_rule': '训练学生规则Top-N',
                'test_rule': '测试学生规则Top-N', 'Ada_optimal': '测试学生Ada最优Top-N', 'E0': 'E0推荐Top-N'}


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Unexpected empty table: {path}')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def track(sources, path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Audit sources must belong to the current project')
    key = path.relative_to(ROOT).as_posix()
    sources[key] = sha256(path)
    return sources[key]


def load_frozen(dataset):
    ctx, arrays, manifest = prepared(dataset)
    base = ROOT / 'runs/merit_frequency_20261022' / dataset / 'E0/seed2024'
    score_path = base / 'uid_ex_scores.json'
    scores = load_scores(score_path, ctx)
    sources = dict(ctx.files)
    for name in ('manifest.json', 'pairs.npz'):
        track(sources, ROOT / 'artifacts/debias_context' / dataset / name)
    meta = read_json(base / 'score_provenance.json')
    receipt = read_json(base / 'eval/evaluation_complete.json')
    if meta['score_sha256'] != track(sources, score_path) or meta['data'] != ctx.fingerprint:
        raise ValueError('E0 score or educational context changed')
    if meta['checkpoint_sha256'] != track(sources, base / 'best.pt'):
        raise ValueError('Frozen E0 checkpoint checksum changed')
    contract = receipt['contract']
    if (contract['scores_sha256'] != meta['score_sha256'] or
            contract['context_id'] != manifest['context_id'] or
            contract['pair_hash'] != manifest['pairs_sha256'] or
            contract['NOV'] != 'KG4Ex-NOV-Set' or contract['top_ns'] != list(TOP_NS)):
        raise ValueError('E0 evaluation protocol changed')
    if receipt['metrics_sha256'] != track(sources, base / 'eval/metrics.json'):
        raise ValueError('E0 archived evaluation checksum changed')
    original = read_json(base / 'eval/metrics.json')
    if original['context_hash'] != ctx.fingerprint:
        raise ValueError('Archived evaluation belongs to another context')
    rank = np.argsort(-scores, axis=1, kind='stable')
    if [r['uid'] for r in original['ranked_top50']] != ctx.test.tolist() or not np.array_equal(
            rank[:, :50], [r['exercises'] for r in original['ranked_top50']]):
        raise ValueError('Archived list disagrees with E0 scores')
    for rel in ('score_provenance.json', 'eval/evaluation_complete.json', 'training_complete.json'):
        track(sources, base / rel)
    history_sets = [set() for _ in ctx.q]
    attempts = np.zeros(len(ctx.q), int)
    train, test = set(map(int, ctx.train)), set(map(int, ctx.test))
    with (ctx.raw / 'interactions_all.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            u, e = int(row['entity_id'][3:]), int(row['question'])
            if u not in train | test or not 0 <= e < len(ctx.q):
                raise ValueError('Historical entity mapping mismatch')
            if (row['split'].lower() == 'train') != (u in train):
                raise ValueError('Historical training/test split mismatch')
            if u in train:
                history_sets[e].add(u)
                attempts[e] += 1
    history = np.array([len(s) for s in history_sets])
    return ctx, scores, original, arrays['evaluation'], history, attempts, sources


def concentration(lists, q, label_head, history_head):
    count = exposure(lists, len(q))
    p = count / count.sum()
    kc = count @ (q / q.sum(1, keepdims=True))
    valid = q.sum(0) > 0
    k = max(1, int(np.ceil(.1 * len(q))))
    return {'students': len(lists), 'slots': int(count.sum()), 'covered_items': int((count > 0).sum()),
            'ItemCoverage': float(np.mean(count > 0)), 'ItemGini': gini(count),
            'KCGini': gini(kc[valid]), 'KCCoverage': float(np.mean(kc[valid] > 0)),
            'top10_items_mass': float(np.sort(p)[-min(10, len(p)):].sum()),
            'top10pct_catalog_mass': float(np.sort(p)[-k:].sum()),
            'label_head_mass': float(p[label_head].sum()), 'history_head_mass': float(p[history_head].sum())}


def conditional_frequency(ctx, scores, pairs):
    if not len(pairs):
        return [], []
    p = np.asarray(pairs, int)
    if not np.isin(p[:, 0], ctx.test).all() or not (ctx.frequency[p[:, 1]] > ctx.frequency[p[:, 2]]).all():
        raise ValueError('Fixed frequency pair population or orientation changed')
    h, low = p[:, 1], p[:, 2]
    kc_equal = np.all(ctx.q[h] == ctx.q[low], axis=1)
    attr = (np.abs(ctx.difficulty[h] - ctx.difficulty[low]) <= .1 + TOL) & (
        np.abs(ctx.discrimination[h] - ctx.discrimination[low]) <= .1 + TOL)
    uid_row = {int(u): i for i, u in enumerate(ctx.test)}
    positions = np.argsort(np.argsort(-scores, axis=1, kind='stable'), axis=1)
    summary, people = [], []
    for name, mask in [('fixed_educational_pairs', np.ones(len(p), bool)), ('same_KC_and_attributes', kc_equal & attr)]:
        chosen = p[mask]
        values = []
        for uid in np.unique(chosen[:, 0]):
            item = chosen[chosen[:, 0] == uid]
            i = uid_row[int(uid)]
            a, b = item[:, 1], item[:, 2]
            delta = scores[i, a] - scores[i, b]
            row = {'dataset': ctx.name, 'subset': name, 'uid': int(uid), 'pairs': len(item),
                   'CFP': float(np.mean((delta > 0) + .5 * (delta == 0))),
                   'score_tie_share': float(np.mean(delta == 0)),
                   'high_rank_win_share': float(np.mean(positions[i, a] < positions[i, b])),
                   'both_items_outside_E0_top10_share': float(np.mean((positions[i, a] >= 10) & (positions[i, b] >= 10))),
                   'at_least_one_in_E0_top10_share': float(np.mean((positions[i, a] < 10) | (positions[i, b] < 10)))}
            values.append(row)
            people.append(row)
        summary.append({'dataset': ctx.name, 'subset': name, 'students': len(values), 'pairs': len(chosen),
                        'student_support': len(values) / len(ctx.test),
                        'CFP': float(np.mean([r['CFP'] for r in values])) if values else None,
                        'pair_share_at_least_one_in_E0_top10': float(np.mean([
                            min(positions[uid_row[int(u)], a], positions[uid_row[int(u)], b]) < 10
                            for u, a, b in chosen])) if len(chosen) else None})
    return summary, people


def analyze(dataset, folder):
    print(f'{dataset}: validate frozen scores and data', flush=True)
    ctx, scores, original, pairs, history, attempts, sources = load_frozen(dataset)
    folder.mkdir(parents=True, exist_ok=True)
    q = ctx.q
    mastery = np.array([[ctx.ada_mastery[int(u)][k] for k in range(q.shape[1])] for u in ctx.test])
    ada = 1 - np.abs(.8 - np.column_stack([np.prod(mastery[:, row > 0], axis=1) for row in q]))
    distance = ctx.distance[ctx.test]
    e0 = np.argsort(-scores, axis=1, kind='stable')
    optimal = np.argsort(-ada, axis=1, kind='stable')
    rule = np.argsort(distance, axis=1, kind='stable')
    train_rule = np.argsort(ctx.distance[ctx.train], axis=1, kind='stable')
    actual_train = np.array([ctx.positives[int(u)] for u in ctx.train])
    if not np.array_equal(exposure(actual_train, len(q)), ctx.frequency):
        raise ValueError('Actual rec50 frequency is not the declared training frequency')
    label_head, history_head = head_mask(ctx.frequency), head_mask(history)
    sources_to_evaluate = {'E0': scores, 'Ada_optimal': ada, 'test_rule': -distance}
    values = {}
    for name, matrix in sources_to_evaluate.items():
        evaluated = evaluate(ctx, matrix, np.empty((0, 3), int))
        if name == 'E0':
            for n in TOP_NS:
                for key in ('Ada', 'KG4Ex-NOV-Set', 'DED', 'ItemGini', 'KCGini', 'ItemCoverage', 'KCCoverage'):
                    if not np.isclose(evaluated['top_n'][str(n)][key], original['top_n'][str(n)][key], atol=1e-11, rtol=0):
                        raise ValueError(f'Independent E0 metric regression failed: {n}/{key}')
        values[name] = evaluated['top_n']
    upper_file = ROOT / 'runs/探索性实验/ada_upper_bound_20261109/upper_bounds.csv'
    if upper_file.exists():
        track(sources, upper_file)
        with upper_file.open(encoding='utf-8-sig', newline='') as stream:
            archived_upper = {int(r['N']): float(r['upper_Ada']) for r in csv.DictReader(stream) if r['dataset'] == dataset}
        if set(archived_upper) != set(TOP_NS):
            raise ValueError('Incomplete historical Ada upper-bound comparison')
        for n in TOP_NS:
            if abs(values['Ada_optimal'][str(n)]['Ada'] - archived_upper[n]) > TOL:
                raise ValueError('Exact Ada upper bound differs from historical diagnostic')
    quality, students, concentrations, items, kcs, groups, allocation, associations = [], [], [], [], [], [], [], []
    concentrations.append({'dataset': dataset, 'N': 50, 'source': 'train_rec50',
                           **concentration(actual_train, q, label_head, history_head)})
    for n in TOP_NS:
        selected = e0[:, :n]
        person = quality_rows(ada, distance, selected, ctx.test, n, EPSILONS)
        students.extend({'dataset': dataset, **r} for r in person)
        row = {'dataset': dataset, 'N': n, 'students': len(ctx.test),
               'E0_Ada': values['E0'][str(n)]['Ada'], 'Ada_upper': values['Ada_optimal'][str(n)]['Ada'],
               'Ada_regret': float(np.mean([r['Ada_regret'] for r in person])),
               'student_Ada_regret_gt001': float(np.mean([r['Ada_regret'] > .01 + TOL for r in person])),
               'student_Ada_regret_gt005': float(np.mean([r['Ada_regret'] > .05 + TOL for r in person])),
               'E0_NOV': values['E0'][str(n)]['KG4Ex-NOV-Set'], 'E0_DED': values['E0'][str(n)]['DED'],
               'E0_rule_exact_set_overlap': float(np.mean([r['rule_exact_set_overlap'] for r in person]))}
        for eps in EPSILONS:
            for name in ('Ada', 'rule'):
                key = f'{name}_eligible_slot_share_eps{eps:.2f}'
                row[key] = float(np.mean([r[key] for r in person]))
                result = allocation_audit(selected, -ada if name == 'Ada' else distance, n, eps)
                allocation.append({'dataset': dataset, 'N': n, 'reference': name, 'epsilon': eps,
                                   **result, **{k.replace('_slots', '_share'): v / result['total_slots']
                                               for k, v in result.items() if k != 'total_slots'}})
        quality.append(row)
        lists = {'train_rule': train_rule[:, :n], 'test_rule': rule[:, :n],
                 'Ada_optimal': optimal[:, :n], 'E0': selected}
        counts = {name: exposure(top, len(q)) for name, top in lists.items()}
        probs = {name: count / count.sum() for name, count in counts.items()}
        for name, top in lists.items():
            concentrations.append({'dataset': dataset, 'N': n, 'source': name,
                                   **concentration(top, q, label_head, history_head)})
        for eps in EPSILONS:
            for ref_name, cost in [('Ada', -ada), ('rule', distance)]:
                for group_name, mask in [('train_rec_head', label_head), ('train_history_head', history_head)]:
                    low, high = group_bounds(cost, n, mask, eps)
                    actual_mass = np.take_along_axis(np.broadcast_to(mask, distance.shape), selected, axis=1).mean(1)
                    groups.append({'dataset': dataset, 'N': n, 'reference': ref_name, 'epsilon': eps,
                                   'group': group_name, 'group_items': int(mask.sum()),
                                   'catalog_group_share': float(mask.mean()), 'E0_mass': float(actual_mass.mean()),
                                   'reference_min_mass': float(low.mean()), 'reference_max_mass': float(high.mean()),
                                   'excess_over_max_mass': float(max(0., actual_mass.mean() - high.mean())),
                                   'students_above_own_max': float(np.mean(actual_mass > high + TOL))})
        eligible, _ = boundary_support(distance, n, .01)
        ada_eligible, _ = boundary_support(-ada, n, .01)
        opportunity = (eligible / eligible.sum(1, keepdims=True)).mean(0)
        own_eligible = np.take_along_axis(eligible, selected, axis=1)
        own_good_count = np.bincount(selected[own_eligible], minlength=len(q))
        near_ada_count = np.bincount(selected[np.take_along_axis(ada_eligible, selected, axis=1)], minlength=len(q))
        for e in range(len(q)):
            items.append({'dataset': dataset, 'N': n, 'exercise': e, 'KC_count': int(q[e].sum()),
                          'KCs': ' '.join(map(str, np.flatnonzero(q[e]))),
                          'train_rec50_frequency': int(ctx.frequency[e]), 'train_history_users': int(history[e]),
                          'train_history_attempts': int(attempts[e]),
                          'train_rule_exposure_share': float(probs['train_rule'][e]),
                          'test_rule_exposure_count': int(counts['test_rule'][e]),
                          'test_rule_exposure_share': float(probs['test_rule'][e]),
                          'Ada_optimal_exposure_share': float(probs['Ada_optimal'][e]),
                          'E0_exposure_count': int(counts['E0'][e]), 'E0_exposure_share': float(probs['E0'][e]),
                          'E0_minus_rule_count': int(counts['E0'][e] - counts['test_rule'][e]),
                          'E0_minus_rule_share': float(probs['E0'][e] - probs['test_rule'][e]),
                          'rule_near01_eligible_students': int(eligible[:, e].sum()),
                          'rule_near01_equal_opportunity_mass': float(opportunity[e]),
                          'E0_own_rule_near01_eligible_count': int(own_good_count[e]),
                          'E0_own_Ada_near01_eligible_count': int(near_ada_count[e]),
                          'rule_candidate_mean_Ada': float(ada[:, e].mean()),
                          'candidate_mean_education_distance': float(distance[:, e].mean())})
        delta = probs['E0'] - probs['test_rule']
        if abs(delta.sum()) > TOL or abs(np.maximum(delta, 0).sum() - row['E0_DED']) > TOL:
            raise ValueError('Exposure excess/deficit fails to reconcile to DED')
        frac = q / q.sum(1, keepdims=True)
        kc_model, kc_ref = counts['E0'] @ frac, counts['test_rule'] @ frac
        for k in np.flatnonzero(q.sum(0)):
            kcs.append({'dataset': dataset, 'N': n, 'KC': int(k), 'linked_items': int(q[:, k].sum()),
                        'E0_fractional_exposure': float(kc_model[k]), 'rule_fractional_exposure': float(kc_ref[k]),
                        'E0_minus_rule_share': float((kc_model[k] - kc_ref[k]) / selected.size)})
        controls = np.column_stack([opportunity, distance.mean(0), ada.mean(0), q.sum(1), ctx.difficulty, ctx.discrimination])
        associations.append({'dataset': dataset, 'N': n,
                             'train_test_rule_TV': total_variation(counts['train_rule'], counts['test_rule']),
                             'E0_test_rule_TV': row['E0_DED'],
                             'rec_frequency_vs_E0_exposure_spearman': corr(ctx.frequency, counts['E0']),
                             'history_users_vs_E0_exposure_spearman': corr(history, counts['E0']),
                             'rec_frequency_vs_E0_mean_score_spearman': corr(ctx.frequency, scores.mean(0)),
                             'rec_frequency_vs_E0_mean_score_partial_rank': partial_rank_corr(ctx.frequency, scores.mean(0), controls),
                             'rec_frequency_vs_E0_exposure_partial_rank': partial_rank_corr(ctx.frequency, counts['E0'], controls)})
    cfp, cfp_people = conditional_frequency(ctx, scores, pairs)
    metrics = [{'dataset': dataset, 'model': name, 'N': int(n),
                **{k: row[k] for k in ('Ada', 'KG4Ex-NOV-Set', 'DED', 'ItemGini', 'KCGini', 'ItemCoverage', 'KCCoverage')}}
               for name, rows in values.items() for n, row in rows.items()]
    tables = {'quality_summary': quality, 'student_quality': students, 'concentration': concentrations,
              'item_exposure': items, 'KC_exposure': kcs, 'head_group_bounds': groups,
              'allocation': allocation, 'frequency_association': associations,
              'conditional_frequency': cfp, 'conditional_frequency_students': cfp_people,
              'reference_metrics': metrics}
    for name, rows in tables.items():
        if rows:
            write_csv(folder / f'{name}.csv', rows)
    write_json(folder / 'source_manifest.json', {'context_hash': ctx.fingerprint, 'files': sources,
                'train_students': len(ctx.train), 'test_students': len(ctx.test),
                'items': len(q), 'valid_KCs': int((q.sum(0) > 0).sum()),
                'rounded_Ada_mastery': True, 'history_frequency_uses_training_students_only': True,
                'E0_evaluation_regression': 'all 10 N, seven metrics and full Top50 UID/list alignment',
                'training': False, 'optimizer_updates': 0, 'recommender_forward': False})
    write_json(folder / 'summary.json', {'quality_top10': next(r for r in quality if r['N'] == 10),
                'all_N_quality': quality, 'frequency_association': associations,
                'conditional_frequency': cfp, 'reference_metrics': metrics})
    print(f'{dataset}: computed all Top5..50 diagnostics', flush=True)
    return tables, sources


LABELS = {'dataset': '数据集', 'N': 'N', 'source': '来源', 'students': '学生数', 'slots': '推荐位置数',
          'covered_items': '覆盖题数', 'ItemCoverage': '习题覆盖率', 'ItemGini': '习题Gini',
          'KCGini': '知识点Gini', 'KCCoverage': '知识点覆盖率', 'top10_items_mass': '最常推10题占比',
          'label_head_mass': '训练标签头部题占比', 'history_head_mass': '历史热门题占比',
          'E0_Ada': 'E0 Ada', 'Ada_upper': 'Ada可达上限', 'Ada_regret': 'Ada上限差距',
          'E0_NOV': 'E0 NOV', 'E0_DED': 'E0 DED',
          'Ada_eligible_slot_share_eps0.00': 'Ada最优门槛内占比',
          'Ada_eligible_slot_share_eps0.01': 'Ada近优占比(0.01)',
          'rule_eligible_slot_share_eps0.01': '联合需求近优占比(0.01)',
          'eligible_share': '符合本人参照', 'other_student_only_share': '仅其他学生符合',
          'no_student_demand_share': '无人符合该门槛', 'reference': '参照', 'epsilon': '边界容差',
          'group': '题目组', 'group_items': '组内题数', 'E0_mass': 'E0曝光占比',
          'reference_min_mass': '参照最小占比', 'reference_max_mass': '参照最大占比',
          'excess_over_max_mass': '超出参照上界', 'students_above_own_max': '超本人上界学生比例',
          'exercise': '习题ID', 'KCs': '知识点', 'train_rec50_frequency': '训练rec频次',
          'train_history_users': '历史练习人数(训练)', 'E0_exposure_count': 'E0推荐次数',
          'test_rule_exposure_count': '规则推荐次数', 'rule_near01_eligible_students': '近优需求学生数',
          'E0_own_rule_near01_eligible_count': '符合被推学生需求次数', 'E0_minus_rule_share': '曝光差额',
          'KC': '知识点ID', 'linked_items': '关联习题数', 'E0_fractional_exposure': 'E0分摊曝光',
          'rule_fractional_exposure': '规则分摊曝光', 'subset': '题对范围', 'pairs': '题对数',
          'student_support': '学生覆盖', 'CFP': '高频题胜出比例',
          'pair_share_at_least_one_in_E0_top10': '题对触达E0 Top10比例',
          'train_test_rule_TV': '训练/测试需求分布距离', 'E0_test_rule_TV': 'E0/测试需求距离',
          'rec_frequency_vs_E0_mean_score_spearman': 'rec频次—均分相关',
          'rec_frequency_vs_E0_mean_score_partial_rank': '控制需求后的残差相关',
          'rec_frequency_vs_E0_exposure_partial_rank': 'rec频次—曝光残差相关'}
WORDS = {**SOURCE_NAMES, 'Ada': 'Ada适配参照', 'rule': '掌握+遗忘联合参照',
         'train_rec_head': '训练rec高频组', 'train_history_head': '历史练习热门组',
         'fixed_educational_pairs': '原教育匹配题对', 'same_KC_and_attributes': '同KC且属性匹配'}
PERCENT_KEYS = {'ItemCoverage', 'KCCoverage', 'top10_items_mass', 'label_head_mass', 'history_head_mass',
                'eligible_share', 'other_student_only_share', 'no_student_demand_share', 'E0_mass',
                'reference_min_mass', 'reference_max_mass', 'excess_over_max_mass', 'students_above_own_max',
                'student_support', 'CFP', 'pair_share_at_least_one_in_E0_top10', 'E0_minus_rule_share'}


def table(rows, columns):
    def fmt(key, value):
        if value is None:
            return '—'
        if isinstance(value, str):
            return escape(WORDS.get(value, value))
        if key in PERCENT_KEYS or 'eligible_slot_share' in key:
            return f'{value:.2%}'
        if isinstance(value, (int, np.integer)):
            return str(value)
        return f'{value:.4f}'
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(LABELS.get(k, k))+'</th>' for k in columns) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+fmt(k, r.get(k))+'</td>' for k in columns)+'</tr>' for r in rows) + '</tbody></table></div>'


def plot_exposure(folder, items):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in items if r['N'] == 10]
    x, y = [np.array([r[k] for r in rows]) * 100 for k in ('test_rule_exposure_share', 'E0_exposure_share')]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), layout='constrained')
    ax.scatter(x, y, s=17, alpha=.5, color='#245d85')
    top = max(x.max(), y.max()) * 1.07
    ax.plot([0, top], [0, top], '--', color='#ad5936', linewidth=1, label='Equal exposure share')
    ax.set(xlim=(-.03*top, top), ylim=(-.03*top, top), xlabel='Rule reference exposure (%)',
           ylabel='E0 exposure (%)', title=f'{rows[0]["dataset"]}: Top-10 item exposure')
    ax.grid(alpha=.16)
    ax.legend(loc='upper left', fontsize=9)
    path = folder / 'exposure_scatter_top10.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()


def build_report(root, datasets, all_tables, source_files):
    css = '''*{box-sizing:border-box}body{margin:0;color:#253749;background:#f3f5f7;font:16px/1.8 "Microsoft YaHei",Arial,sans-serif}main{max-width:1320px;margin:auto;padding:32px}header,section{background:#fff;padding:30px 34px;margin-bottom:22px;border:1px solid #dce3e9;border-radius:9px}h1{font-size:30px;line-height:1.5}h2{font-size:24px;border-bottom:2px solid #2c5675;padding-bottom:9px}h3{font-size:19px;color:#2c5675}a{color:#245e91}.note{border-left:4px solid #5084a4;padding:12px 18px;background:#f0f6fa}.warning{border-left:4px solid #b78135;padding:12px 18px;background:#fff8ec}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px;margin:14px 0}th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #dce3e9}th{background:#edf3f7}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f4f8fb}nav{display:flex;flex-wrap:wrap;gap:20px}details{border-top:1px solid #dce3e9;margin-top:20px;padding-top:12px}summary{cursor:pointer;color:#245e91;font-weight:bold}img{width:100%;max-width:780px;display:block;margin:18px auto}.download{display:inline-block;background:#245e85;color:white;padding:8px 16px;border-radius:5px;text-decoration:none}code{overflow-wrap:anywhere}small{color:#5c7183}@media(max-width:700px){main{padding:10px}header,section{padding:18px}h1{font-size:24px}table{font-size:12px}}@media print{body{background:white}main{max-width:none;padding:0}header,section{border:0;padding:12px 0;break-inside:avoid}.scroll{overflow:visible}table{font-size:9px;white-space:normal}.download,nav{display:none}}'''
    p = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E0推荐合理性与偏差来源分析</title><style>'+css+'</style></head><body><main>',
         '<header><h1>E0推荐合理性：需求本来集中，还是模型额外偏离？</h1><p>三个数据集 · 原SemanticConvE E0 · seed 2024 · 报告日期2026-11-25</p><h2>结论摘要</h2>']
    for ds in datasets:
        t = all_tables[ds]
        r = next(r for r in t['quality_summary'] if r['N'] == 10)
        c = {r['source']: r for r in t['concentration'] if r['N'] == 10}
        a = next(r for r in t['allocation'] if r['N'] == 10 and r['reference'] == 'rule' and r['epsilon'] == .01)
        p.append(f'<p><strong>{escape(ds)}：</strong>E0 Ada为{r["E0_Ada"]:.4f}，可达上限为{r["Ada_upper"]:.4f}，差距{r["Ada_regret"]:.4f}。'
                 f'E0推荐中{a["eligible_share"]:.1%}落在对应学生的联合需求近优门槛内；其余为门槛外推荐。'
                 f'最常被E0推荐的10道题占全部推荐位置的{c["E0"]["top10_items_mass"]:.1%}；规则参照自身最常推10题占比为{c["test_rule"]["top10_items_mass"]:.1%}。'
                 f'同测试群体需求曝光偏离DED为{r["E0_DED"]:.4f}。</p>')
    p.append('<p><strong>共同现象是少数题被泛推给不同需求的学生，不能统一归为历史热门题偏好。</strong>下面分别报告需求本身的集中性、模型额外集中及个体分配错位；高频组占比是否超出参照，需要按数据集判断。</p>')
    p += ['<p class="warning">这些结果定位固定教育状态与参照下的质量差距、曝光集中和分配错位；不是实际学习增益、因果效应或不公平比例。Ada最优与掌握+遗忘规则参照不是同一目标。边界容差0/0.01/0.02均完整报告。</p>',
          '<nav><a href="#definitions">如何判定</a>'+''.join(f'<a href="#{ds}">{escape(ds)}</a>' for ds in datasets)+'<a href="#sources">来源与明细</a></nav></header>',
          '<section id="definitions"><h2>先区分参照、现象与机制</h2><p><strong>Ada精确最优：</strong>使用原评价的两位小数掌握关系，对每题计算 1−|0.8−所需知识点掌握度乘积|，选最高N题。它只是当前状态下的Ada上限。</p>'
          '<p><strong>联合教育需求：</strong>复用正式数据中掌握与遗忘共同生成的全精度教育距离，按距离选Top-N。训练rec50、测试参照来自同一套既定规则，但学生群体不同。</p>'
          '<p><strong>最优/近优门槛：</strong>达到第N题同分门槛的替代题均算符合；近优允许Ada分数低于该门槛不超过ε，或联合距离高于门槛不超过ε。不同参照的ε单位不同，不应横向视为同等教育损失。门槛外不等于实际无益。</p>'
          '<p><strong>曝光差额：</strong>E0曝光占比减同测试群体规则占比。正差额总和等于DED。先看是否符合被推荐学生，再看群体曝光，防止把总量一致误认成分配正确。</p>'
          '<p><strong>头部组：</strong>只由训练学生确定：训练rec50频次与历史练习人数各取题库前20%阈值，包含正频率边界并列项，实际组大小可能超过20%。训练标签频率、历史热度、模型曝光是三个不同变量。</p>'
          '<p>全题库、无重复选题，Top-5至50，步长5；与原E0归档逐N核对。测试需求只用于本次离线诊断，不修改训练、不选择模型参数。</p></section>']
    for ds in datasets:
        t = all_tables[ds]
        top = [r for r in t['item_exposure'] if r['N'] == 10]
        c = [r for r in t['concentration'] if r['N'] == 10 or r['source'] == 'train_rec50']
        p += [f'<section id="{ds}"><h2>{escape(ds)}</h2><h3>一、教育质量还有多少可提升空间？</h3>',
              table([r for r in t['quality_summary'] if r['N'] in (5,10,50)],
                    ['N','E0_Ada','Ada_upper','Ada_regret','Ada_eligible_slot_share_eps0.00','Ada_eligible_slot_share_eps0.01','rule_eligible_slot_share_eps0.01','E0_DED']),
              '<p>“符合最优门槛占比”与整体Ada差距互补：前者回答推荐位置有多少符合，后者回答离最优平均差多大。不能仅凭题集重合度断言质量。</p>',
              '<h3>二、标签、群体需求和模型集中度分别如何？</h3>',
              table(c,['source','N','students','covered_items','ItemCoverage','ItemGini','top10_items_mass','label_head_mass','history_head_mass']),
              '<p class="note">训练rec50是实际监督分布；其N=50，不能与测试Top10直接作因果归因。训练规则Top10与测试规则Top10采用相同N、不同群体；E0与测试规则Top10才是同群体比较。Ada最优曝光只对应固定题号打破并列的一种最优实现，不是唯一最优分布。集中度变化本身不是公平证明。</p>',
              '<h3>三、需求偏离是总量问题，还是分给了不适合的学生？</h3>',
              table([r for r in t['allocation'] if r['N']==10],
                    ['reference','epsilon','eligible_share','other_student_only_share','no_student_demand_share']),
              '<p>三类推荐位置互斥且合计100%。“仅其他学生符合”表示该题在其他测试学生的参照池中，但对被推荐学生不达门槛；“无人符合”仅指当前N/ε门槛，不代表题目毫无学习价值。</p>',
              '<h3>四、哪些题被过度推荐，哪些需求被忽略？</h3>',
              '<img alt="同一测试群体中，每题规则需求曝光与E0曝光的比较；虚线为两者相等。" src="'+plot_exposure(root/ds,t['item_exposure'])+'">',
              '<p>每个点是一道习题；虚线上方表示E0曝光占比高于该规则参照，虚线下方表示低于参照。坐标均为百分比，横纵采用相同尺度。</p>',
              '<h4>曝光正差额最大的10道习题</h4>',
              table(sorted(top,key=lambda r:-r['E0_minus_rule_share'])[:10],
                    ['exercise','KCs','E0_exposure_count','test_rule_exposure_count','rule_near01_eligible_students','E0_own_rule_near01_eligible_count','train_rec50_frequency','train_history_users','E0_minus_rule_share']),
              '<h4>曝光负差额最大的10道习题</h4>',
              table(sorted(top,key=lambda r:r['E0_minus_rule_share'])[:10],
                    ['exercise','KCs','E0_exposure_count','test_rule_exposure_count','rule_near01_eligible_students','train_rec50_frequency','E0_minus_rule_share']),
              '<details><summary>知识点层面的正曝光差额（按每题知识点数分摊）</summary>',
              table(sorted([r for r in t['KC_exposure'] if r['N']==10],key=lambda r:-r['E0_minus_rule_share'])[:15],
                    ['KC','linked_items','E0_fractional_exposure','rule_fractional_exposure','E0_minus_rule_share']),'</details>',
              '<h3>五、高频偏好是否超出参照允许范围？</h3>',
              table([r for r in t['head_group_bounds'] if r['N']==10 and r['reference']=='rule'],
                    ['group','epsilon','group_items','E0_mass','reference_min_mass','reference_max_mass','excess_over_max_mass','students_above_own_max']),
              '<p>参照区间保留明显更优的题，仅在第N名附近的边界带内允许替换。ε=0的区间覆盖所有并列最优选择；ε&gt;0是声明的边界替换集合，不涵盖所有可能合理的推荐。超出上界支持该定义下的额外头部倾向；落在区间内不能证明个体分配正确。</p>',
              table([r for r in t['frequency_association'] if r['N'] in (5,10,50)],
                    ['N','train_test_rule_TV','E0_test_rule_TV','rec_frequency_vs_E0_mean_score_spearman','rec_frequency_vs_E0_mean_score_partial_rank','rec_frequency_vs_E0_exposure_partial_rank']),
              '<p>残差相关控制近优需求机会质量、平均教育距离、平均Ada、知识点数量、难度和区分度，采用秩变量的线性残差关联；不是完整非线性控制，也不是因果调整。两个TV距离不相加解释来源贡献。</p>',
              table(t['conditional_frequency'],['subset','students','student_support','pairs','CFP','pair_share_at_least_one_in_E0_top10']),
              '<p>CFP先学生内平均，再学生宏平均，同分计0.5。严格子集要求相同KC集合且难度/区分度差均≤0.1；仍不能保证所有教育因素相等。题对只覆盖部分学生和候选题，要结合触达实际Top10的比例解释。</p>',
              '<details><summary>全部Top-5至50教育质量与参照门槛</summary>',
              table(t['quality_summary'],['N','E0_Ada','Ada_upper','Ada_regret','Ada_eligible_slot_share_eps0.00','Ada_eligible_slot_share_eps0.01','rule_eligible_slot_share_eps0.01','E0_DED']),'</details></section>']
    p += ['<section><h2>不同数据集的偏离发生在哪里？</h2>']
    for ds in datasets:
        t = all_tables[ds]
        c = {r['source']:r for r in t['concentration'] if r['N']==10}
        group = next(r for r in t['head_group_bounds'] if r['N']==10 and r['reference']=='rule' and r['epsilon']==.01 and r['group']=='train_rec_head')
        a = next(r for r in t['allocation'] if r['N']==10 and r['reference']=='rule' and r['epsilon']==.01)
        strict = next(r for r in t['conditional_frequency'] if r['subset']=='same_KC_and_attributes')
        p.append(f'<h3>{escape(ds)}</h3><p>训练规则Top10 Gini为{c["train_rule"]["ItemGini"]:.4f}，测试规则为{c["test_rule"]["ItemGini"]:.4f}，E0为{c["E0"]["ItemGini"]:.4f}。'
                 f'测试规则覆盖{c["test_rule"]["covered_items"]}道题，E0覆盖{c["E0"]["covered_items"]}道题。需求本身存在集中性，但E0进一步缩小了实际触达范围。</p>')
        if group['excess_over_max_mass'] > TOL:
            p.append(f'<p>训练rec高频组获得E0曝光的{group["E0_mass"]:.2%}；在联合需求0.01边界替换参照中，最大占比为{group["reference_max_mass"]:.2%}，E0超出{100*group["excess_over_max_mass"]:.2f}个百分点。这支持该参照下存在额外高频组倾向，而不只是规则本来的集中。</p>')
        else:
            p.append(f'<p>训练rec高频组获得E0曝光的{group["E0_mass"]:.2%}，但联合需求0.01边界替换参照本身也允许达到{group["reference_max_mass"]:.2%}。因此不能用“推荐集中在高频组”证明不合理；需要看组内哪些题被重复泛推，以及是否符合对应学生。</p>')
        p.append(f'<p>全部推荐中{a["other_student_only_share"]:.2%}属于“对当前学生不达门槛、但对其他学生达门槛”的习题；只有{a["no_student_demand_share"]:.2%}落在所有测试学生的该需求门槛外。问题主要体现为分给谁，而不是这些习题完全没人需要。</p>')
        if strict['CFP'] is not None:
            p.append(f'<p>严格题对的高频题胜出比例为{strict["CFP"]:.2%}，但仅覆盖{strict["student_support"]:.2%}的学生，且只有{strict["pair_share_at_least_one_in_E0_top10"]:.2%}的题对至少一题进入E0 Top10。因此它支持候选评分中的高频优势，却不能单独解释全部实际Top10偏离。</p>')
    p += ['</section><section><h2>可以形成什么研究结论？</h2><p>训练标签集中说明监督分布具有集中性，但不直接说明其不合理；同测试群体E0相对需求参照的曝光偏离、额外集中及个体门槛外推荐，定位模型学习后出现的问题。若频率条件分析也显示高频优势，可以把“高频监督依赖”作为机制证据，而非仅凭Gini推断。</p>'
          '<p>本轮没有训练干预，因此不把需求分布差异或统计关联写成因果贡献百分比。教育参照依赖既有KT/遗忘状态、Q矩阵、目标0.8与历史末端快照；它不是实际学习增益的唯一答案。所有结论限于已有E0 seed2024。</p></section>',
          '<section id="sources"><h2>来源、复核与可下载明细</h2><p>复用当前项目正式数据与冻结E0分数，独立重算七项原指标，逐N核对归档；Ada精确上限另与20261109结果核对。原模型参数、旧实验结果与数据文件均未改动。</p>']
    source_note = {'files': source_files, 'analysis': 'scripts/analyze_e0_demand_alignment.py',
                   'helpers': 'e0_demand_audit.py', 'training': False, 'recommender_forward': False}
    write_json(root/'source_manifest.json', source_note)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*.csv')) + sorted(root.rglob('source_manifest.json')):
            z.write(path,path.relative_to(root).as_posix())
    p.append('<p><a class="download" download="E0需求对齐诊断明细.zip" href="data:application/zip;base64,'+
             base64.b64encode(archive.getvalue()).decode()+'">下载全部CSV与来源哈希</a></p>')
    p.append('<details><summary>计算口径与文件位置</summary><p>Ada：原test_triples中的两位小数掌握度；联合距离：正式全精度推荐距离。历史流行度只统计训练学生。CSV含全部N的逐学生、逐习题、逐知识点、分配类型、头部组界限与条件频率分析。</p><pre>'+escape(str(root))+'</pre><p>HTML内嵌图片及明细ZIP，无网络、外部字体、JavaScript或同目录文件依赖，可单独发送。</p></details></section></main></body></html>')
    (root/'实验结果.html').write_text('\n'.join(p),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--run-id', default=DEFAULT_RUN)
    args = parser.parse_args()
    datasets = list(dict.fromkeys(args.datasets.split(',')))
    if not datasets or any(ds not in DATASETS for ds in datasets):
        parser.error('Only the three formal datasets are accepted')
    if not args.run_id or args.run_id in ('.','..') or any(c in args.run_id for c in '/\\:<>"|?*'):
        parser.error('run-id must be a valid single directory name')
    root = ROOT/'runs/探索性实验'/args.run_id
    root.mkdir(parents=True,exist_ok=True)
    code_sources = {p.relative_to(ROOT).as_posix():sha256(p) for p in
                    [Path(__file__),ROOT/'e0_demand_audit.py',ROOT/'debias/context.py',ROOT/'debias/metrics.py',ROOT/'exploratory_bias/core.py']}
    contract = {'version':'e0_demand_alignment_v1','datasets':datasets,'top_ns':list(TOP_NS),
                'epsilons':list(EPSILONS),'seed':2024,'training':False,'code_hashes':code_sources}
    config = root/'analysis_config.json'
    if config.exists() and read_json(config) != contract:
        raise ValueError('An existing audit uses another contract; choose a new run-id')
    write_json(config,contract)
    tables, sources = {}, dict(code_sources)
    for ds in datasets:
        t, s = analyze(ds,root/ds)
        tables[ds] = t
        sources.update(s)
    # Recheck input integrity after all reads; never treat numeric drift as hash drift.
    for rel, expected in sources.items():
        if sha256(ROOT/rel) != expected:
            raise ValueError(f'Input changed during audit: {rel}')
    for key in ('quality_summary','concentration','head_group_bounds','allocation','frequency_association','conditional_frequency'):
        write_csv(root/f'all_datasets_{key}.csv',[r for ds in datasets for r in tables[ds][key]])
    build_report(root,datasets,tables,sources)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        commit = None
    write_json(root/'complete.json',{'completed_at_UTC':datetime.now(timezone.utc).isoformat(),
        'git_commit':commit,'contract_hash':digest(contract),'input_files':len(sources),
        'outputs':{p.relative_to(root).as_posix():sha256(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='complete.json'},
        'training':False,'recommender_forward':False,'optimizer_updates':0})
    print(f'Complete: {root / "实验结果.html"}',flush=True)


if __name__ == '__main__':
    main()
