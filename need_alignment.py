"""Frozen-ranking educational-need diagnostics; no model or inference code."""
import numpy as np

from debias.metrics import gini, novelty_set, total_variation
from e0_rule_fidelity import tie_aware_overlap
from kc_popularity_audit import list_exposure, projection, row_tv, set_overlap
from knowledge_calibration import reference_jsd
from paper_popularity import js_divergence


def score_ranking(records, uids, items):
    """Accept the two archived JSON formats; reject duplicates and nonfinite rows."""
    lookup = {}
    for record in records:
        if isinstance(record, dict):
            uid, values = record['uid'], record['scores']
        else:
            uid, values = record
        uid = int(str(uid).removeprefix('uid'))
        if uid in lookup:
            raise ValueError('Duplicate score UID')
        lookup[uid] = values
    if set(lookup) != set(map(int, uids)):
        raise ValueError('Score cohort differs')
    scores = np.asarray([lookup[int(u)] for u in uids], float)
    if scores.shape != (len(uids), items) or not np.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    return scores, np.argsort(-scores, axis=1, kind='stable')[:, :50]


def tie_audit(scores, n):
    """Exact ties spanning a Top-N boundary; tiny differences remain ordered."""
    a = np.sort(np.asarray(scores, float), axis=1)[:, ::-1]
    return {
        'constant_score_student_share': float(np.mean(a[:, 0] == a[:, -1])),
        'boundary_tied_student_share': float(np.mean(a[:, n-1] == a[:, n])),
        'mean_boundary_tie_count': float(np.mean((a == a[:, n-1:n]).sum(1))),
    }


def evaluate_ranking(rank, rule, q, distance, ada_values, correct, uids, n,
                     history=None, wrong=None):
    """Student macro diagnostics and population exposure on the same KC support."""
    w = projection(q)
    selected, target = rank[:, :n], rule[:, :n]
    exposure, need = list_exposure(selected, w), list_exposure(target, w)
    js, valid = reference_jsd(need, exposure)
    if not valid.all() or not np.allclose(exposure.sum(1), n):
        raise ValueError('Invalid reference or recommendation mass')
    tv = row_tv(need, exposure)
    recovery, kj = set_overlap(exposure, need)
    positions = np.argsort(np.argsort(distance, axis=1, kind='stable'), axis=1)
    chosen_positions = np.take_along_axis(positions, selected, axis=1)
    costs = np.take_along_axis(distance, selected, axis=1).mean(1)
    target_costs = np.take_along_axis(distance, target, axis=1).mean(1)
    regrets = costs - target_costs
    if np.min(regrets) < -1e-12:
        raise ValueError('Recommendation beats original distance optimum')
    ada = np.take_along_axis(ada_values, selected, axis=1).mean(1)
    nov = np.array([novelty_set(np.flatnonzero(exposure[i]), correct[int(u)])
                    for i, u in enumerate(uids)])
    e = np.bincount(selected.ravel(), minlength=len(q))
    r = np.bincount(target.ravel(), minlength=len(q))
    kc, kr = exposure.sum(0), need.sum(0)
    active = q.sum(0) > 0
    summary = {
        'Ada': float(ada.mean()), 'KG4Ex-NOV-Set': float(nov.mean()),
        'JSD_need': float(js.mean()), 'JSD_need_median': float(np.median(js)),
        'JSD_need_p90': float(np.quantile(js, .9)),
        'student_share_JSD_gt_0p5': float(np.mean(js > .5)),
        'KC_TV_student': float(tv.mean()),
        'KC_JSD_population': float(js_divergence((kr / kr.sum())[None], (kc / kc.sum())[None])[0]),
        'KC_TV_population': total_variation(kr, kc),
        'ItemGini': gini(e), 'KCGini': gini(kc[active]),
        'ItemCoverage': float(np.mean(e > 0)),
        'KCCoverage': float(np.mean(kc[active] > 0)),
        'covered_items': int(np.count_nonzero(e)),
        'covered_KCs': int(np.count_nonzero(kc[active])),
        'DED': total_variation(e, r),
        'Item_rule_overlap': float(np.mean(chosen_positions < n)),
        'Item_rule_overlap_tie_aware': float(tie_aware_overlap(distance, selected, n).mean()),
        'Item_in_rule_top50': float(np.mean(chosen_positions < 50)),
        'KC_rule_recovery': float(recovery.mean()), 'KC_set_Jaccard': float(kj.mean()),
        'rule_distance': float(target_costs.mean()), 'model_distance': float(costs.mean()),
        'distance_regret': float(regrets.mean()),
    }
    per_user = [dict(uid=int(u), JSD_need=float(js[i]), KC_TV=float(tv[i]),
                     KC_rule_recovery=float(recovery[i]), KC_set_Jaccard=float(kj[i]),
                     Ada=float(ada[i]), **{'KG4Ex-NOV-Set': float(nov[i])},
                     Item_rule_overlap=float(np.mean(chosen_positions[i] < n)),
                     Item_in_rule_top50=float(np.mean(chosen_positions[i] < 50)),
                     model_distance=float(costs[i]), rule_distance=float(target_costs[i]),
                     distance_regret=float(regrets[i])) for i, u in enumerate(uids)]
    for name, reference in [('history', history), ('wrong', wrong)]:
        if reference is None:
            continue
        values, eligible = reference_jsd(reference, exposure)
        summary['JSD_' + name] = float(values[eligible].mean())
        summary[name + '_eligible_students'] = int(eligible.sum())
        for i, row in enumerate(per_user):
            row['JSD_' + name] = float(values[i]) if eligible[i] else None
    return summary, per_user, exposure
