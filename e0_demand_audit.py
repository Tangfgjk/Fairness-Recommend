"""Array-only diagnostics for a frozen recommender and fixed educational states."""
from itertools import combinations

import numpy as np

TOL = 1e-12


def validate_lists(lists, items):
    a = np.asarray(lists)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('Expected a two-dimensional integer recommendation array')
    if not a.size or (a < 0).any() or (a >= items).any():
        raise ValueError('Empty/out-of-catalog recommendation')
    if any(len(set(row.tolist())) != len(row) for row in a):
        raise ValueError('Repeated item inside a recommendation list')
    return a


def exposure(lists, items):
    a = validate_lists(lists, items)
    return np.bincount(a.ravel(), minlength=items)


def boundary_support(cost, n, epsilon=0.):
    """All items no worse than the Nth cost plus epsilon, including all ties."""
    x = np.asarray(cost, float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Finite student-by-item costs required')
    if not 1 <= n <= x.shape[1] or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError('Invalid N or epsilon')
    cutoff = np.partition(x, n - 1, axis=1)[:, n - 1]
    return x <= cutoff[:, None] + epsilon + TOL, cutoff


def group_bounds(cost, n, mask, epsilon=0.):
    """Exact marginal group-mass bounds over boundary-band alternative lists.

    Every item strictly below c_N-epsilon is mandatory. The remaining slots
    are filled without replacement from [c_N-epsilon, c_N+epsilon]. This
    bounds a declared family of alternatives, not every possible useful list.
    Different groups' extrema need not be attained by the same list.
    """
    x = np.asarray(cost, float)
    support, cutoff = boundary_support(x, n, epsilon)
    mask = np.asarray(mask, bool)
    if mask.shape != (x.shape[1],):
        raise ValueError('Group mask differs from catalog')
    core = x < cutoff[:, None] - epsilon - TOL
    band = support & ~core
    slots = n - core.sum(1)
    if (slots < 0).any() or (slots > band.sum(1)).any():
        raise ValueError('Boundary alternatives cannot fill N distinct items')
    core_group = core[:, mask].sum(1)
    band_group = band[:, mask].sum(1)
    band_other = band[:, ~mask].sum(1)
    low = core_group + np.maximum(0, slots - band_other)
    high = core_group + np.minimum(slots, band_group)
    return low / n, high / n


def quality_rows(ada, distance, chosen, uids, n, epsilons=(0., .01, .02)):
    """Per-student quality and tie-aware optimal/near-optimal slot support."""
    a, d = np.asarray(ada, float), np.asarray(distance, float)
    if a.shape != d.shape or not np.isfinite(a).all():
        raise ValueError('Educational matrices differ or contain nonfinite values')
    selected = validate_lists(chosen, a.shape[1])
    if selected.shape != (len(uids), n) or a.shape[0] != len(uids):
        raise ValueError('Student/list population differs')
    costs = -a
    oracle = np.argsort(costs, axis=1, kind='stable')[:, :n]
    ref = np.argsort(d, axis=1, kind='stable')[:, :n]
    optimal = np.take_along_axis(a, oracle, axis=1).mean(1)
    actual = np.take_along_axis(a, selected, axis=1).mean(1)
    regret = optimal - actual
    if (regret < -TOL).any():
        raise ValueError('Recommendation exceeds the exact Ada optimum')
    rows = []
    for i, uid in enumerate(uids):
        rows.append({'uid': int(uid), 'N': n, 'E0_Ada': float(actual[i]),
                     'Ada_upper': float(optimal[i]), 'Ada_regret': float(max(0., regret[i])),
                     'mean_education_distance': float(d[i, selected[i]].mean()),
                     'rule_mean_distance': float(d[i, ref[i]].mean()),
                     'Ada_exact_set_overlap': len(set(selected[i]) & set(oracle[i])) / n,
                     'rule_exact_set_overlap': len(set(selected[i]) & set(ref[i])) / n})
    for eps in epsilons:
        tag = f'{eps:.2f}'
        for label, cost in [('Ada', costs), ('rule', d)]:
            support, _ = boundary_support(cost, n, eps)
            selected_support = np.take_along_axis(support, selected, axis=1)
            for i, row in enumerate(rows):
                row[f'{label}_eligible_slot_share_eps{tag}'] = float(selected_support[i].mean())
                row[f'{label}_eligible_pool_eps{tag}'] = int(support[i].sum())
    return rows


def allocation_audit(lists, cost, n, epsilon=0.):
    """Separate per-student mismatch from any-reference-pool exposure."""
    support, _ = boundary_support(cost, n, epsilon)
    chosen = validate_lists(lists, support.shape[1])
    if chosen.shape != (support.shape[0], n):
        raise ValueError('Recommendation and demand populations differ')
    eligible = np.take_along_axis(support, chosen, axis=1)
    has_demand = support.any(0)[chosen]
    counts = {'eligible_slots': int(eligible.sum()),
              'other_student_only_slots': int((~eligible & has_demand).sum()),
              'no_student_demand_slots': int((~has_demand).sum()), 'total_slots': int(chosen.size)}
    if sum(counts[k] for k in ('eligible_slots', 'other_student_only_slots', 'no_student_demand_slots')) != chosen.size:
        raise ValueError('Allocation categories do not reconcile')
    return counts


def enumerate_group_bounds(cost, n, mask):
    """Brute-force exact-tie oracle for small synthetic test fixtures only."""
    cost = np.asarray(cost, float)
    possibilities = [(sum(mask[list(ix)]) / n, sum(cost[list(ix)]))
                     for ix in combinations(range(len(cost)), n)]
    best = min(v for _, v in possibilities)
    values = [v for v, loss in possibilities if abs(loss - best) <= TOL]
    return min(values), max(values)
