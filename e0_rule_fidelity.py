"""Pure statistics for E0's fidelity to the original joint recommendation rule."""
import numpy as np

TARGET = .8
TOL = 1e-12
ZONE_NAMES = ('low', 'near', 'high')


def joint_states(mastery, kc_forgetting, q):
    m, f, q = np.asarray(mastery, float), np.asarray(kc_forgetting, float), np.asarray(q)
    if m.ndim != 2 or f.shape != m.shape or q.ndim != 2 or m.shape[1] != q.shape[1]:
        raise ValueError('Student/KC/Q dimensions differ')
    if not np.isin(q, (0, 1)).all() or not (q.sum(1) > 0).all():
        raise ValueError('Each exercise needs a nonempty binary KC set')
    if not np.isfinite(m).all() or not np.isfinite(f).all() or (m < 0).any() or (m > 1).any() or (f < 0).any() or (f > 1).any():
        raise ValueError('Finite mastery/forgetting in [0,1] required')
    product = np.column_stack([np.prod(m[:, row > 0], axis=1) for row in q])
    average = np.clip(f @ q.T / q.sum(1)[None, :], 0., 1.)
    return product, average, np.hypot(TARGET-product, TARGET-average)


def validate_rank(rank, users, items):
    r = np.asarray(rank)
    if r.ndim != 2 or r.shape != (users, items) or not np.issubdtype(r.dtype, np.integer):
        raise ValueError('A complete integer ranking for each student is required')
    if not np.all(np.sort(r, axis=1) == np.arange(items)):
        raise ValueError('Ranking is not a permutation of the candidate catalog')
    return r


def tie_aware_overlap(cost, selected, n):
    """Maximum intersection with any exact optimal N-set, respecting core items.

    Merely counting every selected item below the Nth cutoff is insufficient:
    selecting two boundary ties must not compensate for missing a strict winner.
    """
    d, s = np.asarray(cost, float), np.asarray(selected)
    if d.ndim != 2 or s.shape[0] != d.shape[0] or s.shape[1] != n or not 1 <= n <= d.shape[1]:
        raise ValueError('Invalid costs, selection size or N')
    if not np.isfinite(d).all() or not np.issubdtype(s.dtype, np.integer) or (s < 0).any() or (s >= d.shape[1]).any():
        raise ValueError('Invalid cost or item IDs')
    if any(len(set(row.tolist())) != n for row in s):
        raise ValueError('Repeated exercise in selected list')
    cutoff = np.partition(d, n-1, axis=1)[:, n-1]
    core = d < cutoff[:, None]-TOL
    boundary = np.abs(d-cutoff[:, None]) <= TOL
    core_hits = np.take_along_axis(core, s, axis=1).sum(1)
    boundary_hits = np.take_along_axis(boundary, s, axis=1).sum(1)
    return (core_hits+np.minimum(boundary_hits, n-core.sum(1))) / n


def compare_rankings(distance, model_rank, uids, n, pool_size=50):
    d = np.asarray(distance, float)
    if d.ndim != 2 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError('Finite nonnegative joint distances required')
    rank = validate_rank(model_rank, len(uids), d.shape[1])
    if not 1 <= n <= pool_size <= d.shape[1]:
        raise ValueError('Require N <= pool size <= catalog size')
    rule = np.argsort(d, axis=1, kind='stable')
    chosen = rank[:, :n]
    positions = np.argsort(rule, axis=1)
    selected_positions = np.take_along_axis(positions, chosen, axis=1)
    exact = (selected_positions < n).mean(1)
    in_pool = (selected_positions < pool_size).mean(1)
    tie_overlap = tie_aware_overlap(d, chosen, n)
    pool_cutoff = np.take_along_axis(d, rule[:, pool_size-1:pool_size], axis=1)
    d_model = np.take_along_axis(d, chosen, axis=1)
    d_rule = np.take_along_axis(d, rule[:, :n], axis=1)
    pool_tie_membership = (d_model <= pool_cutoff+TOL).mean(1)
    gap = d_model.mean(1)-d_rule.mean(1)
    if (gap < -TOL).any():
        raise ValueError('Model beats the exact joint-distance optimum')
    rows = []
    for i, uid in enumerate(uids):
        rows.append({'uid': int(uid), 'N': n, 'overlap_count': int(round(exact[i]*n)),
                     'overlap_share': float(exact[i]), 'tie_aware_overlap_share': float(tie_overlap[i]),
                     'in_rule_top50_share': float(in_pool[i]), 'in_rule_top50_tie_share': float(pool_tie_membership[i]),
                     'in_rule_top50_not_topN_share': float(in_pool[i]-exact[i]),
                     'outside_rule_top50_share': float(1-in_pool[i]),
                     'rule_distance_mean': float(d_rule[i].mean()), 'E0_distance_mean': float(d_model[i].mean()),
                     'distance_gap': float(max(0., gap[i]))})
    return rows


def summarize_values(values, prefix):
    x = np.asarray(values, float).ravel()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Nonempty finite values required')
    out = {prefix+'_mean': float(x.mean()), prefix+'_median': float(np.median(x)),
           prefix+'_std_population': float(x.std(ddof=0)), prefix+'_min': float(x.min()), prefix+'_max': float(x.max())}
    out.update({prefix+f'_q{p:02}': float(np.quantile(x, p/100)) for p in (5,25,75,95)})
    return out


def state_distribution(mastery, forgetting, distance):
    m, f, d = [np.asarray(v, float).ravel() for v in (mastery, forgetting, distance)]
    if m.shape != f.shape or m.shape != d.shape:
        raise ValueError('Selected states and distances differ')
    out = {'slots': len(m), **summarize_values(m, 'mastery'), **summarize_values(f, 'forgetting'),
           **summarize_values(d, 'distance'),
           'mastery_signed_offset': float((m-TARGET).mean()), 'forgetting_signed_offset': float((f-TARGET).mean()),
           'mastery_abs_offset': float(np.abs(m-TARGET).mean()), 'forgetting_abs_offset': float(np.abs(f-TARGET).mean()),
           'mastery_squared_offset': float(np.square(m-TARGET).mean()),
           'forgetting_squared_offset': float(np.square(f-TARGET).mean())}
    for band in (.05, .10):
        a, b = np.abs(m-TARGET) <= band+TOL, np.abs(f-TARGET) <= band+TOL
        out.update({f'mastery_within_{band:.2f}': float(a.mean()), f'forgetting_within_{band:.2f}': float(b.mean()),
                    f'both_within_{band:.2f}': float((a & b).mean())})
    if abs(out['mastery_squared_offset']+out['forgetting_squared_offset']-np.square(d).mean()) > 1e-10:
        raise ValueError('Selected coordinates do not reproduce original squared distances')
    return out


def regions(mastery, forgetting, band=.05):
    """Nine descriptive regions centered on (0.8,0.8); not quality labels."""
    m, f = np.asarray(mastery, float).ravel(), np.asarray(forgetting, float).ravel()
    if m.shape != f.shape or not len(m) or not 0 < band < .2:
        raise ValueError('Invalid states or band')
    a = np.where(m < TARGET-band-TOL, 0, np.where(m > TARGET+band+TOL, 2, 1))
    b = np.where(f < TARGET-band-TOL, 0, np.where(f > TARGET+band+TOL, 2, 1))
    return [{'mastery_region': ZONE_NAMES[i], 'forgetting_region': ZONE_NAMES[j],
             'slots': int(((a==i)&(b==j)).sum()), 'share': float(((a==i)&(b==j)).mean())}
            for i in range(3) for j in range(3)]
