"""Statistics for paper-inspired historical-popularity diagnostics, not fitting."""
import numpy as np

LABELS = ('H', 'M', 'T')


def hmt_partition(popularity):
    p = np.asarray(popularity)
    if p.ndim != 1 or not len(p) or not np.issubdtype(p.dtype, np.integer) or (p < 0).any() or p.sum() <= 0:
        raise ValueError('Nonnegative integer historical counts with positive mass required')
    order = np.lexsort((np.arange(len(p)), -p))
    cumulative = np.cumsum(p[order], dtype=np.int64)
    total = int(cumulative[-1])
    # Exact integer ceilings avoid floating threshold errors at 20% and 80%.
    thresholds = [(total+4)//5, (4*total+4)//5]
    cuts, frequencies = [], []
    for threshold in thresholds:
        index = int(np.searchsorted(cumulative, threshold, side='left'))
        boundary_frequency = int(p[order[index]])
        cut = int(np.sum(p >= boundary_frequency))
        cuts.append(cut)
        frequencies.append(boundary_frequency)
    category = np.full(len(p), 2, dtype=np.int8)
    category[order[:cuts[1]]] = 1
    category[order[:cuts[0]]] = 0
    group_counts = np.bincount(category, minlength=3)
    mass = np.array([p[category==c].sum()/total for c in range(3)])
    if not np.isclose(mass.sum(), 1.) or not np.all(category[p==0] == 2):
        raise ValueError('H/M/T partition failed reconciliation')
    return {'order':order, 'category':category, 'cuts':cuts, 'boundary_frequencies':frequencies,
            'item_counts':group_counts, 'history_mass':mass,
            'three_nonempty_groups':bool(np.all(group_counts > 0))}


def category_profiles(history, category):
    h, c = np.asarray(history), np.asarray(category)
    if h.ndim != 2 or h.shape[1] != len(c) or not np.isin(c,(0,1,2)).all():
        raise ValueError('History/catalog/category mismatch')
    if not np.isfinite(h).all() or (h < 0).any() or (h.sum(1) <= 0).any():
        raise ValueError('Every included student needs finite nonempty history')
    counts = np.column_stack([h[:,c==j].sum(1) for j in range(3)])
    return counts/h.sum(1, keepdims=True)


def student_groups(profiles, uids):
    p, u = np.asarray(profiles), np.asarray(uids)
    if p.shape != (len(u),3) or len(u)<3 or len(set(u.tolist()))!=len(u) or not np.isfinite(p).all():
        raise ValueError('At least three unique students with finite profiles required')
    order = np.lexsort((u,-p[:,0]))
    chunks = np.array_split(order,3)
    group = np.empty(len(u), dtype=np.int8)
    for i, indices in enumerate(chunks):group[indices] = i
    ties = []
    for j, cut in enumerate(np.cumsum([len(c) for c in chunks])[:-1]):
        a,b = p[order[cut-1],0],p[order[cut],0]
        tied = bool(a == b)
        same = p[:,0] == a
        ties.append({'boundary':f'G{j+1}/G{j+2}', 'equal_at_boundary':tied,
                     'left_H_share':float(a),'right_H_share':float(b),
                     'boundary_tie_students':int(same.sum()) if tied else 0,
                     'boundary_tie_spans_groups':int(len(np.unique(group[same]))) if tied else 0})
    return group,ties


def recommendation_profiles(lists, category):
    a,c = np.asarray(lists),np.asarray(category)
    if a.ndim != 2 or not a.size or not np.issubdtype(a.dtype,np.integer) or (a<0).any() or (a>=len(c)).any():
        raise ValueError('Invalid recommendations')
    if not np.isin(c,(0,1,2)).all() or any(len(set(row.tolist()))!=len(row) for row in a):
        raise ValueError('Invalid categories or duplicate recommendations')
    return np.column_stack([(c[a]==j).mean(1) for j in range(3)])


def js_divergence(p,q):
    """JS divergence in bits, NOT its square-root distance."""
    p,q = np.asarray(p,float),np.asarray(q,float)
    if p.shape!=q.shape or p.ndim!=2 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('Finite aligned distributions required')
    if (p<0).any() or (q<0).any() or not np.allclose(p.sum(1),1,atol=1e-12,rtol=0) or not np.allclose(q.sum(1),1,atol=1e-12,rtol=0):
        raise ValueError('Distributions must be nonnegative and sum to one')
    m=(p+q)/2
    def kl(x):
        ratio=np.divide(x,m,out=np.ones_like(x),where=x>0)
        return (x*np.log2(ratio)).sum(1)
    result=(kl(p)+kl(q))/2
    if (result < -1e-12).any() or (result > 1+1e-12).any():raise ValueError('Invalid JS range')
    return np.clip(result,0,1)


def cumulative_curve(values, order):
    x,o=np.asarray(values,float),np.asarray(order)
    if x.ndim!=1 or o.shape!=x.shape or not np.array_equal(np.sort(o),np.arange(len(x))) or not np.isfinite(x).all() or (x<0).any() or x.sum()<=0:
        raise ValueError('Valid mass and a common catalog permutation required')
    return np.r_[0.,np.cumsum(x[o])/x.sum()]
