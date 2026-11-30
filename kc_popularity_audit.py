"""Project frozen exercise rankings to knowledge concepts without double mass."""
import numpy as np


def projection(q, fractional=True):
    q=np.asarray(q,float)
    if q.ndim!=2 or not np.isfinite(q).all() or not np.isin(q,[0,1]).all() or (q.sum(1)==0).any():
        raise ValueError('Binary Q with at least one concept per exercise required')
    return q/q.sum(1,keepdims=True) if fractional else q.copy()


def mass_partition(popularity):
    """20/60/20 historical mass, whole float-frequency ties, ID order inside ties."""
    p=np.asarray(popularity,float)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or p.sum()<=0:
        raise ValueError('Finite nonnegative positive total popularity required')
    ordered=np.lexsort((np.arange(len(p)),-p))
    blocks=[]
    i=0
    while i<len(p):
        j=i+1
        while j<len(p) and np.isclose(p[ordered[j]],p[ordered[i]],atol=1e-10,rtol=1e-12):j+=1
        blocks.append(np.sort(ordered[i:j]))
        i=j
    order=np.concatenate(blocks)
    ends=np.cumsum([len(b) for b in blocks])
    cumulative=np.cumsum(p[order])
    cuts=[]
    tolerance=max(1e-10,1e-12*p.sum())
    for fraction in (.2,.8):
        index=int(np.flatnonzero(cumulative>=fraction*p.sum()-tolerance)[0])
        cut=int(ends[np.searchsorted(ends,index+1)])
        cuts.append(cut)
    cat=np.full(len(p),2,dtype=np.int8)
    cat[order[:cuts[1]]]=1
    cat[order[:cuts[0]]]=0
    return {'category':cat,'order':order,'cuts':cuts,'counts':np.bincount(cat,minlength=3),
            'mass':np.array([p[cat==j].sum()/p.sum() for j in range(3)]),
            'boundary_popularity':[float(p[order[c-1]]) for c in cuts],
            'ties_atol':1e-10,'ties_rtol':1e-12,'mass_threshold_tolerance':float(tolerance)}


def list_exposure(lists, weights):
    a=np.asarray(lists)
    w=np.asarray(weights,float)
    if a.ndim!=2 or not np.issubdtype(a.dtype,np.integer) or (a<0).any() or (a>=len(w)).any():
        raise ValueError('Invalid exercise list')
    if any(len(set(row))!=len(row) for row in a):raise ValueError('Repeated exercise in list')
    return w[a].sum(axis=1)


def probabilities(counts):
    x=np.asarray(counts,float)
    if x.ndim!=2 or not np.isfinite(x).all() or (x<0).any() or (x.sum(1)<=0).any():
        raise ValueError('Every student requires positive finite mass')
    return x/x.sum(1,keepdims=True)


def row_tv(a,b):
    return np.abs(probabilities(a)-probabilities(b)).sum(1)/2


def set_overlap(a,b):
    a,b=np.asarray(a)>0,np.asarray(b)>0
    if a.shape!=b.shape or a.ndim!=2 or (~a.any(1)).any() or (~b.any(1)).any():
        raise ValueError('Nonempty aligned knowledge sets required')
    common=(a&b).sum(1)
    return common/b.sum(1),common/(a|b).sum(1)
