"""Weighted descriptive mastery bins; no new recommendation metric or training."""
import numpy as np

EDGES=np.array([float(f'{i/10:.1f}') for i in range(11)])


def distribution(values,weights=None):
    x=np.asarray(values,float).ravel()
    w=np.ones_like(x) if weights is None else np.asarray(weights,float).ravel()
    if x.shape!=w.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0 or (x<0).any() or (x>1).any():
        raise ValueError('Finite mastery in [0,1] and aligned positive total weight required')
    positive=w>0;x,w=x[positive],w[positive]
    counts,_=np.histogram(x,bins=EDGES,weights=w)
    total=w.sum()
    if not np.isclose(counts.sum(),total,atol=1e-8,rtol=1e-12):raise ValueError('Mastery bins lost mass')
    order=np.argsort(x,kind='stable')
    median=x[order[np.searchsorted(np.cumsum(w[order]),total/2,side='left')]]
    def share(mask):return float(w[mask].sum()/total)
    stats={'total_weight':float(total),'associations':len(x),'mean':float(np.dot(x,w)/total),'weighted_median':float(median),
           'min':float(x.min()),'max':float(x.max()),'below_0p5_share':share(x<.5),
           'below_0p8_share':share(x<.8),'equal_0p8_share':share(x==.8),'above_0p8_share':share(x>.8),
           'at_least_0p8_share':share(x>=.8),'within_0p75_0p85_share':share((x>=.75)&(x<=.85)),
           'within_0p70_0p90_share':share((x>=.7)&(x<=.9))}
    return stats,counts/total,counts
