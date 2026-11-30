"""Student-level full-KC calibration. This is not H/M/T popularity UPD."""
import numpy as np
from paper_popularity import js_divergence


def reference_jsd(reference_counts,recommended_counts):
    """Return JS divergence in bits and eligibility; empty reference stays NaN."""
    p,q=np.asarray(reference_counts,float),np.asarray(recommended_counts,float)
    if p.ndim!=2 or p.shape!=q.shape or not np.isfinite(p).all() or not np.isfinite(q).all() or (p<0).any() or (q<0).any():
        raise ValueError('Finite aligned nonnegative student-by-KC counts required')
    if (q.sum(1)<=0).any():raise ValueError('Every recommendation requires positive KC mass')
    valid=p.sum(1)>0
    values=np.full(len(p),np.nan)
    if valid.any():
        values[valid]=js_divergence(p[valid]/p[valid].sum(1,keepdims=True),q[valid]/q[valid].sum(1,keepdims=True))
    return values,valid


def macro_summary(values,valid):
    values,valid=np.asarray(values),np.asarray(valid,bool)
    if values.shape!=valid.shape or values.ndim!=1 or not np.isfinite(values[valid]).all():raise ValueError('Invalid valid-user vector')
    return {'mean':float(values[valid].mean()) if valid.any() else None,
            'eligible_students':int(valid.sum()),'excluded_students':int((~valid).sum())}
