"""Pure statistics shared by the six frozen-artifact diagnostics."""
from dataclasses import dataclass, asdict
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class Settings:
    seed: int = 2024
    diagnostic_seed: int = 20261027
    top_ns: tuple = tuple(range(5, 51, 5))
    bootstrap_repeats: int = 200
    bootstrap_ns: tuple = (5, 10, 50)
    near_epsilons: tuple = (0., .01, .02)
    alternative_repeats: int = 20
    head_fraction: float = .20
    distance_gap: float = .02
    mastery_gap: float = .05
    forgetting_gap: float = .05
    item_attribute_gap: float = .10

    def validate(self):
        if self.seed != 2024 or self.bootstrap_repeats < 2 or self.alternative_repeats < 1:
            raise ValueError('Seed2024 artifacts and at least two bootstrap draws required')
        if not 0 < self.head_fraction < 1 or any(not np.isfinite(e) or e < 0 for e in self.near_epsilons):
            raise ValueError('Invalid head fraction/near-optimal tolerance')
        if self.top_ns != tuple(range(5,51,5)) or self.bootstrap_ns != (5,10,50):
            raise ValueError('Diagnostics require the fixed Top5..50 protocol')
        return asdict(self)


def csv_file(path, rows, columns=None):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=columns or list(dict.fromkeys(k for r in rows for k in r))
    if not columns:columns=['status']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for row in rows:
            w.writerow({k:('' if v is None else v) for k,v in row.items()})


def ranking(scores):
    x=np.asarray(scores)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Finite score matrix required')
    return np.argsort(-x,axis=1,kind='stable')


def counts(top, items):
    return np.bincount(np.asarray(top,dtype=int).ravel(),minlength=items)


def gini(values):
    x=np.sort(np.asarray(values,dtype=float))
    if not len(x) or x.sum()==0:return 0.
    return float(2*np.dot(np.arange(1,len(x)+1),x)/(len(x)*x.sum())-(len(x)+1)/len(x))


def probability(values):
    x=np.asarray(values,dtype=float)
    if (x<0).any() or not np.isfinite(x).all() or x.sum()<=0:
        raise ValueError('Nonnegative counts with positive mass required')
    return x/x.sum()


def tv(a,b):return float(np.abs(probability(a)-probability(b)).sum()/2)


def head_mask(values, fraction=.2):
    """Top ceil(fraction*catalog), expanded to include all boundary-frequency ties.

    Zero-frequency items are excluded even if the boundary lands at zero.
    Report actual group size; the group is not forced to be exactly 20%.
    """
    x=np.asarray(values);k=max(1,int(np.ceil(fraction*len(x))))
    threshold=np.sort(x)[::-1][k-1]
    return (x>=threshold)&(x>0)


def concentration(values, q=None):
    x=np.asarray(values,dtype=float);p=probability(x)
    order=np.sort(p)[::-1]
    result={'Gini':gini(x),'Coverage':float(np.mean(x>0)),
            'ZeroShare':float(np.mean(x==0)),
            'Top10PctMass':float(order[:max(1,int(np.ceil(.1*len(x))))].sum()),
            'Top20PctMass':float(order[:max(1,int(np.ceil(.2*len(x))))].sum()),
            'HHI':float(np.square(p).sum()),
            'NormalizedEntropy':float(-(p[p>0]*np.log(p[p>0])).sum()/np.log(len(p))) if len(p)>1 else 0.}
    if q is not None:
        frac=q/q.sum(1,keepdims=True);kc=x@frac;active=q.sum(0)>0
        result.update(KCGini=gini(kc[active]),KCCoverage=float(np.mean(kc[active]>0)))
    return result


def corr(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():return None
    a,b=rankdata(a),rankdata(b)
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def partial_rank_corr(a,b,controls):
    """Linear residual association of ranked variables, not causal adjustment."""
    a,b=rankdata(a),rankdata(b);c=np.asarray(controls,dtype=float)
    if c.ndim==1:c=c[:,None]
    if not np.isfinite(c).all():raise ValueError('Nonfinite controls')
    c=np.column_stack([np.ones(len(a))]+[rankdata(c[:,i]) for i in range(c.shape[1])])
    if len(a)<=np.linalg.matrix_rank(c)+2:return None
    a=a-c@np.linalg.lstsq(c,a,rcond=None)[0];b=b-c@np.linalg.lstsq(c,b,rcond=None)[0]
    if np.std(a)<1e-10 or np.std(b)<1e-10:return None
    return float(np.corrcoef(a,b)[0,1])


def products(mastery,q):
    return np.column_stack([np.prod(mastery[:,row>0],axis=1) for row in q])


def interval(values):
    x=np.asarray(values,dtype=float)
    return {'CI95_low':float(np.quantile(x,.025)),'CI95_high':float(np.quantile(x,.975))}


def mean_interval(values,repeats,seed):
    x=np.asarray(values,dtype=float)
    if not len(x):return {'mean':None,'CI95_low':None,'CI95_high':None}
    ix=np.random.default_rng(seed).integers(0,len(x),size=(repeats,len(x)))
    return {'mean':float(x.mean()),**interval(x[ix].mean(1))}


def tertiles(training, values):
    cut=np.quantile(np.asarray(training,dtype=float),[1/3,2/3])
    labels=np.where(values<=cut[0],'low',np.where(values<=cut[1],'middle','high'))
    return labels,cut.tolist()


def exposure_summary(top, rule_top, q, label_head, history_head):
    x=counts(top,len(q));ref=counts(rule_top,len(q));p=probability(x);r=probability(ref)
    sets=[frozenset(v) for v in top]
    distances=[1-len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[:i]]
    return {**concentration(x,q),'DED':tv(x,ref),
            'LabelHeadMass':float(p[label_head].sum()),
            'HistoryHeadMass':float(p[history_head].sum()),
            'ExcessLabelHeadMass':float((p-r)[label_head].sum()),
            'ExcessHistoryHeadMass':float((p-r)[history_head].sum()),
            'UniqueOrderedRatio':len({tuple(v) for v in top})/len(top),
            'UniqueSetRatio':len(set(sets))/len(top),
            'ListJaccardDistance':float(np.mean(distances)) if distances else 0.}


def paired_exposure_ci(a,b,rule,items,head,repeats,seed):
    """Resample paired STUDENTS; recompute model and rule exposure in every draw."""
    rng=np.random.default_rng(seed);results=[]
    for _ in range(repeats):
        ix=rng.integers(0,len(a),len(a))
        ca,cb,cr=[counts(x[ix],items) for x in (a,b,rule)]
        results.append([gini(ca)-gini(cb),tv(ca,cr)-tv(cb,cr),
                        float((probability(ca)-probability(cb))[head].sum())])
    return {key:interval(np.asarray(results)[:,i]) for i,key in enumerate(
        ['Gini_delta','DED_delta','LabelHeadMass_delta'])}


def stable_alternative(distance,n,epsilon,rng):
    """Keep clear winners, sample only within the preset distance boundary band."""
    d=np.asarray(distance);boundary=np.sort(d,kind='stable')[n-1]
    core=np.flatnonzero(d<boundary-epsilon)
    band=np.flatnonzero((d>=boundary-epsilon)&(d<=boundary+epsilon))
    chosen=np.r_[core,rng.choice(band,n-len(core),replace=False)]
    return chosen[np.argsort(d[chosen],kind='stable')]


def risk(delta,budget):
    x=np.asarray(delta,dtype=float);loss=np.maximum(-x,0)
    if not len(x):return {}
    return {'mean_delta':float(x.mean()),'individual_budget_exceed_rate':float(np.mean(x < -budget)),
            'HarmRate_gt_001':float(np.mean(x < -.01)),
            'Worst10PercentLoss':float(np.sort(loss)[-max(1,int(np.ceil(.1*len(x)))):].mean()),
            'MaxLoss':float(loss.max()),'population_budget_pass':bool(x.mean()>=-budget-1e-12)}
