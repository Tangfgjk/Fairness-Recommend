"""Independent SciPy checks and exact-optimum boundary KC sensitivity audit."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.special import rel_entr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import DATASETS, read_json, sha256, write_json
from scripts.run_final_dropzero_three_seeds import dataset_config
from scripts.analyze_e0_paper_fig1 import write_csv
from scripts.analyze_model_need_alignment import RUN_ID


def main():
    out = ROOT/'runs/探索性实验'/RUN_ID
    receipt = read_json(out/'complete.json')
    for rel, h in receipt['outputs'].items():
        if sha256(out/rel) != h:
            raise ValueError('Output hash mismatch: '+rel)
    for rel, h in read_json(out/'source_manifest.json')['files'].items():
        p=Path(rel) if Path(rel).is_absolute() else ROOT/rel
        if sha256(p) != h:
            raise ValueError('Source hash mismatch: '+rel)
    with (out/'all_models_all_N.csv').open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    errors=[]; boundaries=[]
    for ds in DATASETS:
        cfg=dataset_config(ds); q=np.loadtxt(cfg.graph/'Q.txt',delimiter=',')
        w=q/q.sum(1,keepdims=True)
        with np.load(out/ds/'ranked_top50.npz',allow_pickle=False) as f:
            ranks={k:f[k] for k in f.files if k!='uids'};uids=f['uids']
        distance=np.asarray(read_json(cfg.graph/'stu2ex_recommend_full_precision.json'))[uids]
        sd=np.sort(distance,axis=1)
        for n in (10,50):
            tied=sd[:,n-1]==sd[:,n]
            changed=0
            for i in np.flatnonzero(tied):
                boundary=np.flatnonzero(distance[i]==sd[i,n-1])
                changed+=len({tuple(q[e]) for e in boundary})>1
            boundaries.append({'dataset':ds,'N':n,'students':len(uids),
                'exact_optimal_boundary_tied_students':int(tied.sum()),
                'students_whose_boundary_ties_have_different_KC_sets':int(changed),
                'rule_KC_profile_invariant_to_exact_boundary_ties':changed==0})
        for row in (r for r in rows if r['dataset']==ds):
            n=int(row['N']);a=ranks[row['model']][:,:n];b=ranks['Rule'][:,:n]
            # Independent categorical histograms: no production projection helper.
            rec=np.zeros((len(uids),q.shape[1]));ref=np.zeros_like(rec)
            for i in range(len(uids)):
                for e in a[i]:rec[i,np.flatnonzero(q[e])]+=1/q[e].sum()
                for e in b[i]:ref[i,np.flatnonzero(q[e])]+=1/q[e].sum()
            assert np.allclose(rec.sum(1),n,atol=1e-10,rtol=0)
            p0,p1=ref/n,rec/n;mid=(p0+p1)/2
            js=(rel_entr(p0,mid).sum(1)+rel_entr(p1,mid).sum(1))/(2*np.log(2))
            a0,a1=ref.sum(0)/(len(uids)*n),rec.sum(0)/(len(uids)*n);am=(a0+a1)/2
            pop=float((rel_entr(a0,am).sum()+rel_entr(a1,am).sum())/(2*np.log(2)))
            if not np.isfinite(js).all() or not np.isfinite(pop):
                raise ValueError('Independent information-divergence computation is nonfinite')
            tv=float(np.abs(ref.sum(0)-rec.sum(0)).sum()/(2*len(uids)*n))
            for key,value in [('JSD_need',float(js.mean())),('KC_JSD_population',pop),('KC_TV_population',tv)]:
                error=abs(value-float(row[key]));errors.append(error)
                if error>1e-10:raise ValueError('Independent calculation differs: '+key)
            if pop>js.mean()+1e-10:
                raise ValueError('Population JS exceeds personal mean: invalid aggregation')
            if tv>float(row['KC_TV_student'])+1e-10:
                raise ValueError('Population TV exceeds personal mean')
            assert float(row['distance_regret'])>=-1e-12
    write_csv(out/'rule_boundary_KC_sensitivity.csv',boundaries)
    write_json(out/'validation.json',{'source_complete_sha256':sha256(out/'complete.json'),
        'independent_reference':'SciPy rel_entr expression of base2 Jensen-Shannon divergence; independently looped Q counts',
        'summary_rows':len(rows),'independent_metric_cases':len(errors),'max_absolute_error':max(errors),
        'all_source_and_output_hashes_match':True,'all_rule_boundary_KC_profiles_invariant':all(
            r['rule_KC_profile_invariant_to_exact_boundary_ties'] for r in boundaries)})
    print('Independent checks passed:',len(rows),'rows;',len(errors),'metric cases; max error',max(errors))


if __name__=='__main__':
    main()
