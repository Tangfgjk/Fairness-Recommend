"""Read-only Eedi result analysis; independently recompute ranking metrics."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np

from debias.io import read_json,write_json,sha256
from debias.prepare import prepared
from debias.context import load_scores
from metapath_graph.experiment import verify_complete

RUN=ROOT/'runs/metapath_compgcn_seed2024_20261122/Eedi'
OUT=ROOT/'runs/探索性实验/metapath_Eedi_seed2024_20261124'
NS=tuple(range(5,51,5))
KEYS=('Ada','KG4Ex-NOV-Set','DED','ItemGini','KCGini','ItemCoverage','KCCoverage','UniqueSetRatio','ListJaccardDistance')
LOWER={'DED','ItemGini','KCGini'}


def csv_file(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def independent_metrics(ctx,scores):
    """Pair-difference Gini and direct per-student sets, not evaluate() reuse."""
    assert scores.shape==(len(ctx.test),len(ctx.q)) and np.isfinite(scores).all()
    assert np.all(ctx.q.sum(1)==1),'This verification explicitly assumes Eedi single-KC items'
    ranking=np.argsort(-scores,axis=1,kind='stable')
    concepts=ctx.q.argmax(1)
    rules=np.array([ctx.rule(int(u),50) for u in ctx.test])
    mastery=np.array([[ctx.ada_mastery[int(u)][int(k)] for k in range(ctx.q.shape[1])] for u in ctx.test])
    metrics={};per_user=[]
    def gini(values):
        values=np.asarray(values,dtype=float)
        return float(np.abs(values[:,None]-values[None,:]).sum()/(2*len(values)*values.sum()))
    for n in NS:
        selected=ranking[:,:n]
        exposure=np.bincount(selected.ravel(),minlength=len(ctx.q))
        target=np.bincount(rules[:,:n].ravel(),minlength=len(ctx.q))
        kc_exposure=np.bincount(concepts,weights=exposure,minlength=ctx.q.shape[1])
        sets=[set(row.tolist()) for row in selected]
        user_rows=[]
        for i,uid in enumerate(ctx.test):
            k=set(concepts[selected[i]].tolist());correct=set(ctx.correct[int(uid)])
            ada=float(np.mean(1-np.abs(.8-mastery[i,concepts[selected[i]]])))
            nov=1-len(k&correct)/len(k|correct)
            row={'uid':int(uid),'N':n,'Ada':ada,'KG4Ex-NOV-Set':nov}
            user_rows.append(row);per_user.append(row)
        metrics[str(n)]={'Ada':float(np.mean([v['Ada'] for v in user_rows])),
            'KG4Ex-NOV-Set':float(np.mean([v['KG4Ex-NOV-Set'] for v in user_rows])),
            'DED':float(np.abs(exposure/exposure.sum()-target/target.sum()).sum()/2),
            'ItemGini':gini(exposure),'KCGini':gini(kc_exposure),
            'ItemCoverage':float((exposure>0).mean()),'KCCoverage':float((kc_exposure>0).mean()),
            'UniqueSetRatio':len(set(map(frozenset,sets)))/len(sets),
            'ListJaccardDistance':float(np.mean([1-len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[:i]])),
            'items_exposed':int((exposure>0).sum()),'KCs_exposed':int((kc_exposure>0).sum())}
    return metrics,per_user,ranking


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ctx,_,_=prepared('Eedi')
    models={};configs={};sources={};recompute={};weights={};masks={};support={};training={}
    e0_file=ROOT/'runs/merit_frequency_20261022/Eedi/E0/seed2024/uid_ex_scores.json'
    e0_metrics,e0_users,e0_rank=independent_metrics(ctx,load_scores(e0_file,ctx))
    models['E0']={'top_n':e0_metrics,'per_user':e0_users}
    sources[e0_file.relative_to(ROOT).as_posix()]=sha256(e0_file)
    shared=[];graphs=[];sampling=[];all_ranks={'E0':e0_rank}
    for arm in ('MP0','MP1','MP2'):
        folder=RUN/arm/'seed2024'
        assert verify_complete(folder),arm
        record=read_json(folder/'metrics.json');cfg=read_json(folder/'run_config.json')
        assert cfg['E0_sha256']==sha256(e0_file)
        assert record['context_hash']==ctx.fingerprint
        assert record['test_users']==234 and record['candidate_exercises']==948 and record['candidate_KCs']==57
        configs[arm]=cfg
        scores=np.load(folder/'logits.npy',allow_pickle=False)
        checked,users,rank=independent_metrics(ctx,scores)
        all_ranks[arm]=rank
        error=max(abs(checked[str(n)][k]-record['top_n'][str(n)][k]) for n in NS for k in KEYS)
        assert error<1e-11,(arm,error)
        for row,uid in zip(record['ranked_top50'],ctx.test):
            assert row['uid']==int(uid)
            i=int(np.where(ctx.test==uid)[0][0])
            np.testing.assert_array_equal(row['exercises'],rank[i,:50])
        for n in NS:
            for key in ('Ada','KG4Ex-NOV-Set'):
                assert abs(record['top_n'][str(n)][f'{key}_delta_vs_E0']-(checked[str(n)][key]-e0_metrics[str(n)][key]))<1e-11
            record['top_n'][str(n)].update({k:checked[str(n)][k] for k in ('items_exposed','KCs_exposed')})
        models[arm]=record;recompute[arm]={'max_metric_error':error,'ranking_matches':True}
        init=read_json(folder/'initialization.json')
        shared.append(init['shared_state_sha256']);graphs.append(init['graph_sha256'])
        epoch=[read_json(folder/'epochs'/f'{i:03d}.json') for i in range(1,26)]
        sampling.append([r['sampling_sha256'] for r in epoch])
        training[arm]={'last_loss':epoch[-1]['loss'],'loss_trace':[{'epoch':r['epoch'],'loss':r['loss']} for r in epoch],
                       'training_hours':sum(r['training_seconds'] for r in epoch)/3600}
        diag=read_json(folder/'diagnostics.json')
        support[arm]=diag['full_test_support'];masks[arm]=diag['path_masks']
        with np.load(folder/'path_weights.npz',allow_pickle=False) as archive:
            w=archive['weights'];valid=archive['valid'];uids=archive['uids']
            np.testing.assert_array_equal(uids,ctx.test)
            if arm!='MP0':
                np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
                assert np.all(w[~valid]==0)
                with np.load(folder/'path_support.npz',allow_pickle=False) as path_counts:
                    np.testing.assert_array_equal(path_counts['uids'],uids)
                    np.testing.assert_array_equal(path_counts['student_instance_counts']>0,valid)
                weights[arm]={'mean':w.mean(0).tolist(),'std':w.std(0).tolist(),
                    'dominant_counts':np.bincount(w.argmax(1),minlength=4).tolist() if arm=='MP2' else None,
                    'P4_greater_than_half':int((w[:,3]>.5).sum()),'groups':diag['weights']['groups']}
        for name in ('complete.json','run_config.json','initialization.json','logits.npy','metrics.json','diagnostics.json','path_weights.npz','path_support.npz'):
            p=folder/name;sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    assert len(set(shared))==len(set(graphs))==1
    assert all(s==sampling[0] for s in sampling)
    common=[{k:v for k,v in cfg.items() if k!='arm'} for cfg in configs.values()]
    assert all(c==common[0] for c in common)
    full_rows=[]
    for arm,model in models.items():
        for n in NS:full_rows.append({'model':arm,'N':n,**{k:model['top_n'][str(n)][k] for k in (*KEYS,'items_exposed','KCs_exposed')}})
    comparisons={};delta_rows=[];risk_rows=[]
    for arm,base in [('MP0','E0'),('MP1','E0'),('MP2','E0'),('MP1','MP0'),('MP2','MP0'),('MP2','MP1')]:
        name=f'{arm}_minus_{base}'
        deltas={k:[models[arm]['top_n'][str(n)][k]-models[base]['top_n'][str(n)][k] for n in NS] for k in KEYS}
        comparisons[name]={k:{'min_delta':min(v),'max_delta':max(v),
            'improved_N':[n for n,d in zip(NS,v) if d*(-1 if k in LOWER else 1)>1e-12]} for k,v in deltas.items()}
        quality_N=[]
        refs={(r['uid'],r['N']):r for r in models[base]['per_user']}
        for i,n in enumerate(NS):
            passed=deltas['Ada'][i]>=-.01-1e-12 and deltas['KG4Ex-NOV-Set'][i]>=-.03-1e-12
            if passed:quality_N.append(n)
            delta_rows.append({'comparison':name,'N':n,**{k:v[i] for k,v in deltas.items()},'quality_budget_pass':passed})
            rows=[r for r in models[arm]['per_user'] if r['N']==n]
            a=np.array([r['Ada']-refs[r['uid'],n]['Ada'] for r in rows])
            b=np.array([r['KG4Ex-NOV-Set']-refs[r['uid'],n]['KG4Ex-NOV-Set'] for r in rows])
            risk_rows.append({'comparison':name,'N':n,'users':len(a),'Ada_improved_users':int((a>1e-12).sum()),
                'Ada_loss_gt_001':int((a<-.01-1e-12).sum()),'NOV_loss_gt_003':int((b<-.03-1e-12).sum()),
                'Ada_p05':float(np.quantile(a,.05)),'Ada_median':float(np.median(a)),'Ada_p95':float(np.quantile(a,.95))})
        comparisons[name]['quality_budget_pass_N']=quality_N
    analysis={'scope':{'dataset':'Eedi','seed':2024,'epochs':25,'users':234,'items':948,'KCs':57,
                       'core_baseline':'MP0','historical_reference':'E0; broader architecture/training comparison',
                       'quality_budget_absolute':{'Ada':.01,'KG4Ex-NOV-Set':.03},
                       'limits':['single seed; deterministic=False','path-mask diagnostics cover only three fixed test students',
                                 'attention weights are not causal contributions','candidate support counts include repeated training-base paths']},
              'validation':{'complete_receipts':True,'same_shared_initialization':True,'same_training_graph':True,
                            'same_25_epoch_sampling_schedules':True,'metrics_recomputed':recompute},
              'comparisons':comparisons,'weights':weights,'training':training,
              'path_support':support,'path_masks':masks,
              'strict_CFP':{a:{k:models[a]['strict_CFP'][k] for k in ('value','users','pairs')} for a in ('MP0','MP1','MP2')}}
    csv_file('Eedi_all_N_metrics.csv',full_rows)
    csv_file('Eedi_all_N_deltas.csv',delta_rows)
    csv_file('Eedi_student_quality_risk.csv',risk_rows)
    write_json(OUT/'analysis.json',analysis)
    write_json(OUT/'source_manifest.json',{'script':sha256(__file__),'files':sources})
    print('Independent ranking metric verification passed:',recompute)
    print('Saved analysis records:',OUT)


if __name__=='__main__':main()
