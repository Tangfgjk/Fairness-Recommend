"""Evaluate frozen seed2024 models using three student-level full-KC references.

No training, checkpoint loading, inference, or test-driven parameter selection.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,TOP_NS,read_json,write_json,sha256
from kc_popularity_audit import projection,list_exposure
from knowledge_calibration import reference_jsd,macro_summary
from scripts.analyze_e0_paper_fig1 import read_dataset,write_csv
from scripts.run_final_dropzero_three_seeds import dataset_config

RUN_ID='kc_profile_jsd_seed2024_20261128'
PRIMARY=('E0','E1-v1','E2-prob','Q-fixed','M3','M4','C0-A','C0-B','C3-B','C4-B','MP0','MP1','MP2','Rule')
DESCRIPTIONS={
 'E0':'原始SemanticConvE基线', 'E1-v1':'教育匹配题对频率正则（早期版本）',
 'E2-prob':'在原E0概率分数上进行频率校正（存档版本）',
 'Q-fixed':'冻结E0后加入固定教育需求评分Q', 'M3':'ConvE+Q联合训练',
 'M4':'ConvE+Q+教育需求参照曝光优化',
 'C0-A':'CompGCN+ConvE，测试学生零度的A协议',
 'C0-B':'CompGCN+ConvE，逐学生状态扩图的B协议',
 'C3-B':'CompGCN+ConvE+Q，B协议', 'C4-B':'CompGCN+ConvE+Q+曝光优化，B协议',
 'C3-A':'C3的A协议对照','C4-A':'C4的A协议对照',
 'MP0':'混合关系传播对照','MP1':'元路径分开组织、等权融合',
 'MP2':'元路径分开组织、学习自适应融合权重',
 'E3':'取消教育匹配的频率正则对照','E4':'随机方向正则对照',
 'G0':'一层CompGCN，原图、rec等权采样','G1':'掌握/遗忘关系分组归一化与聚合',
 'G2':'关系分通道两步传播，不加Q覆盖边','G3':'G2加入习题−知识点Q覆盖边',
 'F0':'G0+平方根逆频率rec正例采样','F1':'G3+平方根逆频率rec正例采样',
 'Rich-R0':'两层CompGCN基础图（掌握、遗忘、Q覆盖）',
 'Rich-R1':'Rich-R0+共享知识点的习题关联','Rich-R2':'Rich-R0+知识点共现关联',
 'Rich-R3':'Rich-R0+两类Q派生关联','Rich-R4':'Rich-R0+答对/答错历史关系',
 'Rich-R5':'Rich-R0+两类Q派生关联+对错历史关系',
 'Rule':'原(0.8,0.8)人工规则Top-N参照（不参与最优标记）'}


def model_folders(ds):
    merit=ROOT/'runs/merit_frequency_20261022'/ds
    maed=ROOT/'runs/maed_controlled_monitored_seed2024_20261023'/ds
    comp=ROOT/'runs/maed_v2_semantic_compgcn_seed2024_20261024_provenance'/ds
    mp='metapath_compgcn_seed2024_20261122' if ds=='Eedi' else 'metapath_school_two_datasets_seed2024_20261123'
    folders={k:(merit/arm/'seed2024','json') for k,arm in [('E0','E0'),('E1-v1','E1'),('E2-prob','E2'),('E3','E3'),('E4','E4'),('Rule','R')]}
    folders['Q-fixed']=(maed/'Q-fixed/seed2024','json')
    for m in ('M3','M4'):folders[m]=(maed/m/'seed2024/best','json')
    for m in ('C0','C3','C4'):
        for protocol in ('A','B'):folders[m+'-'+protocol]=(comp/m/'seed2024/best'/('inference_'+protocol),'json')
    for m in ('MP0','MP1','MP2'):folders[m]=(ROOT/'runs'/mp/ds/m/'seed2024','numpy')
    for m in ('G0','G1','G2','G3','F0','F1'):folders[m]=(ROOT/'runs/graph_causal_20261105'/ds/m/'seed2024','numpy')
    for i in range(6):folders['Rich-R'+str(i)]=(ROOT/'runs/rich_graph_seed2024_20261113'/ds/('R'+str(i))/'seed2024','numpy')
    return {m:folders[m] for m in [*PRIMARY,*[k for k in folders if k not in PRIMARY]]}


def load_model(ds,model,folder,kind,uids,items,context_hash,sources):
    def track(path):
        value=sha256(path);sources[path.relative_to(ROOT).as_posix()]=value;return value
    metrics_path=folder/('eval/metrics.json' if kind=='json' else 'metrics.json')
    scores_path=folder/('uid_ex_scores.json' if kind=='json' else 'logits.npy')
    mh,sh=track(metrics_path),track(scores_path)
    metric=read_json(metrics_path)
    if metric['dataset']!=ds or metric['context_hash']!=context_hash or metric['test_users']!=len(uids) or metric['candidate_exercises']!=items:
        raise ValueError('Different evaluation cohort/context: '+ds+'/'+model)
    if kind=='json':
        marker_path=folder/'eval/evaluation_complete.json';track(marker_path)
        marker=read_json(marker_path)
        if marker['metrics_sha256']!=mh or marker['contract']['scores_sha256']!=sh:raise ValueError('Evaluation receipt differs')
        records=read_json(scores_path)
        if len(records)!=len(uids):raise ValueError('Missing or duplicate score student')
        by_uid={int(str(r['uid']).removeprefix('uid')):r['scores'] for r in records}
        if set(by_uid)!=set(uids.tolist()):raise ValueError('Score UIDs differ')
        scores=np.asarray([by_uid[int(u)] for u in uids],float)
        for extra in ('score_provenance.json',):
            if (folder/extra).exists():
                track(folder/extra)
                meta=read_json(folder/extra)
                if meta.get('score_sha256',sh)!=sh:raise ValueError('Score provenance differs')
    else:
        receipt_path=folder/'complete.json';track(receipt_path)
        receipt=read_json(receipt_path)
        if receipt['outputs'].get('metrics.json')!=mh or receipt['outputs'].get('logits.npy')!=sh:
            raise ValueError('Completed numpy receipt differs')
        config=folder/'run_config.json';ch=track(config)
        if receipt['outputs'].get('run_config.json')!=ch:raise ValueError('Run config receipt differs')
        scores=np.asarray(np.load(scores_path,allow_pickle=False),float)
    if scores.shape!=(len(uids),items) or not np.isfinite(scores).all():raise ValueError('Invalid score matrix')
    ranks=np.argsort(-scores,axis=1,kind='stable')[:,:50]
    archive=metric['ranked_top50']
    if [r['uid'] for r in archive]!=uids.tolist() or not np.array_equal(ranks,np.array([r['exercises'] for r in archive])):
        raise ValueError('Archived Top50 does not match frozen score ranking: '+ds+'/'+model)
    return ranks,metric,{'dataset':ds,'model':model,'group':'main' if model in PRIMARY else 'appendix',
        'description':DESCRIPTIONS[model],'folder':folder.relative_to(ROOT).as_posix(),'score_sha256':sh,
        'metrics_sha256':mh,'context_hash':context_hash,'test_students':len(uids),'candidate_items':items,
        'stored_Top50_equals_score_ranking':True}


def history_targets(raw,q,uids):
    """Actual historical KC tags; fallback Q for absent tags; wrong rows only for errors."""
    lookup={int(u):i for i,u in enumerate(uids)}
    history=np.zeros((len(uids),q.shape[1]));wrong=np.zeros_like(history)
    q_history=np.zeros_like(history);q_wrong=np.zeros_like(history)
    w=projection(q);qsets=[set(np.flatnonzero(row)) for row in q]
    rows=np.zeros(len(uids),int);errors=np.zeros(len(uids),int);missing=mismatch=0;cache={}
    with (raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            uid=int(r['entity_id'][3:])
            if uid not in lookup:continue
            if r['split'].lower()!='test':raise ValueError('History test cohort mismatch')
            i=lookup[uid];e=int(r['question']);text=r['concepts'].strip()
            if text:
                if text not in cache:cache[text]=sorted(set(map(int,text.split('_'))))
                ks=cache[text]
                if not set(ks).issubset(qsets[e]):raise ValueError('Event KC outside exercise Q')
                mismatch+=set(ks)!=qsets[e]
            else:ks=sorted(qsets[e]);missing+=1
            rows[i]+=1;history[i,ks]+=1/len(ks);q_history[i]+=w[e]
            if int(r['response'])==0:
                errors[i]+=1;wrong[i,ks]+=1/len(ks);q_wrong[i]+=w[e]
    if not np.allclose(history.sum(1),rows,atol=1e-8,rtol=1e-12) or not np.allclose(wrong.sum(1),errors,atol=1e-8,rtol=1e-12):
        raise ValueError('Historical profile mass not preserved')
    audit={'history_test_rows':int(rows.sum()),'wrong_test_rows':int(errors.sum()),
           'event_concepts_missing_Q_fallback_rows':missing,'event_tags_differ_from_problem_Q_rows':int(mismatch),
           'students_without_wrong_history':int((errors==0).sum()),
           'history_eligible_students':int((rows>0).sum()),'wrong_eligible_students':int((errors>0).sum())}
    return history,wrong,q_history,q_wrong,rows,errors,audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('run','report'),default='run')
    args=parser.parse_args();out=ROOT/'runs/探索性实验'/RUN_ID;out.mkdir(parents=True,exist_ok=True)
    if args.stage=='run':
        sources={};summaries=[];sensitivity=[];inventory=[];support=[]
        for p in (Path(__file__),ROOT/'knowledge_calibration.py',ROOT/'paper_popularity.py',ROOT/'kc_popularity_audit.py',
                  ROOT/'scripts/analyze_e0_paper_fig1.py',ROOT/'scripts/run_final_dropzero_three_seeds.py'):
            sources[p.relative_to(ROOT).as_posix()]=sha256(p)
        for ds in DATASETS:
            print(ds+': load immutable data and profile references',flush=True)
            _,_,_,uids,base_ranks,_=read_dataset(ds,sources)
            cfg=dataset_config(ds);raw=cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
            q=np.loadtxt(cfg.graph/'Q.txt',delimiter=',');weights=projection(q)
            history,wrong,hq,wq,hrows,erows,audit=history_targets(raw,q,uids)
            support.append({'dataset':ds,'test_students':len(uids),'KC_dimensions':q.shape[1],**audit})
            folder=out/ds;folder.mkdir(parents=True,exist_ok=True)
            write_csv(folder/'reference_support.csv',[{'uid':int(u),'history_rows':int(hrows[i]),'wrong_rows':int(erows[i]),
                'history_KCs':int((history[i]>0).sum()),'wrong_KCs':int((wrong[i]>0).sum()),
                'wrong_reference_eligible':bool(erows[i]>0)} for i,u in enumerate(uids)])
            e0metric=ROOT/'runs/merit_frequency_20261022'/ds/'E0/seed2024/eval/metrics.json'
            baseline=read_json(e0metric);context_hash=baseline['context_hash']
            np.savez_compressed(folder/'fixed_reference_profiles.npz',uids=uids,history_counts=history,wrong_counts=wrong,
                history_Q_counts=hq,wrong_Q_counts=wq,rule_Top50=base_ranks['rule'])
            people=[]
            for model,(source,kind) in model_folders(ds).items():
                print('  '+model,flush=True)
                ranking,metrics,meta=load_model(ds,model,source,kind,uids,len(q),context_hash,sources)
                inventory.append(meta)
                if model=='Rule' and not np.array_equal(ranking,base_ranks['rule']):raise ValueError('Rule reference differs')
                for n in TOP_NS:
                    exposure=list_exposure(ranking[:,:n],weights)
                    need=list_exposure(base_ranks['rule'][:,:n],weights)
                    if not np.allclose(exposure.sum(1),n,atol=1e-10,rtol=0):raise ValueError('Recommended KC mass differs from N')
                    refs={'need':need,'history':history,'wrong':wrong}
                    values={name:reference_jsd(ref,exposure) for name,ref in refs.items()}
                    row={'dataset':ds,'model':model,'group':meta['group'],'N':n,'test_students':len(uids),
                         'Ada':metrics['top_n'][str(n)]['Ada'],'KG4Ex-NOV-Set':metrics['top_n'][str(n)]['KG4Ex-NOV-Set']}
                    for name,(v,valid) in values.items():
                        s=macro_summary(v,valid)
                        row.update({f'JSD_{name}':s['mean'],f'{name}_eligible_students':s['eligible_students']})
                    row['Ada_delta_vs_E0']=row['Ada']-baseline['top_n'][str(n)]['Ada']
                    row['NOV_delta_vs_E0']=row['KG4Ex-NOV-Set']-baseline['top_n'][str(n)]['KG4Ex-NOV-Set']
                    row['quality_reference_budget_pass']=row['Ada_delta_vs_E0']>=-.01-1e-12 and row['NOV_delta_vs_E0']>=-.03-1e-12
                    summaries.append(row)
                    for name,ref in [('history',hq),('wrong',wq)]:
                        v,valid=reference_jsd(ref,exposure)
                        sensitivity.append({'dataset':ds,'model':model,'N':n,'reference':name,
                            'JSD_main_event_tags':row['JSD_'+name],'JSD_Q_projected_history':macro_summary(v,valid)['mean'],
                            'eligible_students':int(valid.sum())})
                    for i,u in enumerate(uids):
                        record={'dataset':ds,'model':model,'N':n,'uid':int(u),'history_rows':int(hrows[i]),'wrong_rows':int(erows[i])}
                        for name,(v,valid) in values.items():record['JSD_'+name]=float(v[i]) if valid[i] else None
                        people.append(record)
            write_csv(folder/'per_student_JSD.csv',people)
            write_csv(folder/'summary.csv',[r for r in summaries if r['dataset']==ds])
        e0={(r['dataset'],r['N']):r for r in summaries if r['model']=='E0'}
        for row in summaries:
            for ref in ('need','history','wrong'):
                value=row['JSD_'+ref];base=e0[row['dataset'],row['N']]['JSD_'+ref]
                row['JSD_'+ref+'_delta_vs_E0']=value-base if value is not None and base is not None else None
        for ds in DATASETS:write_csv(out/ds/'summary.csv',[r for r in summaries if r['dataset']==ds])
        for rel,want in sources.items():
            if sha256(ROOT/rel)!=want:raise ValueError('Source changed during new metric calculation: '+rel)
        write_csv(out/'all_models_all_N.csv',summaries)
        write_csv(out/'history_definition_sensitivity.csv',sensitivity)
        write_csv(out/'reference_support.csv',support)
        write_csv(out/'model_inventory.csv',inventory)
        write_json(out/'source_manifest.json',{'files':sources})
        write_json(out/'config.json',{'version':1,'seed':2024,'top_ns':TOP_NS,'datasets':DATASETS,'primary_models':PRIMARY,
            'JSD':'base2 divergence in [0,1], not square-root distance; full shared KC coordinates',
            'need':'original (mastery0.8,forgetting0.8) joint-rule Top-N, same N as evaluated recommendation',
            'history':'actual test-student historical row concepts, one unit split among row KCs; missing tags use exercise Q',
            'wrong':'same as history but response==0; no-error users excluded identically for all models',
            'recommendation':'each recommended exercise contributes one unit split among its Q KCs',
            'aggregation':'student macro average; no grouping and no history-length weighting',
            'sensitivity':'whole-exercise Q-projected history/error profiles, retaining all other settings',
            'Rule':'tautological zero for need reference, excluded from best/second-best',
            'not_pre_registered':'new post-hoc diagnostic; no new checkpoint or hyperparameter selection',
            'training':False,'inference':False})
        datafiles=[f for f in out.rglob('*') if f.is_file() and f.suffix in ('.csv','.npz')]
        datafiles += [out/'config.json',out/'source_manifest.json']
        write_json(out/'data_complete.json',{'outputs':{p.relative_to(out).as_posix():sha256(p) for p in datafiles}})
    for rel,want in read_json(out/'data_complete.json')['outputs'].items():
        if sha256(out/rel)!=want:raise ValueError('Diagnostic output changed: '+rel)
    from knowledge_calibration_report import render
    render(out)
    print('Completed: '+str(out),flush=True)


if __name__=='__main__':main()
