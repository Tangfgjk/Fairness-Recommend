"""H/M/T composition of actual training rec50 labels and manual test Top50."""
import csv
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,read_json,write_json,sha256
from kc_popularity_audit import projection
from scripts.analyze_e0_paper_fig1 import DEFAULT_RUN,write_csv
from scripts.run_final_dropzero_three_seeds import dataset_config


def main():
    parent=ROOT/'runs/探索性实验'/DEFAULT_RUN
    out=parent/'训练标签HMT统计'
    out.mkdir(parents=True,exist_ok=True)
    sources={}
    def track(p):
        sources[p.relative_to(ROOT).as_posix()]=sha256(p)
        return sources[p.relative_to(ROOT).as_posix()]
    track(Path(__file__))
    # Preserve and verify both delivered reports and their classification receipts.
    for base in (parent,parent/'知识点分析'):
        for rel,value in read_json(base/'complete.json')['outputs'].items():
            if sha256(base/rel)!=value:raise ValueError('Prior output changed: '+str(base/rel))
        track(base/'complete.json')
    summaries,compositions,peritem,checks=[],[],[],[]
    for ds in DATASETS:
        cfg=dataset_config(ds)
        raw=cfg.data_root/ds/('raw_compact' if ds.startswith('XES') else 'raw')
        paths=[raw/'student_split.csv',cfg.graph/'Q.txt',cfg.graph/'triples.txt',
               cfg.graph/'stu2ex_recommend_full_precision.json']
        old_sources=read_json(parent/'知识点分析/source_manifest.json')['files']
        for p in paths:
            value=track(p)
            if p.relative_to(ROOT).as_posix() in old_sources and old_sources[p.relative_to(ROOT).as_posix()]!=value:
                raise ValueError('Different data source')
        with paths[0].open(encoding='utf-8-sig',newline='') as f:
            split={int(r['entity_id'][3:]):r['split'].lower() for r in csv.DictReader(f)}
        q=np.loadtxt(paths[1],delimiter=',')
        valid=q.sum(0)>0
        w=projection(q[:,valid])
        distance=np.asarray(read_json(paths[3]),float)
        ip=parent/'all_attempts'/ds/'plot_data.json'
        kp=parent/'知识点分析/all_attempts'/ds/'plot_data.json'
        track(ip);track(kp)
        item_category=np.array(read_json(ip)['partition']['category'])
        knowledge=read_json(kp)
        if knowledge['KC_ids']!=np.flatnonzero(valid).tolist():raise ValueError('KC IDs differ')
        kc_category=np.array(knowledge['partition']['category'])
        if len(item_category)!=len(q):raise ValueError('Exercise catalog differs')
        train=sorted(u for u,s in split.items() if s=='train')
        test=sorted(u for u,s in split.items() if s=='test')
        by_uid={u:[] for u in train}
        with paths[2].open(encoding='utf-8-sig') as f:
            for line in f:
                h,r,t=line.split()
                if r!='rec':continue
                u,e=int(h[3:]),int(t[2:])
                if u not in by_uid or not 0<=e<len(q) or e in by_uid[u]:raise ValueError('Invalid or duplicate training rec edge')
                by_uid[u].append(e)
        for u,items in by_uid.items():
            if len(items)!=50 or set(items)!=set(np.argsort(distance[u],kind='stable')[:50]):
                raise ValueError('Training rec50 does not match full-precision rule')
        train_lists=np.array([by_uid[u] for u in train],dtype=int)
        test_lists=np.argsort(distance[test],axis=1,kind='stable')[:,:50]
        data=[('train_rec50',train_lists),('test_rule_top50',test_lists),
              ('all_manual_top50',np.vstack([train_lists,test_lists]))]
        # Mutually exclusive knowledge-category combinations. Multi-KC exercises may span H/M/T.
        categories=np.zeros(len(q),dtype=np.int8)
        for j in range(3):categories|=((q[:,valid][:,kc_category==j].sum(1)>0).astype(np.int8)<<j)
        if (categories==0).any():raise ValueError('Exercise without categorized KCs')
        for cohort,lists in data:
            count=np.bincount(lists.ravel(),minlength=len(q))
            slots=int(lists.size)
            row={'dataset':ds,'cohort':cohort,'students':len(lists),'N':50,'recommendation_edges':slots,
                 'unique_exercises':int((count>0).sum())}
            fractional=count@w
            if not np.isclose(fractional.sum(),slots,atol=1e-8,rtol=1e-12):raise ValueError('Fractional KC mass lost')
            for j,c in enumerate('HMT'):
                value=int(count[item_category==j].sum())
                kvalue=float(fractional[kc_category==j].sum())
                row.update({f'exercise_{c}_count':value,f'exercise_{c}_share':value/slots,
                            f'KC_{c}_equivalent_count':kvalue,f'KC_{c}_share':kvalue/slots})
            if sum(row[f'exercise_{c}_count'] for c in 'HMT')!=slots:raise ValueError('Exercise category counts lost')
            combos=[]
            for mask,name in [(1,'H_only'),(2,'M_only'),(4,'T_only'),(3,'H_M'),(5,'H_T'),(6,'M_T'),(7,'H_M_T')]:
                value=int(count[categories==mask].sum())
                combos.append(value)
                compositions.append({'dataset':ds,'cohort':cohort,'KC_category_combination':name,'count':value,'share':value/slots})
            if sum(combos)!=slots:raise ValueError('Knowledge-combination counts lost')
            if cohort=='test_rule_top50':
                original=read_json(kp)['summaries'][1]
                for c in 'HMT':
                    if abs(row[f'KC_{c}_share']-original['rule_'+c])>1e-10:raise ValueError('Manual test KC result differs from delivered report')
            summaries.append(row)
            for e in np.flatnonzero(count):
                peritem.append({'dataset':ds,'cohort':cohort,'exercise':int(e),'recommendation_count':int(count[e]),
                                'exercise_HMT':'HMT'[item_category[e]],'KC_count':int(q[e].sum()),
                                'KC_category_mask':int(categories[e]),
                                **{f'KC_{c}_per_exercise':float(w[e,kc_category==j].sum()) for j,c in enumerate('HMT')}})
        checks.append({'dataset':ds,'train_students':len(train),'test_students':len(test),
                       'actual_training_rec_edges':int(train_lists.size),'each_train_student_has_50_unique_labels':True,
                       'actual_training_labels_match_manual_full_precision_Top50':True,
                       'test_manual_KC_distribution_matches_prior_report':True})
    for rel,value in sources.items():
        if sha256(ROOT/rel)!=value:raise ValueError('Source changed during label audit')
    write_csv(out/'summary.csv',summaries)
    write_csv(out/'knowledge_category_combinations.csv',compositions)
    write_csv(out/'per_exercise.csv',peritem)
    write_json(out/'source_manifest.json',{'files':sources})
    write_json(out/'verification.json',{'datasets':checks,'all_source_hashes_unchanged':True,
                                       'HMT_fixed_from_all_history_not_recomputed_from_rec_labels':True})
    rows=[]
    rows.append('# 人工推荐标签的H/M/T构成\n\n分组沿用既有报告的全部历史主口径。计数按学生−习题推荐边，不按去重题目数。\n')
    rows.append('训练标签来自真实triples.txt中的rec边，并核验每名训练学生50道、与全精度人工规则Top50相同；测试参照由原距离生成，不是测试集训练标签。\n')
    for cohort in ('train_rec50','test_rule_top50','all_manual_top50'):
        rows.append('\n## '+cohort+'\n\n|数据集|学生数|推荐边数|H知识点折算量（比例）|M知识点折算量（比例）|T知识点折算量（比例）|\n|---|---:|---:|---:|---:|---:|\n')
        for r in summaries:
            if r['cohort']==cohort:
                cells=[f"{r[f'KC_{c}_equivalent_count']:.2f}（{100*r[f'KC_{c}_share']:.2f}%）" for c in 'HMT']
                rows.append(f"|{r['dataset']}|{r['students']}|{r['recommendation_edges']}|"+'|'.join(cells)+'|\n')
    rows.append('\n知识点折算量：一道题关联k个知识点，每个分到1/k；因此Algebra2005和XES可能出现小数，不能当成互斥整题计数。完整整题类别组合见knowledge_category_combinations.csv。summary.csv另存按习题自身历史热度划分的整题H/M/T，勿与知识点H/M/T混用。\n')
    (out/'统计说明.md').write_text(''.join(rows),encoding='utf-8')
    write_json(out/'complete.json',{'outputs':{p.relative_to(out).as_posix():sha256(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}})
    for r in summaries:print(r)
    print('Saved: '+str(out))


if __name__=='__main__':main()
