"""Six diagnostic stages over fixed arrays; no model forward/backward is called."""
import numpy as np

from debias.io import write_json
from .core import (csv_file, counts, concentration, probability, corr, partial_rank_corr,
                   exposure_summary, paired_exposure_ci, stable_alternative, ranking,
                   mean_interval, tertiles, risk)

STAGES={
    1:('01_label_concentration','训练标签集中度'),
    2:('02_demand_and_stability','需求解释与标签稳定性'),
    3:('03_model_amplification','模型曝光放大'),
    4:('04_propagation_mechanism','传播机制定位'),
    5:('05_conditional_frequency','条件频率偏好'),
    6:('06_student_groups','学生群体与质量风险')}


def exp1(e,s,out):
    c=e.ctx;lh,hh=e.heads(s)
    item_rows=[{'exercise':i,'train_history_attempts':int(e.history_attempts[i]),
                'train_history_unique_users':int(e.history_users[i]),'train_rec50_frequency':int(c.frequency[i]),
                'zero_label':bool(c.frequency[i]==0),'label_head':bool(lh[i]),'history_head':bool(hh[i]),
                'KC_count':int(c.q[i].sum())} for i in range(len(c.q))]
    csv_file(out/'item_sources.csv',item_rows)
    rows=[]
    for name,x in [('history_attempts',e.history_attempts),('history_unique_users',e.history_users),('actual_train_rec50',c.frequency)]:
        rows.append({'source':name,'cohort':'train','N':50 if name=='actual_train_rec50' else None,
                     'mass':int(x.sum()),**concentration(x,c.q)})
    for cohort,rule in [('train',e.train_rule),('test',e.test_rule)]:
        for n in s.top_ns:
            rows.append({'source':'rule_prefix','cohort':cohort,'N':n,'mass':len(rule)*n,
                         'UniqueOrderedRatio':len({tuple(x) for x in rule[:,:n]})/len(rule),
                         'UniqueSetRatio':len({frozenset(x) for x in rule[:,:n]})/len(rule),
                         **concentration(counts(rule[:,:n],len(c.q)),c.q)})
    csv_file(out/'concentration.csv',rows)
    curves=[]
    for name,x in [('history_unique_users',e.history_users),('train_rec50',c.frequency)]:
        p=probability(x);ascending=np.sort(p);descending=ascending[::-1]
        for i in range(len(p)+1):
            curves.append({'source':name,'catalog_fraction':i/len(p),
                           'lorenz_mass':float(ascending[:i].sum()),'head_cumulative_mass':float(descending[:i].sum())})
    csv_file(out/'exposure_curves.csv',curves)
    result={'actual_label_scope':'train Top50; other N are reconstructed sensitivity prefixes',
            'historical_popularity_scope':'training histories only; unique learners primary, attempts secondary',
            'head_policy':'top ceil(20% catalog), include all positive-frequency boundary ties',
            'actual_label_head_items':int(lh.sum()),'actual_history_head_items':int(hh.sum()),
            'catalog_items':len(c.q),
            'history_vs_label_spearman':corr(e.history_users,c.frequency),
            'concentration_is_not_automatically_bias':True,'training':False}
    write_json(out/'summary.json',result)
    return result


def exp2(e,s,out):
    c=e.ctx;item_rows=[];alternative=[];boundaries=[];associations=[]
    for cohort,uids,rank in [('train',c.train,e.train_rule),('test',c.test,e.test_rule)]:
        distance=c.distance[uids]
        ordered=np.take_along_axis(distance,rank,axis=1)
        # Fixed numerical sensitivity references; no epsilon is selected on test results.
        for epsilon in s.near_epsilons:
            pool=distance<=ordered[:,49:50]+epsilon
            opportunity=(pool/pool.sum(1,keepdims=True)).mean(0)
            for i in range(len(c.q)):
                item_rows.append({'cohort':cohort,'epsilon':epsilon,'exercise':i,
                    'train_rec50_frequency':int(c.frequency[i]),'history_unique_train_users':int(e.history_users[i]),
                    'near_top50_student_support':int(pool[:,i].sum()),'equal_student_opportunity_mass':float(opportunity[i]),
                    'mean_education_distance':float(distance[:,i].mean()),'KC_count':int(c.q[i].sum()),
                    'difficulty':float(c.difficulty[i]),'discrimination':float(c.discrimination[i])})
            controls=np.column_stack([opportunity,distance.mean(0),c.q.sum(1),c.difficulty,c.discrimination])
            associations.append({'cohort':cohort,'epsilon':epsilon,
                'label_vs_opportunity_spearman':corr(c.frequency,opportunity),
                'label_vs_history_partial_rank_corr':partial_rank_corr(c.frequency,e.history_users,controls),
                'warning':'epsilon0 train reference may reconstruct labels by definition; not independent fairness truth'})
        for n in s.top_ns:
            top=rank[:,:n];reference=counts(top,len(c.q))
            baseline_mean=float(np.take_along_axis(distance,top,axis=1).mean())
            for i,u in enumerate(uids):
                boundaries.append({'cohort':cohort,'uid':int(u),'N':n,
                    'boundary_distance':float(ordered[i,n-1]),'gap_N_Nplus1':float(ordered[i,n]-ordered[i,n-1]),
                    'gap_le_1e_6':bool(ordered[i,n]-ordered[i,n-1]<=1e-6),
                    'exact_boundary_ties':int(np.sum(distance[i]==ordered[i,n-1]))})
            for eps_index,epsilon in enumerate(s.near_epsilons):
                rng=np.random.default_rng(s.diagnostic_seed+n+eps_index*1000+(0 if cohort=='train' else 100000))
                for repeat in range(s.alternative_repeats):
                    selected=np.asarray([stable_alternative(d,n,epsilon,rng) for d in distance])
                    exposure=counts(selected,len(c.q));p=probability(exposure);r=probability(reference)
                    alternative.append({'cohort':cohort,'N':n,'epsilon':epsilon,'repeat':repeat,
                        **concentration(exposure),'TV_vs_stable_rule':float(np.abs(p-r).sum()/2),
                        'mean_distance':float(np.take_along_axis(distance,selected,axis=1).mean()),
                        'mean_distance_increase':float(np.take_along_axis(distance,selected,axis=1).mean()-baseline_mean),
                        'mean_rule_set_overlap':float(np.mean([len(set(a)&set(b))/n for a,b in zip(selected,top)]))})
    csv_file(out/'item_need_and_attributes.csv',item_rows)
    csv_file(out/'conditional_associations.csv',associations)
    csv_file(out/'student_rank_boundaries.csv',boundaries)
    csv_file(out/'alternative_rule_draws.csv',alternative)
    summaries=[]
    for cohort in ('train','test'):
        for n in s.top_ns:
            for epsilon in s.near_epsilons:
                group=[r for r in alternative if r['cohort']==cohort and r['N']==n and r['epsilon']==epsilon]
                row={'cohort':cohort,'N':n,'epsilon':epsilon,'draws':len(group)}
                for k in ('Gini','Coverage','mean_distance_increase','mean_rule_set_overlap'):
                    a=np.asarray([r[k] for r in group]);row.update({k+'_mean':float(a.mean()),k+'_q05':float(np.quantile(a,.05)),k+'_q95':float(np.quantile(a,.95))})
                summaries.append(row)
    csv_file(out/'alternative_rule_summary.csv',summaries)
    result={'epsilon_grid':list(s.near_epsilons),'draws_per_setting':s.alternative_repeats,
        'alternative_rule':'keep d < boundary-epsilon; fill remaining slots uniformly in boundary +/- epsilon',
        'zero_epsilon':'randomizes exact boundary ties only; stable-ID rule remains baseline',
        'distance_sensitivity_not_learning_gain':True,'quantiles_are_draw_ranges_not_confidence_intervals':True,
        'KC_difficulty_discrimination_not_forced_equal_here':'see experiment5 conditional subsets',
        'reference_not_independent_fairness_truth':True,'model_forward':False}
    write_json(out/'summary.json',result);return result


def _model_summary(e,s,rankings):
    lh,hh=e.heads(s);rows=[]
    for model,rank in rankings.items():
        for n in s.top_ns:
            rows.append({'model':model,'N':n,**exposure_summary(rank[:,:n],e.test_rule[:,:n],e.ctx.q,lh,hh)})
    return rows


def exp3(e,s,out):
    c=e.ctx;lh,hh=e.heads(s);ranks={'R-test':e.test_rule,**e.ranks}
    rows=_model_summary(e,s,ranks);lookup={(r['model'],r['N']):r for r in rows}
    csv_file(out/'model_exposure_summary.csv',rows)
    comparisons=[('E0','R-test'),('C0-A','E0'),('C0-B','C0-A'),('M4','E0'),('C4-B','C0-B'),('C4-B','M4')]
    differences=[];intervals=[]
    for new,ref in comparisons:
        for n in s.top_ns:
            a,b=lookup[new,n],lookup[ref,n]
            differences.append({'new':new,'reference':ref,'N':n,
                **{k+'_delta':a[k]-b[k] for k in ('Gini','DED','Coverage','LabelHeadMass','HistoryHeadMass','ExcessLabelHeadMass','ListJaccardDistance')}})
            if n in s.bootstrap_ns:
                ci=paired_exposure_ci(ranks[new][:,:n],ranks[ref][:,:n],e.test_rule[:,:n],len(c.q),lh,
                                      s.bootstrap_repeats,s.diagnostic_seed+n)
                for metric,v in ci.items():
                    point=a[metric.removesuffix('_delta')]-b[metric.removesuffix('_delta')]
                    intervals.append({'new':new,'reference':ref,'N':n,'metric':metric,'point_delta':point,
                                      'resampling_unit':'paired_test_student','repeats':s.bootstrap_repeats,**v})
    csv_file(out/'paired_model_differences.csv',differences)
    csv_file(out/'paired_exposure_bootstrap.csv',intervals)
    item_rows=[]
    for model,rank in ranks.items():
        for n in s.top_ns:
            expo=counts(rank[:,:n],len(c.q));rule=counts(e.test_rule[:,:n],len(c.q))
            for i in range(len(c.q)):
                item_rows.append({'model':model,'N':n,'exercise':i,'exposure':int(expo[i]),
                    'exposure_probability':float(expo[i]/expo.sum()),'rule_probability':float(rule[i]/rule.sum()),
                    'train_rec50_frequency':int(c.frequency[i]),'history_unique_train_users':int(e.history_users[i]),
                    'label_head':bool(lh[i]),'history_head':bool(hh[i])})
    csv_file(out/'item_model_exposure.csv',item_rows)
    result={'population':'identical test students, catalog and N for every model and rule',
            'head_groups':'fixed exclusively from training statistics; all positive-frequency boundary ties included',
            'models':list(ranks),'training_label_vs_test_rule':'reported in experiment1, not mislabelled algorithm amplification',
            'E0_to_C0A':'training-graph architecture upgrade; not isolated parameter-count effect',
            'C0A_to_C0B':'same checkpoint; state input, degrees and candidate representation all change',
            'extra_head_mass_not_automatically_unfair':True,'seed':2024}
    write_json(out/'summary.json',result);return result


def exp4(e,s,out):
    c=e.ctx
    ranks={'official_C0-A':e.ranks['C0-A'],**e.intervention_ranks}
    rows=_model_summary(e,s,ranks);csv_file(out/'intervention_exposure.csv',rows)
    lookup={(r['model'],r['N']):r for r in rows};diff=[]
    for ref in ('B_no_neighbors','semantic_current_C0','official_C0-A'):
        for n in s.top_ns:
            a,b=lookup['B_full',n],lookup[ref,n]
            diff.append({'new':'B_full','reference':ref,'N':n,
                         **{k+'_delta':a[k]-b[k] for k in ('DED','Gini','Coverage','ExcessLabelHeadMass','ListJaccardDistance')}})
    csv_file(out/'intervention_differences.csv',diff)
    arrays={'official_C0-A':e.scores['C0-A'],**e.interventions}
    item_rows=[];assoc=[]
    test_need=counts(e.test_rule[:,:10],len(c.q))
    for name,a in arrays.items():
        ranks=ranking(a);percentile=(len(c.q)-1-np.argsort(ranks,axis=1))/max(1,len(c.q)-1)
        score_mean=a.mean(0);rank_mean=percentile.mean(0)
        expo=counts(ranks[:,:10],len(c.q))
        for i in range(len(c.q)):
            item_rows.append({'variant':name,'exercise':i,'training_nonzero_exfr_degree':int(e.item_degree[i]),
                'rec50_frequency':int(c.frequency[i]),'historical_unique_train_users':int(e.history_users[i]),
                'mean_score_within_variant_only':float(score_mean[i]),'mean_rank_percentile':float(rank_mean[i]),
                'Top10_exposure':int(expo[i]),'test_rule_Top10_exposure':int(test_need[i])})
        assoc.append({'variant':name,'degree_vs_rank_spearman':corr(e.item_degree,rank_mean),
            'label_frequency_vs_rank_spearman':corr(c.frequency,rank_mean),
            'history_vs_rank_spearman':corr(e.history_users,rank_mean),
            'degree_vs_exposure_spearman':corr(e.item_degree,expo),
            'label_vs_rank_partial_corr':partial_rank_corr(c.frequency,rank_mean,
                np.column_stack([test_need,c.distance[c.test].mean(0),c.q.sum(1),c.difficulty,c.discrimination]))})
    csv_file(out/'item_graph_and_rank.csv',item_rows);csv_file(out/'structure_associations.csv',assoc)
    mechanism=e.mechanism
    csv_file(out/'query_message_audit.csv',[{k:v for k,v in row.items() if not isinstance(v,(list,dict))} for row in mechanism['queries']])
    write_json(out/'representation_and_graph_audit.json',mechanism)
    quality=[]
    for name,m in e.intervention_metrics.items():
        for n,values in m['top_n'].items():
            quality.append({'variant':name,'N':int(n),**{k:values.get(k) for k in ('Ada','KG4Ex-NOV-Set','RuleOverlap')}})
    csv_file(out/'intervention_quality.csv',quality)
    result={'same_checkpoint':True,'no_new_forward':True,'parameters_updated':False,
            'variants':list(arrays),'semantic_current_C0_is_not_retrained_E0':True,
            'B_no_neighbors':'preserves query graph, degrees, self transform and relation update; disables neighbor messages',
            'cached_Ep_for_interventions':False,
            'official_vs_audit':e.provenance.get('C0_B_official_vs_independent_audit',{}),
            'scope':'fixed-checkpoint sensitivity; not proof of training-time causal mediation'}
    write_json(out/'summary.json',result);return result


def exp5(e,s,out):
    c=e.ctx;p=e.pairs;u,h,l=p.T
    if not np.all(c.frequency[h]>c.frequency[l]):raise ValueError('Pair frequency orientation changed')
    union=np.logical_or(c.q[h],c.q[l]).sum(1)
    kc_gap=1-np.logical_and(c.q[h],c.q[l]).sum(1)/union
    distance=np.abs(c.distance[u,h]-c.distance[u,l])
    mastery=np.abs(e.product[u,h]-e.product[u,l]);forget=np.abs(c.forget[u,h]-c.forget[u,l])
    cfg=e.provenance['matching']
    if ((distance>cfg['distance_gap']+1e-10).any() or (mastery>cfg['mastery_gap']+1e-10).any()
        or (forget>cfg['forgetting_gap']+1e-10).any() or (c.q[h].sum(1)!=c.q[l].sum(1)).any()):
        raise ValueError('Fixed pairs no longer match original educational conditions')
    if (np.log1p(c.frequency[h])-np.log1p(c.frequency[l]) < cfg['min_log_frequency_gap']-1e-10).any():
        raise ValueError('Fixed-pair frequency gap changed')
    for uid,high,low in p:
        if int(uid) not in set(map(int,c.test)) or not {int(high),int(low)} <= set(e.test_rule[np.flatnonzero(c.test==uid)[0],:50]):
            raise ValueError('Evaluation pair outside declared test rule Top50')
    dg=np.abs(c.difficulty[h]-c.difficulty[l]);ag=np.abs(c.discrimination[h]-c.discrimination[l])
    attr=(dg<=s.item_attribute_gap)&(ag<=s.item_attribute_gap)
    masks={'original_fixed_pairs':np.ones(len(p),dtype=bool),'attribute_matched_subset':attr,
           'same_KC_and_attribute_subset':attr&(kc_gap==0)}
    pair_rows=[{'uid':int(a),'high_exercise':int(b),'low_exercise':int(d),
        'distance_gap':float(distance[i]),'mastery_product_gap':float(mastery[i]),'forget_gap':float(forget[i]),
        'difficulty_gap':float(dg[i]),'discrimination_gap':float(ag[i]),'KC_jaccard_distance':float(kc_gap[i]),
        'low_has_zero_train_label':bool(c.frequency[d]==0)} for i,(a,b,d) in enumerate(p)]
    csv_file(out/'fixed_pair_condition_audit.csv',pair_rows)
    summary=[];people=[];select_rows=[];support=[];mapping={int(u):i for i,u in enumerate(c.test)}
    for subset,mask in masks.items():
        chosen=p[mask];uids=np.unique(chosen[:,0]);matched_items=np.unique(chosen[:,1:]) if len(chosen) else np.array([],dtype=int)
        own_items={int(uid):np.unique(chosen[chosen[:,0]==uid,1:]) for uid in uids}
        label_head,_=e.heads(s)
        for name,rank in e.ranks.items():
            coverage=float(np.isin(rank[:,:10],matched_items).mean()) if len(chosen) else 0.
            own=np.asarray([np.isin(top,own_items.get(int(uid),[])) for uid,top in zip(c.test,rank[:,:10])])
            head_selected=label_head[rank[:,:10]]
            support.append({'subset':subset,'model':name,'pairs':len(chosen),'eligible_students':len(uids),
                            'student_coverage':len(uids)/len(c.test),'Top10_mass_on_any_matched_item':coverage,
                            'Top10_mass_on_student_matched_item':float(own.mean()),
                            'eligible_Top10_mass_on_student_matched_item':float(own[np.isin(c.test,uids)].mean()) if len(uids) else None,
                            'label_head_item_support':float(np.isin(np.flatnonzero(label_head),matched_items).mean()) if label_head.any() else None,
                            'label_head_Top10_exposure_supported_by_own_pairs':float((head_selected&own).sum()/head_selected.sum()) if head_selected.any() else None,
                            'zero_label_low_pairs':int(np.sum(c.frequency[chosen[:,2]]==0)) if len(chosen) else 0,
                            'difficulty_gap_mean':float(dg[mask].mean()) if len(chosen) else None,
                            'discrimination_gap_mean':float(ag[mask].mean()) if len(chosen) else None,
                            'KC_jaccard_distance_mean':float(kc_gap[mask].mean()) if len(chosen) else None})
        model_users={}
        for name,score in e.scores.items():
            rank_positions=np.argsort(e.ranks[name],axis=1);per=[]
            for uid in uids:
                pair=chosen[chosen[:,0]==uid];a,b=pair[:,1],pair[:,2];r=mapping[int(uid)]
                delta=score[r,a]-score[r,b]
                value=float(np.mean((delta>0)+.5*(delta==0)))
                rankwin=float(np.mean(rank_positions[r,a]<rank_positions[r,b]))
                row={'subset':subset,'model':name,'uid':int(uid),'pairs':len(pair),'CFP':value,
                     'score_tie_rate':float(np.mean(delta==0)),'high_rank_win_rate':rankwin,
                     'mean_low_minus_high_rank':float(np.mean(rank_positions[r,b]-rank_positions[r,a]))}
                people.append(row);per.append(row)
                for n in s.top_ns:
                    hi=rank_positions[r,a]<n;lo=rank_positions[r,b]<n;discord=hi!=lo
                    select_rows.append({'subset':subset,'model':name,'uid':int(uid),'N':n,'pairs':len(pair),
                        'high_selection_rate':float(hi.mean()),'low_selection_rate':float(lo.mean()),
                        'selection_rate_gap':float(hi.mean()-lo.mean()),'discordant_pairs':int(discord.sum()),
                        'high_selected_among_discordant':float(hi[discord].mean()) if discord.any() else None})
            model_users[name]={r['uid']:r['CFP'] for r in per}
            stat=mean_interval([r['CFP'] for r in per],s.bootstrap_repeats,s.diagnostic_seed)
            summary.append({'subset':subset,'model':name,'eligible_students':len(uids),'pairs':len(chosen),
                            'CFP':stat.pop('mean'),**stat,'score_tie_rate':float(np.mean([r['score_tie_rate'] for r in per])) if per else None,
                            'high_rank_win_rate':float(np.mean([r['high_rank_win_rate'] for r in per])) if per else None,
                            'baseline':'fixed-pair eligible student macro average; no pairs gives NA'})
        for name,user_values in model_users.items():
            deltas=[user_values[int(u)]-model_users['E0'][int(u)] for u in uids]
            stat=mean_interval(deltas,s.bootstrap_repeats,s.diagnostic_seed)
            next(r for r in summary if r['subset']==subset and r['model']==name).update(
                CFP_delta_vs_E0=stat['mean'],CFP_delta_CI95_low=stat['CI95_low'],CFP_delta_CI95_high=stat['CI95_high'])
    csv_file(out/'conditional_frequency_summary.csv',summary)
    csv_file(out/'conditional_frequency_students.csv',people)
    csv_file(out/'pair_selection_by_N.csv',select_rows)
    csv_file(out/'matching_support.csv',support)
    result={'pairs_source':'unchanged artifacts/debias_context evaluation pairs within each test rule Top50',
            'CFP_unit':'mean within each eligible student, then macro average; ties=0.5',
            'score_gap_not_compared_across_models':True,'new_subsets':'preset attribute gaps <=0.10; exact KC plus attributes',
            'unmatched_students_not_imputed':True,'CFP_below_half':'reverse low-frequency preference, not automatically better',
            'conditional_association_not_causal_identification':True}
    write_json(out/'summary.json',result);return result


def exp6(e,s,out):
    c=e.ctx;axes={'ability_theta_norm':e.ability,'history_attempts':e.history_length,
                 'mean_KC_mastery':c.mastery.mean(1)}
    thresholds=[];assignments=[];summary=[];quality=[];all_people=[];lh,hh=e.heads(s)
    official={}
    for name,m in e.metrics.items():
        official[name]={(r['uid'],r['N']):r for r in m['per_user']}
    for axis,values in axes.items():
        labels,cut=tertiles(values[c.train],values[c.test])
        thresholds.append({'axis':axis,'training_q1_3':cut[0],'training_q2_3':cut[1],
                           'tie_rule':'<= first: low; <= second: middle; else high','fit_population':'training students only'})
        for u,g,v in zip(c.test,labels,values[c.test]):assignments.append({'axis':axis,'uid':int(u),'group':g,'value':float(v)})
        for group in ('low','middle','high'):
            ix=np.flatnonzero(labels==group);uids=c.test[ix]
            for name,rank in e.ranks.items():
                for n in s.top_ns:
                    if not len(ix):
                        summary.append({'axis':axis,'group':group,'model':name,'N':n,'students':0,'status':'empty group; no imputation'})
                        continue
                    measures=exposure_summary(rank[ix,:n],e.test_rule[ix,:n],c.q,lh,hh)
                    row={'axis':axis,'group':group,'model':name,'N':n,'students':len(ix),**measures}
                    for metric,budget in [('Ada',.01),('KG4Ex-NOV-Set',.03),('Ep_t0.5',None)]:
                        a=np.asarray([official[name][int(u),n][metric] for u in uids])
                        b=np.asarray([official['E0'][int(u),n][metric] for u in uids]);delta=a-b
                        row[metric]=float(a.mean())
                        stat=mean_interval(delta,s.bootstrap_repeats,s.diagnostic_seed+n)
                        quality.append({'axis':axis,'group':group,'model':name,'N':n,'metric':metric,'students':len(ix),
                            'value':float(a.mean()),'mean_delta_vs_E0':stat['mean'],
                            'paired_CI95_low':stat['CI95_low'],'paired_CI95_high':stat['CI95_high'],
                            **risk(delta,budget if budget is not None else .01),
                            'budget':budget,'population_budget_pass':bool(delta.mean()>=-budget-1e-12) if budget is not None else None,
                            'individual_budget_exceed_rate':float(np.mean(delta < -budget)) if budget is not None else None,
                            'Ep_risk_threshold':'0.01 diagnostic only, not acceptance budget' if budget is None else None})
                        for u,v,d in zip(uids,a,delta):
                            all_people.append({'axis':axis,'group':group,'model':name,'uid':int(u),'N':n,
                                               'metric':metric,'value':float(v),'delta_vs_E0':float(d)})
                    summary.append(row)
    csv_file(out/'training_fixed_group_thresholds.csv',thresholds)
    csv_file(out/'student_group_assignments.csv',assignments)
    csv_file(out/'group_quality_and_exposure.csv',summary)
    csv_file(out/'group_quality_risk.csv',quality)
    csv_file(out/'student_quality_deltas.csv',all_people)
    result={'group_cutoffs':'training-only tertiles; ties retained, empty groups explicit',
            'axes':list(axes),'population':'all test students; each axis analyzed separately, not pooled as independent records',
            'quality':'reuse official per-student Ada/NOV/Ep, no redefinition or new Ep simulation',
            'group_DED':'each group uses its own rule reference; small groups can have higher Gini mechanically',
            'budgets':{'Ada':.01,'KG4Ex-NOV-Set':.03},'Ep_hard_budget':None,
            'protected_demographics_not_available':'ability/history groups are descriptive educational strata, not demographic fairness proof',
            'bootstrap':'paired students within seed2024, not across-seed confidence or multiple-testing adjusted inference'}
    write_json(out/'summary.json',result);return result


FUNCTIONS={1:exp1,2:exp2,3:exp3,4:exp4,5:exp5,6:exp6}
