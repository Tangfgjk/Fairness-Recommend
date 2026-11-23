"""Offline relation diagnostics and descriptive subgroup analysis; no training."""
import argparse,csv,sys
from pathlib import Path
from dataclasses import replace
from html import escape
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from debias.io import DATASETS,read_json,write_json,sha256,digest
from debias.context import load_context
from debias.metrics import gini,total_variation,novelty_set
from run_rich_graph import read_reference,HISTORY,load_state,build_runtime,verify_reference_graph
from rich_graph import RichLayer,GraphExpansion,projected_pairs
from maed_v2.compgcn_layer import SemanticCompGCNLayer

OUT=ROOT/'runs/探索性实验/relation_routing_where_work_20261120'
RUN=ROOT/'runs/rich_graph_seed2024_20261113'
FAMILIES=('mastery','forgetting','covers','exercise_related','concept_cooccur','correct_history','wrong_history')
PAIRS=(('R1','R0'),('R2','R0'),('R3','R0'),('R4','R0'),('R5','R0'),('R5','R3'))
KEYS=('Ada','KG4Ex-NOV-Set','DED','ItemGini','KCGini','ItemCoverage','KCCoverage','UniqueSetRatio','ListJaccardDistance')

def csvout(name,rows):
    if not rows:return
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def verified(ds):
    result={};receipts={}
    for a in ('R0','R1','R2','R3','R4','R5'):
        p=RUN/ds/a/'seed2024';r=read_json(p/'complete.json')
        for n,h in r['outputs'].items():
            if sha256(p/n)!=h:raise ValueError('Changed output '+str(p/n))
        result[a]=read_json(p/'metrics.json');receipts[a]=sha256(p/'complete.json')
    if len({m['context_hash'] for m in result.values()})!=1:raise ValueError('Mixed contexts')
    return result,receipts

def history_lengths(ctx):
    counts=np.zeros(len(ctx.mastery),dtype=int)
    with (ctx.raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):counts[int(r['entity_id'].removeprefix('uid'))]+=1
    return counts

def group_metrics(c,m,users,n):
    lookup={r['uid']:r['exercises'] for r in m['ranked_top50']}
    tops=np.array([lookup[int(u)][:n] for u in users]);sets=[set(t) for t in tops]
    ref=np.array([c.rule(int(u),n) for u in users])
    expo=np.bincount(tops.ravel(),minlength=len(c.q));rule=np.bincount(ref.ravel(),minlength=len(c.q))
    frac=c.q/c.q.sum(1)[:,None];kc=expo@frac;valid=c.q.sum(0)>0
    chosen=[r for r in m['per_user'] if r['N']==n and r['uid'] in set(map(int,users))]
    distances=[1-len(sets[i]&sets[j])/len(sets[i]|sets[j]) for i in range(len(sets)) for j in range(i)]
    return {'Ada':float(np.mean([r['Ada'] for r in chosen])),
      'KG4Ex-NOV-Set':float(np.mean([r['KG4Ex-NOV-Set'] for r in chosen])),
      'DED':total_variation(expo,rule),'ItemGini':gini(expo),'KCGini':gini(kc[valid]),
      'ItemCoverage':float(np.mean(expo>0)),'KCCoverage':float(np.mean(kc[valid]>0)),
      'UniqueSetRatio':len({frozenset(t) for t in tops})/len(users),
      'ListJaccardDistance':float(np.mean(distances)) if distances else 0.}

def stats():
    rows=[];delta=[];items=[];sources={};supports=[]
    for ds in DATASETS:
        c=load_context(ds);models,receipts=verified(ds);sources[ds]={'context_hash':c.fingerprint,'receipts':receipts}
        length=history_lengths(c)
        attrs={'mastery_mean':c.mastery.mean(1),'forgetting_mean':c.forget.mean(1),'history_length':length}
        for attr,values in attrs.items():
            cuts=np.quantile(values[c.train],[1/3,2/3])
            labels=np.searchsorted(cuts,values[c.test],side='right')
            for level in range(3):
                users=c.test[labels==level]
                supports.append(dict(dataset=ds,attribute=attr,group=('low','middle','high')[level],students=len(users),cut1=float(cuts[0]),cut2=float(cuts[1])))
                if len(users)<2:continue
                for n in (5,10,20,50):
                    gm={a:group_metrics(c,m,users,n) for a,m in models.items()}
                    for arm,v in gm.items():rows.append(dict(dataset=ds,attribute=attr,group=('low','middle','high')[level],students=len(users),N=n,arm=arm,**v))
                    for a,b in PAIRS:delta.append(dict(dataset=ds,attribute=attr,group=('low','middle','high')[level],students=len(users),N=n,comparison=a+'-'+b,**{k:gm[a][k]-gm[b][k] for k in KEYS}))
        # Item strata are static diagnostics, not controls defining causal effects.
        icuts=np.quantile(c.difficulty,[1/3,2/3]);fcuts=np.quantile(c.frequency,[1/3,2/3])
        attrgroups={'KC_count':np.where(c.q.sum(1)==1,'single','multiple'),
            'difficulty':np.array(['low','middle','high'])[np.searchsorted(icuts,c.difficulty,side='right')],
            'rec_frequency':np.where(c.frequency==0,'zero',np.array(['low','middle','high'])[np.searchsorted(fcuts,c.frequency,side='right')])}
        for attr,labels in attrgroups.items():
            for group in sorted(set(labels)):
                ids=np.where(labels==group)[0]
                for n in (5,10,20,50):
                    reference=np.array(models['R0']['exposure'][str(n)]['rule_exposure'])
                    for arm,m in models.items():
                        expo=np.array(m['exposure'][str(n)]['model_exposure'])
                        items.append(dict(dataset=ds,attribute=attr,group=group,items=len(ids),N=n,arm=arm,
                            exposure_share=float(expo[ids].sum()/expo.sum()),rule_exposure_share=float(reference[ids].sum()/reference.sum()),
                            covered_fraction=float(np.mean(expo[ids]>0)),mean_train_rec_frequency=float(c.frequency[ids].mean())))
        print('Group and item stats:',ds,flush=True)
    csvout('student_group_metrics.csv',rows);csvout('student_group_deltas.csv',delta);csvout('item_group_exposure.csv',items)
    # Different schemas must stay separate.
    csvout('group_support.csv',[r for r in supports if r['attribute'] in ('mastery_mean','forgetting_mean','history_length')])
    write_json(OUT/'statistics_sources.json',sources)

def message_audit(layer,h,r,g,inverse,bundle,uid,ds,location,index):
    r0=layer.relation_initials(r,inverse);parts=[];degrees=[]
    for family in range(7):
        keep=g.family==family;degree=torch.bincount(g.source[keep],minlength=g.nentity);degrees.append(degree)
        gg=replace(g,degree=degree)
        a=SemanticCompGCNLayer.aggregate(layer,h,r0,gg,0,family=family)@layer.w_forward
        b=SemanticCompGCNLayer.aggregate(layer,h,r0,gg,1,family=family)@layer.w_inverse
        parts.append((a+b)/3)
    total=sum(parts);sum_norm=sum(x.norm(dim=1) for x in parts)
    out=SemanticCompGCNLayer.forward(layer,h,r,g,inverse)
    types={'exercise':[v for k,v in bundle.entity2id.items() if k.startswith('ex')],
           'concept':[v for k,v in bundle.entity2id.items() if k.startswith('kc')]}
    if uid is not None:types['query_student']=[bundle.entity2id[f'uid{uid}']]
    result=[]
    for family in range(7):
        for typ,ids in types.items():
            ix=torch.tensor(ids,device=h.device);norm=parts[family][ix].norm(dim=1)
            result.append(dict(dataset=ds,snapshot=location,uid=uid,layer=index,family=FAMILIES[family],receiver=typ,
                directed_edges=int((g.family==family).sum()),receiver_nodes=len(ids),active_nodes=int((degrees[family][ix]>0).sum()),
                mean_degree=float(degrees[family][ix].float().mean()),max_degree=int(degrees[family][ix].max()),
                mean_message_norm=float(norm.mean()),norm_share=float(norm.sum()/sum_norm[ix].sum().clamp_min(1e-12)),
                message_to_initial_ratio=float(norm.mean()/h[ix].norm(dim=1).mean().clamp_min(1e-12)),
                cancellation_ratio=float(total[ix].norm(dim=1).sum()/sum_norm[ix].sum().clamp_min(1e-12))))
    return out,result

def quality(c,uid,scores,n):
    top=np.argsort(-scores,kind='stable')[:n]
    ada=np.mean([1-abs(.8-np.prod([c.ada_mastery[int(uid)][int(k)] for k in np.flatnonzero(c.q[e])])) for e in top])
    nov=novelty_set(np.flatnonzero(c.q[top].sum(0)),c.correct[int(uid)])
    return top,float(ada),nov

def messages():
    rows=[];masks=[];replays=[];similarity=[]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for ds in DATASETS:
        c=load_context(ds);folder=RUN/ds/'R5/seed2024';ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        cfg=read_json(folder/'run_config.json');assert ck['contract_hash']==digest(cfg) and ck['epoch']==25
        state=load_state(ds);ref=read_reference(state,HISTORY/ds/'C0/seed2024/best.pt')
        model,bundle,protocol=build_runtime(state,ref['config'],ref['assets']['chunk_size'],2024,device)
        verify_reference_graph(protocol,ref)
        model.layer=RichLayer(model.layer.dimension,ref['assets']['chunk_size']).to(device=device,dtype=model.base.b.dtype)
        model.load_state_dict(ck['model'],strict=True);model.eval()
        expansion=GraphExpansion(c,bundle,'R5',cfg['neighbors'])
        assert read_json(folder/'graph_receipt.json')==expansion.receipt
        order=c.test[np.argsort(c.mastery[c.test].mean(1),kind='stable')]
        users=[int(order[i]) for i in (0,len(order)//2,len(order)-1)]
        saved=np.load(folder/'logits.npy');itemids=torch.tensor([bundle.entity2id[f'ex{i}'] for i in range(len(c.q))],device=device)
        # Sample chosen by observable mastery, not by treatment benefit.
        with torch.no_grad():
            initial=model.semantic_initials()
            for uid in [None]+users:
                g=expansion((protocol.base if uid is None else protocol.query(uid)).to(device),model)
                loc='train_base' if uid is None else 'single_test_query'
                first,v=message_audit(model.layer,initial.entities,initial.relations,g,model.inverse_original_ids,bundle,uid,ds,loc,1);rows.extend(v)
                second,v=message_audit(model.layer.second,first.entities,first.relations[:model.base.nrelation],g,model.inverse_original_ids,bundle,uid,ds,loc,2);rows.extend(v)
                # Compare content-related item cosine before/after, not a proof of harmful oversmoothing.
                pairs=expansion.ee[:2000]
                if pairs:
                    left=torch.tensor([bundle.entity2id[f'ex{i}'] for i,j in pairs],device=device);right=torch.tensor([bundle.entity2id[f'ex{j}'] for i,j in pairs],device=device)
                    co=lambda h:float(torch.nn.functional.cosine_similarity(h[left],h[right]).mean())
                    similarity.append(dict(dataset=ds,uid=uid,pairs=len(pairs),initial_cosine=co(initial.entities),layer1_cosine=co(first.entities),layer2_cosine=co(second.entities)))
                if uid is None:continue
                head=torch.tensor([bundle.entity2id[f'uid{uid}']],device=device)
                full=model.score_rec_all(head,itemids,model.encode_graph(g,initial=initial),bundle.relation2id['rec']).cpu().numpy()[0]
                old=saved[list(c.test).index(uid)]
                replays.append(dict(dataset=ds,uid=uid,max_abs_logit_error=float(np.max(np.abs(full-old))),top10_overlap=len(set(np.argsort(-full)[:10])&set(np.argsort(-old)[:10]))/10))
                if not np.allclose(full,old,atol=2e-4,rtol=2e-4):raise ValueError('Checkpoint score replay mismatch')
                for family in range(7):
                    if not (g.family==family).any():continue
                    keep=g.family!=family
                    masked=replace(g,**{k:getattr(g,k)[keep] for k in ('source','target','relation','direction','family')},graph_id=digest([g.graph_id,'diagnostic_mask',family]))
                    z=model.score_rec_all(head,itemids,model.encode_graph(masked,initial=initial),bundle.relation2id['rec']).cpu().numpy()[0]
                    for n in (10,50):
                        top,a,v=quality(c,uid,full,n);other,b,w=quality(c,uid,z,n)
                        masks.append(dict(dataset=ds,uid=uid,family=FAMILIES[family],N=n,top_set_overlap=len(set(top)&set(other))/n,Ada_full=a,Ada_masked=b,Ada_delta=b-a,NOV_delta=w-v))
                print('Message/mask audit:',ds,uid,flush=True)
        csvout('message_channels.csv',rows);csvout('sample_channel_masks.csv',masks);csvout('checkpoint_replay.csv',replays);csvout('related_item_similarity.csv',similarity)
        del model,ck,bundle,protocol,initial,first,second;torch.cuda.empty_cache()
    write_json(OUT/'message_scope.json',{'checkpoint':'R5 final epoch25','sample':'three test students per dataset at min, middle and max mean mastery; not population estimate',
      'norm':'per-family forward plus inverse transformed message /3 before LayerNorm; norm_share denominator is sum of family norms, not causal contribution',
      'mask':'frozen checkpoint; drop one entire family, retain global original degree/isolation and other-family degrees; no training',
      'device':str(device)})

def report():
    def read(name):
        with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    groups=read('student_group_deltas.csv');msg=read('message_channels.csv');mask=read('sample_channel_masks.csv');items=read('item_group_exposure.csv')
    parts=['<!doctype html><meta charset="utf-8"><title>关系统计与有效范围诊断</title><style>body{font:15px/1.8 Arial,"Microsoft YaHei";max-width:1350px;margin:30px auto;padding:20px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ccd}th{background:#edf3f8}section{margin:30px 0}.scroll{overflow:auto}</style><h1>关系统计与有效范围诊断</h1><p>2026-11-20。使用保存结果及R5 checkpoint，未训练模型。学生分组用训练学生属性三分位切点；检查N=5、10、20、50。以下为描述性异质性分析，不是因果效应、验证集或选参依据。</p><p>消息贡献是归一化后的表示尺度，不能等同于教育收益。关通道推断只在每数据集三位按掌握度选出的学生上进行；不外推到全体学生。组内DED以同一组的规则曝光为参照，组大小不同不宜直接比较覆盖率。</p>']
    def table(rows,keys):
        integer={'N','uid','students','items','directed_edges','active_nodes','receiver_nodes'}
        def fmt(k,v):
            if k not in integer:
                try:return f'{float(v):.4f}'
                except (ValueError,TypeError):pass
            return escape(str(v))
        return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(k,r[k])+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
    summary=OUT/'诊断结论与meta-path方向_20261120.md'
    if summary.exists():parts+=['<details open><summary>诊断结论与后续方向</summary><pre style="white-space:pre-wrap;font:inherit">'+escape(summary.read_text(encoding='utf-8'))+'</pre></details>']
    for ds in DATASETS:
        parts+=['<section><h2>'+ds+'</h2><h3>Top-10各学生组相对R0变化</h3>',table([r for r in groups if r['dataset']==ds and r['N']=='10' and r['comparison'] in ('R1-R0','R2-R0','R4-R0','R5-R0')],['attribute','group','students','comparison','Ada','KG4Ex-NOV-Set','DED','ItemCoverage','ListJaccardDistance'])]
        parts+=['<h3>训练基图第二层习题接收的消息</h3>',table([r for r in msg if r['dataset']==ds and r['snapshot']=='train_base' and r['layer']=='2' and r['receiver']=='exercise'],['family','directed_edges','active_nodes','mean_degree','mean_message_norm','norm_share','message_to_initial_ratio']),'<h3>抽样学生关闭通道后的Top-10变化</h3>',table([r for r in mask if r['dataset']==ds and r['N']=='10'],['uid','family','top_set_overlap','Ada_delta','NOV_delta']),'</section>']
        parts+=['<h3>Top-10习题类型曝光分配</h3>',table([r for r in items if r['dataset']==ds and r['N']=='10' and r['arm'] in ('R0','R1','R2','R4','R5')],['attribute','group','items','arm','exposure_share','rule_exposure_share','covered_fraction']),'<h3>测试学生第二层消息</h3>',table([r for r in msg if r['dataset']==ds and r['layer']=='2' and r['receiver']=='query_student'],['uid','family','active_nodes','mean_message_norm','norm_share'])]
    parts+=['<h2>后续重点</h2><p>异构图meta-path：基于这些诊断明确元路径的节点类型、关系类型与教育含义，再分别编码和聚合。当前尚未实现meta-path或按测试组选择结构；候选设计与证据边界见同目录总结。</p>']
    (OUT/'实验结果.html').write_text('\n'.join(parts),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','stats','messages','report'],default='all');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.stage in ('all','stats'):stats()
    if a.stage in ('all','messages'):messages()
    if a.stage in ('all','report'):report()
