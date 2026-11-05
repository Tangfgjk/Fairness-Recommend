"""Validate and align frozen data/scores. No checkpoint deserialization or inference."""
from dataclasses import dataclass, field
from pathlib import Path
import csv

import numpy as np

from debias.io import ROOT, read_json, sha256
from .core import ranking, products, head_mask


@dataclass
class Evidence:
    ctx: object
    pairs: np.ndarray
    scores: dict
    metrics: dict
    interventions: dict
    intervention_metrics: dict
    history_users: np.ndarray
    history_attempts: np.ndarray
    history_length: np.ndarray
    ability: np.ndarray
    item_degree: np.ndarray
    mechanism: dict
    sources: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.product=products(self.ctx.mastery,self.ctx.q)
        self.train_rule=np.argsort(self.ctx.distance[self.ctx.train],axis=1,kind='stable')
        self.test_rule=np.argsort(self.ctx.distance[self.ctx.test],axis=1,kind='stable')
        self.ranks={k:ranking(v) for k,v in self.scores.items()}
        self.intervention_ranks={k:ranking(v) for k,v in self.interventions.items()}

    def heads(self,settings):
        return head_mask(self.ctx.frequency,settings.head_fraction),head_mask(self.history_users,settings.head_fraction)


def load_evidence(dataset, merit_root, maed_root, compgcn_root):
    from debias.prepare import prepared
    from maed_v2.training import source_hash
    ctx,arrays,manifest=prepared(dataset)
    sources={}
    def track(path):
        p=Path(path).resolve()
        if not p.is_relative_to(ROOT.resolve()):raise ValueError(f'Input outside current project: {p}')
        key=p.relative_to(ROOT.resolve()).as_posix()
        if key not in sources:sources[key]=sha256(p)
        return sources[key]
    def read(path):
        track(path);return read_json(path)
    def require_hash(path,expected):
        if not expected or track(path)!=expected:raise ValueError(f'Input hash changed: {path}')
    for name,h in manifest['source_files'].items():require_hash(ROOT/name,h)
    pairroot=ROOT/'artifacts/debias_context'/dataset
    track(pairroot/'manifest.json');require_hash(pairroot/'pairs.npz',manifest['pairs_sha256'])
    track(pairroot/'matching_audit.json')
    if not len(arrays['evaluation']):raise ValueError('No fixed evaluation pairs')
    frequency=np.zeros(len(ctx.q),dtype=int)
    positives={int(u):set() for u in ctx.train}
    degree=np.zeros(len(ctx.q),dtype=int)
    with (ctx.graph/'triples.txt').open(encoding='utf-8-sig') as f:
        for line in f:
            h,r,t=line.split()
            if r=='rec':
                u,e=int(h[3:]),int(t[2:]);positives[u].add(e);frequency[e]+=1
            elif r.startswith('exfr'):
                if r=='exfr0.00':raise ValueError('Zero forgetting in training graph')
                degree[int(h[2:])]+=1
    if not np.array_equal(frequency,ctx.frequency):raise ValueError('Rec frequency differs')
    for u,es in positives.items():
        if len(es)!=50 or es!=set(np.argsort(ctx.distance[u],kind='stable')[:50]):
            raise ValueError('Stored rec50 does not match formal rule')
    all_users=set(map(int,np.r_[ctx.train,ctx.test]));train=set(map(int,ctx.train))
    history_length=np.zeros(len(ctx.mastery),dtype=int)
    history_attempts=np.zeros(len(ctx.q),dtype=int);historical_users=[set() for _ in ctx.q]
    with (ctx.raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            u,e=int(row['entity_id'][3:]),int(row['question'])
            if u not in all_users or not 0<=e<len(ctx.q):raise ValueError('History entity mapping differs')
            if (row['split'].lower()=='train')!=(u in train):raise ValueError('History split mismatch')
            history_length[u]+=1
            if u in train:
                history_attempts[e]+=1;historical_users[e].add(u)
    learner=ctx.graph/'semantic_kg_features/entity_features/learner_pedagogy.json'
    data=read(learner)['learners']
    ability=np.asarray([data[f'uid{u}']['theta_norm'] for u in range(len(ctx.mastery))],dtype=float)
    if not np.isfinite(ability).all():raise ValueError('Nonfinite MIRT ability')
    run_protocol=read(compgcn_root/'protocol.json')
    if run_protocol['source_hash']!=source_hash():raise ValueError('CompGCN source differs from archived run')
    folders={
        'E0':merit_root/dataset/'E0/seed2024',
        'M4':maed_root/dataset/'M4/seed2024',
        'C0':compgcn_root/dataset/'C0/seed2024',
        'C4':compgcn_root/dataset/'C4/seed2024'}
    checkpoint_hashes={}
    for method,p in folders.items():
        marker=read(p/'training_complete.json')
        if marker.get('epochs')!=25:raise ValueError(f'Incomplete training: {p}')
        hashes=marker.get('checkpoints',{'best.pt':marker.get('best_sha256')})
        for name,h in hashes.items():require_hash(p/name,h)
        checkpoint_hashes[method]=hashes['best.pt']

    def read_scores(path):
        entries=read(path);lookup={int(str(r['uid']).removeprefix('uid')):r['scores'] for r in entries}
        if len(lookup)!=len(entries) or set(lookup)!=set(map(int,ctx.test)):
            raise ValueError('Score UID population differs')
        a=np.asarray([lookup[int(u)] for u in ctx.test],dtype=float)
        if a.shape!=(len(ctx.test),len(ctx.q)) or not np.isfinite(a).all():
            raise ValueError('Score shape/nonfinite mismatch')
        return a

    scores={};metrics={}
    layouts={
        'E0':(folders['E0'],'E0'), 'M4':(folders['M4']/'best','M4'),
        'C0-A':(folders['C0']/'best/inference_A','C0'),
        'C0-B':(folders['C0']/'best/inference_B','C0'),
        'C4-B':(folders['C4']/'best/inference_B','C4')}
    for method,(p,trained) in layouts.items():
        score=p/'uid_ex_scores.json';meta=read(p/'score_provenance.json')
        require_hash(score,meta['score_sha256'])
        if meta['checkpoint_sha256']!=checkpoint_hashes[trained]:raise ValueError('Score checkpoint changed')
        if method.startswith('C'):
            if meta.get('source_hash')!=run_protocol['source_hash'] or meta.get('encoding_mode')!='full':
                raise ValueError('Unaccepted source/encoding for official scores')
            require_hash(score.with_suffix('.logits.npy'),meta['logits_sha256'])
        scores[method]=read_scores(score)
        marker=read(p/'eval/evaluation_complete.json')
        contract=marker['contract']
        if (contract.get('NOV')!='KG4Ex-NOV-Set' or contract.get('Ep_threshold')!=.5
            or contract.get('top_ns')!=list(range(5,51,5))
            or contract.get('pair_hash')!=manifest['pairs_sha256']
            or contract.get('context_id')!=manifest['context_id']):
            raise ValueError('Evaluation NOV/Ep/pair/population protocol differs')
        require_hash(score,marker['contract']['scores_sha256'])
        require_hash(p/'eval/metrics.json',marker['metrics_sha256'])
        m=read(p/'eval/metrics.json')
        if m['context_hash']!=ctx.fingerprint or m['test_users']!=len(ctx.test):
            raise ValueError('Metric context differs')
        for n in range(5,51,5):
            people=[r for r in m['per_user'] if r['N']==n]
            if len(people)!=len(ctx.test) or {r['uid'] for r in people}!=set(map(int,ctx.test)):
                raise ValueError('Incomplete individual metrics')
            if any(not all(np.isfinite(r[k]) for k in ('Ada','KG4Ex-NOV-Set','Ep_t0.5')) for r in people):
                raise ValueError('Missing/nonfinite individual quality')
        official=np.asarray([r['exercises'] for r in m['ranked_top50']])
        if [r['uid'] for r in m['ranked_top50']]!=ctx.test.tolist() or not np.array_equal(official,ranking(scores[method])[:,:50]):
            raise ValueError('Saved metric ranking differs from official score')
        metrics[method]=m

    audit=folders['C0']/'diagnostics/best_C0';receipt=read(audit/'audit_complete.json')
    if receipt['checkpoint_sha256']!=checkpoint_hashes['C0'] or receipt.get('source_hash')!=run_protocol['source_hash']:
        raise ValueError('Mechanism source/checkpoint mismatch')
    for name,h in receipt['outputs'].items():require_hash(audit/name,h)
    interventions={};intervention_metrics={}
    for name in ('B_full','B_no_neighbors','semantic_current_C0'):
        track(audit/f'{name}.logits.npy');a=np.load(audit/f'{name}.logits.npy',allow_pickle=False)
        if a.shape!=(len(ctx.test),len(ctx.q)) or not np.isfinite(a).all():raise ValueError('Bad intervention scores')
        m=read(audit/f'{name}.metrics.json')
        if [r['uid'] for r in m['ranked_top50']]!=ctx.test.tolist():raise ValueError('Intervention UID order changed')
        if not np.array_equal(np.asarray([r['exercises'] for r in m['ranked_top50']]),ranking(a)[:,:50]):
            raise ValueError('Intervention ranking differs from cached metrics')
        interventions[name]=a;intervention_metrics[name]=m
    mechanism=read(audit/'mechanism.json');read(audit/'base_encoding.json')
    if mechanism.get('parameters_updated') is not False:raise ValueError('Not a fixed-checkpoint audit')
    cache_difference={'max_abs_logit_difference':float(np.max(np.abs(scores['C0-B']-interventions['B_full']))),
        'ordered_topN_changed_students':{str(n):int(np.any(ranking(scores['C0-B'])[:,:n]!=ranking(interventions['B_full'])[:,:n],axis=1).sum()) for n in (5,10,50)}}
    return Evidence(ctx,arrays['evaluation'],scores,metrics,interventions,intervention_metrics,
        np.asarray([len(s) for s in historical_users]),history_attempts,history_length,ability,degree,
        mechanism,sources,{'dataset':dataset,'context_hash':ctx.fingerprint,'pair_hash':manifest['pairs_sha256'],
            'matching':manifest['contract']['matching'],'checkpoint_hashes':checkpoint_hashes,
            'C0_B_official_vs_independent_audit':cache_difference,
            'training':False,'inference':False,'optimizer_updates':0})
