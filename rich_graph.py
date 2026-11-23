"""Q-projected and observed-history edges, isolated from frozen source receipts."""
import csv
from collections import defaultdict
from dataclasses import replace
import numpy as np
import torch
from torch import nn
from debias.io import digest
from maed_v2.compgcn_layer import SemanticCompGCNLayer

ARMS = {'R0':(), 'R1':('exercise',), 'R2':('concept',),
        'R3':('exercise','concept'), 'R4':('history',),
        'R5':('exercise','concept','history')}

def projected_pairs(q, axis, k=10):
    """Symmetric union of top-k positive Jaccard neighbors; ID-stable ties."""
    if k < 1: raise ValueError('Positive neighbor budget required')
    x=np.asarray(q,dtype=np.int64)
    if axis==1: x=x.T
    elif axis!=0: raise ValueError('axis must be 0 or 1')
    intersection=x@x.T
    sizes=x.sum(1)
    union=sizes[:,None]+sizes[None,:]-intersection
    sim=np.divide(intersection,union,out=np.zeros_like(intersection,dtype=float),where=union>0)
    np.fill_diagonal(sim,0)
    pairs=set()
    for i,row in enumerate(sim):
        for j in np.argsort(-row,kind='stable')[:k]:
            if row[j]>0: pairs.add((min(i,int(j)),max(i,int(j))))
    return sorted(pairs)

class RichLayer(SemanticCompGCNLayer):
    """Two layers, fixed parameter budget across all six arms.

    Each family has symmetric degree normalization. Family sums retain the
    preceding G3 fusion convention; edge weights are not Jaccard multipliers.
    """
    def __init__(self,dimension=200,chunk_size=16384,second=True):
        super().__init__(dimension,chunk_size)
        # covers + exercise-related + concept-related + correct + wrong;
        # each has forward/inverse embeddings. No new supervised relation IDs.
        self.extra=nn.Parameter(torch.empty(10,dimension))
        nn.init.xavier_normal_(self.extra)
        self.second=RichLayer(dimension,chunk_size,False) if second else None

    def relation_initials(self,relations,inverse_ids):
        return torch.cat((super().relation_initials(relations,inverse_ids),self.extra))

    def aggregate(self,h,r,g,direction,output_ids=None,family=None):
        if output_ids is not None or family is not None: raise ValueError('Full graph encoding required')
        result=torch.zeros_like(h)
        for channel in range(7):
            keep=g.family==channel
            degree=torch.bincount(g.source[keep],minlength=g.nentity)
            result=result+super().aggregate(h,r,replace(g,degree=degree),direction,family=channel)
        return result

    def forward(self,h,r,g,inverse_ids,**kwargs):
        result=super().forward(h,r,g,inverse_ids,**kwargs)
        if self.second is not None:
            result=self.second(result.entities,result.relations[:len(r)],g,inverse_ids,**kwargs)
        return result

class GraphExpansion:
    def __init__(self,ctx,bundle,arm,k=10):
        self.flags=ARMS[arm];self.bundle=bundle;self.ctx=ctx
        e=lambda i:bundle.entity2id[f'ex{i}']
        c=lambda i:bundle.entity2id[f'kc{i}']
        self.static=[(e(i),c(j),0) for i,j in zip(*np.nonzero(ctx.q))]
        self.ee=projected_pairs(ctx.q,0,k);self.cc=projected_pairs(ctx.q,1,k)
        if 'exercise' in self.flags:self.static += [(e(i),e(j),1) for i,j in self.ee]
        if 'concept' in self.flags:self.static += [(c(i),c(j),2) for i,j in self.cc]
        self.history=defaultdict(set)
        train=set(map(int,ctx.train));test=set(map(int,ctx.test))
        # No frequency/count weighting or new historical summary features.
        if 'history' in self.flags:
            with (ctx.raw/'interactions_all.csv').open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    uid=int(row['entity_id'].removeprefix('uid'));item=int(row['question'])
                    split=row['split'].lower();response=float(row['response'])
                    if response not in (0.,1.) or not 0<=item<len(ctx.q):raise ValueError('Invalid history')
                    if (split=='train' and uid not in train) or (split=='test' and uid not in test) or split not in ('train','test'):
                        raise ValueError('History cohort mismatch')
                    self.history[uid].add((bundle.entity2id[f'uid{uid}'],e(item),3 if response==1 else 4))
        self.training_history=sorted(t for u in ctx.train for t in self.history[int(u)])
        self.receipt={'arm':arm,'neighbor_budget':k,'projection':'positive Q-Jaccard top-k symmetric union; binary messages',
            'exercise_pairs':len(self.ee),'concept_pairs':len(self.cc),'static_rows':len(self.static),
            'train_history_rows':len(self.training_history),'context_hash':ctx.fingerprint,
            'history_policy':'deduplicate uid/item/outcome; train base plus single query history; endpoint snapshot',
            'static_hash':digest(self.static),'train_history_hash':digest(self.training_history)}

    def __call__(self,g,model):
        rows=list(self.static)+self.training_history
        if g.protocol=='B':
            if g.query_uid not in set(map(int,self.ctx.test)):raise ValueError('Unknown test query')
            rows+=sorted(self.history[int(g.query_uid)])
        elif g.protocol!='train':raise ValueError('Unsupported graph protocol')
        if not rows:return g
        data=torch.tensor(rows,dtype=torch.long,device=g.source.device)
        s,t,kind=data.T
        offset=model.base.nrelation+len(model.inverse_original_ids)
        rel=offset+2*kind
        source=torch.cat((g.source,s,t))
        return replace(g,source=source,target=torch.cat((g.target,t,s)),
            relation=torch.cat((g.relation,rel,rel+1)),
            direction=torch.cat((g.direction,torch.zeros_like(s),torch.ones_like(s))),
            family=torch.cat((g.family,kind+2,kind+2)),degree=torch.bincount(source,minlength=g.nentity),
            graph_id=digest([g.graph_id,self.receipt,digest(rows)]))
