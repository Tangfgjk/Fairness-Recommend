"""One real MP2 update and B scoring per dataset; never formal training."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F

from debias.io import ROOT, DATASETS, digest, model_modules, read_json, write_json
from debias.prepare import prepared
from maed.state import load_state
from scripts.run_graph_causal_debias import read_reference, verify_reference_graph
from metapath_graph.experiment import DEFAULT_RUN, HISTORY, EpochIndices, export_scores, implementation_sources
from metapath_graph.model import build_model
from metapath_graph.diagnostics import gradient_summary
from graph_causal import RecSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--run-id', default=DEFAULT_RUN)
    args = parser.parse_args()
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        raise ValueError('Invalid run ID')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    state = load_state(args.dataset)
    ctx, *_ = prepared(args.dataset)
    stamp = {'sources': implementation_sources(), 'state':state.provenance['state_hash'], 'context':ctx.fingerprint,'device':args.device}
    output = ROOT/'runs'/args.run_id/'engineering'/f'{args.dataset}.json'
    if output.exists():
        receipt=read_json(output)
        if receipt.get('contract') == stamp:
            if not receipt.get('passed') or receipt.get('proof_hash') != digest({k:v for k,v in receipt.items() if k!='proof_hash'}):
                raise ValueError('Engineering receipt changed')
            print('Verified engineering receipt:',args.dataset,flush=True)
            return
    ref = read_reference(state,HISTORY/args.dataset/'C0/seed2024/best.pt')
    cfg=dict(ref['config'])
    model,bundle,protocol,factory=build_model(state,ctx,cfg,ref['assets']['chunk_size'],2024,device,'MP2')
    verify_reference_graph(protocol,ref)
    del ref
    original=model_modules()
    triples=original.read_triples(state.graph/'triples.txt',bundle.entity2id,bundle.relation2id)
    dataset=original.TripleDataset(triples,bundle.id2relation,bundle.exercise_entity_ids.cpu().tolist(),
        original.build_positive_tails_by_hr(triples),cfg['negative_ratio'],2024)
    sampler=RecSampler(dataset,bundle.relation2id['rec'],state,bundle.entity2id,ctx.difficulty,0.,2024)
    schedule=EpochIndices(sampler,0)
    sample_rows=[dataset[int(i)] for i in schedule.indices[:cfg['bs']]]
    head,relation,tail,labels=[torch.stack(values).to(device) for values in zip(*sample_rows)]
    sampling_hash=schedule.checksum
    del dataset,sampler,schedule,sample_rows,triples
    graph=factory.build_training().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    model.train()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    started=time.perf_counter()
    encoded=model.encode_graph(graph)
    loss=F.binary_cross_entropy(torch.sigmoid(model.score_logits(head,relation,tail,encoded)),labels)
    loss.backward()
    gradients=gradient_summary(model)
    if not torch.isfinite(loss) or not all(r['finite'] for r in gradients.values()):
        raise FloatingPointError('Nonfinite real-data update')
    if any(gradients[g]['norm']<=0 for g in ('semantic_and_decoder','compgcn','student_gate')):
        raise ValueError('Missing real-data gradient')
    optimizer.step()
    if device.type=='cuda':torch.cuda.synchronize(device)
    training={'loss':float(loss.detach()),'seconds':time.perf_counter()-started,'gradients':gradients,
              'batch_size':len(labels),'configured_batch_size':cfg['bs'],'negative_labels':int((labels==0).sum()),
              'sampling_sha256':sampling_hash,
              'peak_cuda_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
    del encoded,optimizer
    model.zero_grad(set_to_none=True)
    query_uids=state.test[:1]
    exported=export_scores(model,bundle,factory,state,device,uids=query_uids,progress=False)
    a,weights,valid,resource=exported.scores,exported.weights,exported.valid,exported.resources
    if not np.isfinite(a).all() or not np.allclose(weights.sum(1),1):raise ValueError('Invalid real-data export')
    with torch.no_grad():
        g=factory.build_query(int(query_uids[0])).to(device)
        encoded=model.encode_graph(g)
        exercise_ids=torch.tensor([bundle.entity2id[f'ex{i}'] for i in range(len(state.q))],device=device)
        heads=torch.full_like(exercise_ids,bundle.entity2id[f'uid{query_uids[0]}'])
        rec=torch.full_like(heads,bundle.relation2id['rec'])
        aligned=model.score_logits(heads,rec,exercise_ids,encoded).cpu().numpy()
    error=float(np.abs(a[0]-aligned).max())
    if error>1e-4:raise ValueError(f'Full-catalog/aligned scoring differ: {error}')
    proof={'contract':stamp,'passed':True,'scope':'One disposable real MP2 full configured batch (original negatives) plus one B query; no formal epoch/checkpoint',
                       'update':training,'inference':resource,'aligned_logit_max_error':error,
                       'query_uid':int(query_uids[0]),'weights':weights.tolist(),'valid':valid.tolist()}
    write_json(output,{**proof,'proof_hash':digest(proof)})
    print('Real MP2 engineering passed:',args.dataset,training,flush=True)


if __name__=='__main__':main()
