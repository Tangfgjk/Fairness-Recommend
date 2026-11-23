"""Six controlled rich-graph arms, inherited ConvE inputs and supervised protocol."""
from run_graph_causal_debias import *
import rich_graph
from rich_graph import RichLayer, GraphExpansion, ARMS


def expanded_scores(model,bundle,protocol,state,device,expansion):
    model.eval()
    items=torch.tensor([bundle.entity2id[f'ex{i}'] for i in range(len(state.q))],device=device)
    rows=[]
    with torch.no_grad():
        initial=model.semantic_initials()
        for uid in tqdm(state.test,desc='Rich graph B inference'):
            graph=expansion(protocol.query(int(uid)).to(device),model)
            head=torch.tensor([bundle.entity2id[f'uid{uid}']],device=device)
            encoded=model.encode_graph(graph,initial=initial)
            rows.append(model.score_rec_all(head,items,encoded,bundle.relation2id['rec']).cpu().numpy()[0])
    return np.stack(rows)


def train_arm(state, reference, output, ctx, arrays, args, contract, graph_name, alpha, quality_reference):
    cfg = dict(reference["config"], seed=args.seed)
    chunk = reference["assets"]["chunk_size"]
    device = torch.device(args.device)
    model, bundle, protocol = build_runtime(state, cfg, chunk, args.seed, device)
    verify_reference_graph(protocol, reference)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed + 240024)
        layer = RichLayer(model.layer.dimension, chunk)
    layer.load_state_dict(model.layer.state_dict(), strict=False)
    model.layer = layer.to(device=device, dtype=model.base.b.dtype)
    expansion = GraphExpansion(ctx, bundle, args.arm, args.neighbors)
    write_json(output / "graph_receipt.json", expansion.receipt)
    graph = expansion(protocol.base.to(device), model)
    original = model_modules()
    triples = original.read_triples(state.graph / "triples.txt", bundle.entity2id, bundle.relation2id)
    dataset = original.TripleDataset(
        triples, bundle.id2relation, bundle.exercise_entity_ids.cpu().tolist(),
        original.build_positive_tails_by_hr(triples), cfg["negative_ratio"], args.seed,
    )
    sampler = RecSampler(dataset, bundle.relation2id["rec"], state, bundle.entity2id,
                         ctx.difficulty, alpha, args.seed)
    loader = DataLoader(dataset, batch_size=cfg["bs"], sampler=sampler)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    last = output / "last.pt"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["contract_hash"] != digest(contract):
            raise ValueError("Training checkpoint belongs to a different experiment")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        start = ck["epoch"]
    if alpha and not sampler.eligible_draws:
        raise ValueError("No training stratum contains both higher- and lower-frequency items")
    for epoch in range(start, cfg["epochs"]):
        model.train()
        sampler.epoch = epoch
        loss_sum = 0.
        for h, r, t, labels in tqdm(loader, desc=f"{args.arm} epoch {epoch + 1}/{cfg['epochs']}"):
            h, r, t, labels = (value.to(device) for value in (h, r, t, labels))
            optimizer.zero_grad(set_to_none=True)
            encoded = model.encode_graph(graph)
            probabilities = torch.sigmoid(model.score_logits(h, r, t, encoded))
            loss = F.binary_cross_entropy(probabilities, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite supervised loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        names = bundle.id2entity
        write_json(output / "epochs" / f"{epoch + 1:03d}.json", {
            "loss": loss_sum / len(loader), "batches": len(loader),
            "original_rec_counts": {names[k]: v for k, v in sampler.original_counts.items()},
            "draw_counts": {names[k]: v for k, v in sampler.draw_counts.items()},
            "eligible_draws": sampler.eligible_draws, "total_rec_draws": sum(sampler.draw_counts.values()),
        })
        atomic_checkpoint(last, {"contract_hash": digest(contract), "epoch": epoch + 1,
                                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "rng": rng_state()})
    scores = expanded_scores(model, bundle, protocol, state, device, expansion)
    report(output, ctx, arrays["evaluation"], scores, quality_reference=quality_reference)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=DATASETS,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--seed',type=int,default=2024)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--neighbors',type=int,default=10)
    parser.add_argument('--run-id',default='rich_graph_seed2024_20261113')
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id) or args.neighbors<1 or not 0<=args.seed<2**32:
        parser.error('Invalid run ID, neighbor budget or seed')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    state=load_state(args.dataset)
    path=HISTORY/args.dataset/'C0/seed2024/best.pt'
    reference=read_reference(state,path)
    ctx,arrays,manifest=prepared(args.dataset)
    e0=ROOT/'runs/merit_frequency_20261022'/args.dataset/'E0/seed2024/uid_ex_scores.json'
    output=ROOT/'runs'/args.run_id/args.dataset/args.arm/f'seed{args.seed}'
    contract={'dataset':args.dataset,'arm':args.arm,'seed':args.seed,'device':args.device,
        'neighbors':args.neighbors,'reference_sha256':sha256(path),'reference_config':reference['config'],
        'state_hash':state.provenance['state_hash'],'context_id':manifest['context_id'],
        'pairs_sha256':manifest['pairs_sha256'],'quality_reference':sha256(e0),
        'source':[sha256(__file__),sha256(rich_graph.__file__),sha256(graph_causal.__file__),
                  sha256(ROOT/'scripts/run_graph_causal_debias.py'),source_hash()]}
    if args.prepare:
        model,bundle,protocol=build_runtime(state,reference['config'],reference['assets']['chunk_size'],args.seed,torch.device('cpu'))
        verify_reference_graph(protocol,reference)
        expansion=GraphExpansion(ctx,bundle,args.arm,args.neighbors)
        for g in [protocol.base,protocol.query(int(state.test[0]))]:
            expanded=expansion(g,model)
            if len(expanded.source)!=len(expanded.relation):raise ValueError('Graph edge mismatch')
        write_json(output/'preflight.json',{'contract':contract,'graph':expansion.receipt})
        print(expansion.receipt,flush=True);return
    lock_json(output/'run_config.json',contract)
    complete=output/'complete.json'
    if complete.exists():
        receipt=read_json(complete)
        if not all(sha256(output/n)==v for n,v in receipt['outputs'].items()):raise ValueError('Completed output changed')
        print('Verified complete:',output);return
    quality_reference=evaluate(ctx,load_scores(e0,ctx),arrays['evaluation'])
    if args.arm=='R2' and not projected_concepts(ctx):
        import shutil
        base=output.parent.parent/'R0'/f'seed{args.seed}'
        receipt=read_json(base/'complete.json')
        other=read_json(base/'run_config.json')
        if {k:v for k,v in other.items() if k!='arm'}!={k:v for k,v in contract.items() if k!='arm'}:
            raise ValueError('R0 alias configuration differs')
        if not all(sha256(base/n)==v for n,v in receipt['outputs'].items()):raise ValueError('R0 changed')
        for name in ['metrics.json','logits.npy']:shutil.copyfile(base/name,output/name)
        write_json(output/'alias.json',{'source':str(base),'reason':'No nonself concept co-occurrence edges','source_complete_sha256':sha256(base/'complete.json')})
        write_json(complete,{'outputs':{p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='complete.json'}})
        print('Equivalent empty-channel arm reused:',output);return
    train_arm(state,reference,output,ctx,arrays,args,contract,args.arm,0.,quality_reference)
    write_json(complete,{'outputs':{p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='complete.json'}})
    print(output,flush=True)

def projected_concepts(ctx):
    return rich_graph.projected_pairs(ctx.q,1)

if __name__=='__main__':main()
