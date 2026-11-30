"""Frozen MP2 student-fusion interventions; no changes to archived model code."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch


def fixed_weights(prior, valid, dtype):
    """Mask unavailable paths, renormalize; equal fallback when remaining mass is zero."""
    prior = torch.as_tensor(prior, device=valid.device, dtype=dtype)
    if prior.shape != (4,) or valid.shape[-1] != 4 or not torch.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0:
        raise ValueError('Expected four finite nonnegative weights with positive total')
    mass = valid.to(dtype) * prior
    total = mass.sum(-1, keepdim=True)
    equal = valid.to(dtype) / valid.sum(-1, keepdim=True).clamp_min(1)
    return torch.where(total > 0, mass / total.clamp_min(torch.finfo(dtype).tiny), equal)


@contextmanager
def capture_gate(gate, row):
    """Capture one query's pre-fusion tensors, without changing the gate result."""
    snapshot = SimpleNamespace(calls=0)

    def hook(module, args, output):
        h0, paths, valid = args
        snapshot.calls += 1
        snapshot.h0 = h0[row].detach().clone()
        snapshot.paths = paths[row].detach().clone()
        snapshot.valid = valid[row].detach().clone()
        snapshot.learned = output[row].detach().clone()

    handle = gate.register_forward_hook(hook)
    try:
        yield snapshot
    finally:
        handle.remove()


def replace_query_fusion(encoded, entity, snapshot, weights):
    """All path computations precede the final gate; other entity rows stay exact."""
    if snapshot.calls != 1 or weights.shape != snapshot.valid.shape:
        raise ValueError('Expected exactly one captured student gate invocation')
    if (weights[~snapshot.valid] != 0).any() or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid fusion weights')
    if snapshot.valid.any():
        if not torch.isclose(weights.sum(), weights.new_tensor(1.), atol=1e-6):
            raise ValueError('Nonempty path weights must sum to one')
        head = .5 * snapshot.h0 + .5 * (snapshot.paths * weights[:, None]).sum(0)
    else:
        head = snapshot.h0
    ids = torch.tensor([entity], device=head.device, dtype=torch.long)
    return replace(encoded, entities=encoded.entities.index_copy(0, ids, head[None]))


@torch.no_grad()
def query_variants(model, bundle, factory, uid, initial, prior, *, reference_check=False):
    """One B graph encode, three decoder calls; optionally verify two full encodes."""
    if model.training or model.layer.arm != 'MP2':
        raise ValueError('Frozen eval MP2 required')
    device = initial.entities.device
    graph = factory.build_query(int(uid)).to(device)
    entity = bundle.entity2id[f'uid{uid}']
    students = torch.where(model.layer.entity_kinds == 0)[0]
    row = int(torch.where(students == entity)[0].item())
    with capture_gate(model.layer.gate, row) as snap:
        encoded = model.encode_graph(graph, initial=initial, diagnostics=True)
    head = torch.tensor([entity], device=device)
    count = sum(name.startswith('ex') for name in bundle.entity2id)
    items = torch.tensor([bundle.entity2id[f'ex{i}'] for i in range(count)], device=device)
    variants = {'original': snap.learned, 'mean': fixed_weights(prior, snap.valid, snap.h0.dtype),
                'equal': fixed_weights([1., 1., 1., 1.], snap.valid, snap.h0.dtype)}
    scores, weights, proof = {}, {}, {}
    for name, w in variants.items():
        changed = encoded if name == 'original' else replace_query_fusion(encoded, entity, snap, w)
        scores[name] = model.score_rec_all(head, items, changed, bundle.relation2id['rec'])[0].cpu().numpy()
        weights[name] = w.cpu().numpy()
        if reference_check and name != 'original':
            def override(module, args, output):
                result = output.clone()
                result[row] = fixed_weights(prior if name == 'mean' else [1., 1., 1., 1.], args[2][row], output.dtype)
                return result
            handle = model.layer.gate.register_forward_hook(override)
            try:
                full = model.encode_graph(graph, initial=initial)
            finally:
                handle.remove()
            torch.testing.assert_close(changed.entities, full.entities, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(changed.relations, full.relations, rtol=0, atol=0)
            logits = model.score_rec_all(head, items, full, bundle.relation2id['rec'])[0].cpu().numpy()
            np.testing.assert_allclose(scores[name], logits, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(np.argsort(-scores[name], kind='stable')[:50], np.argsort(-logits, kind='stable')[:50])
            proof[name] = {'full_encode_equivalent': True, 'max_logit_error': float(np.max(np.abs(scores[name] - logits)))}
    return scores, weights, snap.valid.cpu().numpy(), proof


@torch.no_grad()
def training_mean(model, bundle, factory, train, initial):
    if model.training:
        raise ValueError('Training-cohort reference still requires eval mode')
    graph = factory.build_training().to(initial.entities.device)
    encoded = model.encode_graph(graph, initial=initial, diagnostics=True)
    diag = encoded.diagnostics['student']
    wanted = {bundle.entity2id[f'uid{int(u)}'] for u in train}
    rows = torch.tensor([int(i) in wanted for i in diag['ids'].cpu()], device=initial.entities.device)
    assert int(rows.sum()) == len(train)
    nonempty = diag['valid'][rows].any(1)
    if not nonempty.any():
        raise ValueError('No supported training student for mean weights')
    prior = diag['weights'][rows][nonempty].double().mean(0)
    return (prior / prior.sum()).cpu().numpy(), {'students': len(train), 'supported_students': int(nonempty.sum()),
        'source': 'Frozen MP2, eval mode, training base graph only; no test students or evaluation labels'}
