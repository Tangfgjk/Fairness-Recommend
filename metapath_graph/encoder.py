"""Factored path instances, shared CompGCN operators, and student-only gating."""
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from maed_v2.compgcn_layer import LayerOutput, SemanticCompGCNLayer
from . import ARMS
from .graph import PATHS, compile_hops, path_counts, validate_graph


def knowledge_only_common(common, h0, original_relations, graph, inverse_ids, kc_ids):
    """Exact common two-layer KC output; second layer restricts receivers, not degrees."""
    # Call the single-layer base implementation, bypassing RichLayer's recursion.
    first = SemanticCompGCNLayer.forward(common, h0, original_relations, graph, inverse_ids)
    second = common.second
    r0 = second.relation_initials(first.relations[:len(original_relations)], inverse_ids)
    r1 = .5*r0 + .5*(r0 @ second.w_relation)
    messages = []
    # With the validated six-family schema, only covers-forward and mastery-inverse
    # have KC receivers. Degree normalization still counts BOTH directions.
    for family, direction, matrix in ((2, 0, second.w_forward), (0, 1, second.w_inverse)):
        degree = torch.bincount(graph.source[graph.family == family], minlength=graph.nentity)
        view = replace(graph, degree=degree)
        summed = SemanticCompGCNLayer.aggregate(second, first.entities, r0, view, direction,
                                               output_ids=kc_ids, family=family)
        messages.append(summed @ matrix)
    initial = first.entities[kc_ids]
    candidate = torch.tanh(second.norm((messages[0]+messages[1]+initial @ second.w_loop)/3))
    values = torch.where((graph.degree[kc_ids] > 0)[:, None], .5*initial+.5*candidate, initial)
    return LayerOutput(h0.index_copy(0, kc_ids, values), r1)


def product_sum(h, relations, hop, stage):
    """Sum per-edge products before each shared directional matrix multiplication."""
    out = torch.zeros_like(h)
    for direction, matrix in ((0, stage.w_forward), (1, stage.w_inverse)):
        keep = hop.direction == direction
        src, dst, rel, alpha = (v[keep] for v in (hop.source, hop.target, hop.relation, hop.alpha))
        if not len(src):
            continue
        summed = torch.zeros_like(h)
        for start in range(0, len(src), stage.chunk_size):
            stop = start + stage.chunk_size

            def block(a, r, s=src[start:stop], t=dst[start:stop], rid=rel[start:stop], w=alpha[start:stop]):
                msg = a[s] * r[rid] * w[:, None]
                return a.new_zeros(a.shape).index_add(0, t, msg)

            piece = checkpoint(block, h, relations, use_reentrant=False, preserve_rng_state=False) if (
                stage.recompute and torch.is_grad_enabled() and (h.requires_grad or relations.requires_grad)
            ) else block(h, relations)
            summed = summed + piece
        out = out + summed @ matrix
    return out


def encode_path(h0, r0, r1, hops, selectors, first, second):
    """Exact weighted mean of the one-/two-hop instances in the frozen design."""
    hop1 = hops[selectors[0]]
    value = product_sum(h0, r0, hop1, first)
    mass = hop1.mass()
    if len(selectors) == 2:
        value = value + mass[:, None] * (h0 @ first.w_loop)
        value = product_sum(value, r1, hops[selectors[1]], second)
        mass = hops[selectors[1]].mass(mass)
    elif len(selectors) != 1:
        raise ValueError("Only declared one-/two-hop paths are supported")
    valid = mass > 0
    denominator = torch.where(valid, mass, torch.ones_like(mass))
    return value / denominator[:, None], valid


def equal_weights(valid, dtype):
    return valid.to(dtype) / valid.sum(1, keepdim=True).clamp_min(1)


class StudentGate(nn.Module):
    def __init__(self, dimension, hidden=64):
        super().__init__()
        self.initial = nn.Linear(dimension, hidden, bias=False)
        self.path = nn.Linear(dimension, hidden, bias=False)
        self.path_bias = nn.Parameter(torch.zeros(4, hidden))
        self.output = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, h0, paths, valid):
        logits = self.output(torch.tanh(self.initial(h0)[:, None] + self.path(paths) + self.path_bias)).squeeze(-1)
        masked = logits.masked_fill(~valid, -torch.inf)
        masked = torch.where(valid.any(1, keepdim=True), masked, torch.zeros_like(masked))
        return torch.softmax(masked, dim=1).masked_fill(~valid, 0)


class MetaPathEncoder(nn.Module):
    def __init__(self, common, entity_kinds, arm, *, relation_families, relation_directions, gate_seed=2024):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown meta-path arm")
        self.common = common
        self.dimension = common.dimension
        self.arm = arm
        self.register_buffer("entity_kinds", entity_kinds.clone())
        self.register_buffer("relation_families", relation_families.clone())
        self.register_buffer("relation_directions", relation_directions.clone())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(gate_seed + 772024)
            self.gate = StudentGate(self.dimension) if arm == "MP2" else None
        self._compiled = None
        self._graph = None
        self._key = None
        self._disabled = ()

    def _apply(self, fn):
        self._compiled = self._graph = self._key = None
        return super()._apply(fn)

    @contextmanager
    def mask_paths(self, disabled):
        disabled = tuple(disabled)
        if self.arm == "MP0" or any(p not in range(4) for p in disabled):
            raise ValueError("Invalid path intervention")
        previous = self._disabled
        self._disabled = disabled
        try:
            yield
        finally:
            self._disabled = previous

    def _hops(self, graph, dtype, *, compile_paths=True):
        key = (graph.tensor_versions(), dtype, graph.source.device)
        if self._graph is not graph or self._key != key:
            validate_graph(graph, self.entity_kinds, self.relation_families, self.relation_directions)
            self._compiled = None
            self._graph, self._key = graph, key
        if compile_paths and self._compiled is None:
            self._compiled = compile_hops(graph, dtype)
        return self._compiled

    def support_counts(self, graph):
        """Structural counts only; call outside the timed scoring interval."""
        if self.arm == 'MP0':
            return None
        hops = self._hops(graph, self.common.w_forward.dtype)
        return {name: torch.stack([path_counts(hops, selectors) for selectors in group], 1)
                for name, group in PATHS.items()}

    def forward(self, h0, original_relations, graph, inverse_ids, *, output_ids=None,
                neighbors=True, diagnostics=False):
        if output_ids is not None or not neighbors:
            raise ValueError("Meta-path models require full graphs; use the model bypass for semantic scoring")
        if self.arm == "MP0":
            self._hops(graph, h0.dtype, compile_paths=False)
            common = self.common(h0, original_relations, graph, inverse_ids)
            return LayerOutput(common.entities, common.relations,
                               {"arm": self.arm, "path_weights": None} if diagnostics else None)
        hops = self._hops(graph, h0.dtype)
        common = knowledge_only_common(self.common, h0, original_relations, graph, inverse_ids,
                                       torch.where(self.entity_kinds == 2)[0])
        first, second = self.common, self.common.second
        r0 = first.relation_initials(original_relations, inverse_ids)
        updated = .5 * r0 + .5 * (r0 @ first.w_relation)
        r1 = second.relation_initials(updated[:len(original_relations)], inverse_ids)
        entities = common.entities
        extra = {"arm": self.arm, "disabled": list(self._disabled)} if diagnostics else None
        for name, kind in (("student", 0), ("exercise", 1)):
            ids = torch.where(self.entity_kinds == kind)[0]
            candidates, masks = [], []
            for selectors in PATHS[name]:
                value, valid = encode_path(h0, r0, r1, hops, selectors, first, second)
                candidate = torch.tanh(second.norm(value[ids]))
                candidates.append(candidate)
                masks.append(valid[ids])
            paths = torch.stack(candidates, dim=1)
            valid = torch.stack(masks, dim=1)
            if self._disabled:
                valid = valid.clone()
                valid[:, list(self._disabled)] = False
            weights = self.gate(h0[ids], paths, valid) if name == "student" and self.gate is not None else equal_weights(valid, h0.dtype)
            fused = .5 * h0[ids] + .5 * (paths * weights[:, :, None]).sum(1)
            fused = torch.where(valid.any(1)[:, None], fused, h0[ids])
            entities = entities.index_copy(0, ids, fused)
            if diagnostics:
                extra[name] = {"ids": ids, "weights": weights, "valid": valid}
        return LayerOutput(entities, common.relations, extra)
