"""Graph and sampling controls isolated from the frozen MAED-v2 source receipt."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.utils.data import Sampler

from debias.io import digest
from maed_v2.compgcn_layer import SemanticCompGCNLayer


class RecSampler(Sampler):
    """Replace only rec positive draws; every other dataset index appears once."""

    def __init__(self, dataset, rec, state, entity2id, difficulty, alpha, seed):
        self.seed = seed
        self.epoch = 0
        self.fixed = []
        self.groups = defaultdict(list)
        self.tails = {}
        frequencies = Counter(t for _, r, t in dataset.triples if r == rec)
        users = {entity2id[f"uid{u}"]: int(u) for u in state.train}
        items = {entity2id[f"ex{i}"]: i for i in range(len(state.q))}
        concepts = [tuple(np.flatnonzero(row)) for row in state.q]
        for index, (triple, offset) in enumerate(dataset.sample_index):
            head, relation, tail = dataset.triples[triple]
            if relation != rec or offset:
                self.fixed.append(index)
                continue
            uid, item = users[head], items[tail]
            band = int(np.floor(state.distance[uid, item] / .02))
            difficulty_band = int(np.floor(difficulty[item] / .1))
            self.groups[head, concepts[item], band, difficulty_band].append(index)
            self.tails[index] = tail
        self.size = len(dataset)
        self.probabilities = {}
        for key, indices in self.groups.items():
            weights = np.array([frequencies[self.tails[i]] ** -alpha for i in indices])
            self.probabilities[key] = weights / weights.sum()
        self.original_counts = frequencies
        self.eligible_draws = sum(
            len(indices) for indices in self.groups.values()
            if len({frequencies[self.tails[i]] for i in indices}) > 1
        )

    def __len__(self):
        return self.size

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        sampled = []
        for key, indices in self.groups.items():
            sampled.extend(rng.choice(indices, len(indices), p=self.probabilities[key]).tolist())
        self.draw_counts = Counter(self.tails[i] for i in sampled)
        return iter(rng.permutation(self.fixed + sampled).tolist())


def mask_messages(graph, family):
    """Drop message rows while retaining the original degree and self-loop policy."""
    keep = graph.family != family
    edges = {name: getattr(graph, name)[keep] for name in
             ("source", "target", "relation", "direction", "family")}
    return replace(graph, **edges, graph_id=digest([graph.graph_id, "mask", family]))


class RelationChannels(SemanticCompGCNLayer):
    """Normalize each relation family separately and reuse directional transforms."""

    def aggregate(self, h0, r0, graph, direction, output_ids=None, family=None):
        if family is not None or output_ids is not None:
            raise ValueError("Relation-channel experiments use full encoding")
        result = torch.zeros_like(h0)
        for channel in (0, 1, 2):
            keep = graph.family == channel
            degree = torch.bincount(graph.source[keep], minlength=graph.nentity)
            result = result + super().aggregate(
                h0, r0, replace(graph, degree=degree), direction, family=channel
            )
        return result


class ContentChannels(RelationChannels):
    def __init__(self, dimension, chunk):
        super().__init__(dimension, chunk)
        self.content = nn.Parameter(torch.empty(2, dimension))
        nn.init.xavier_normal_(self.content)

    def relation_initials(self, relations, inverse_original_ids):
        return torch.cat((super().relation_initials(relations, inverse_original_ids), self.content))


class TwoStepChannels(ContentChannels):
    def __init__(self, dimension, chunk):
        super().__init__(dimension, chunk)
        self.second = ContentChannels(dimension, chunk)

    def forward(self, entities, relations, graph, inverse_ids, **kwargs):
        first = super().forward(entities, relations, graph, inverse_ids, **kwargs)
        original = first.relations[:len(relations)]
        return self.second(first.entities, original, graph, inverse_ids, **kwargs)


def add_content_edges(graph, state, bundle, model):
    items, concepts = np.nonzero(state.q)
    device = graph.source.device
    item = torch.tensor([bundle.entity2id[f"ex{i}"] for i in items], device=device)
    kc = torch.tensor([bundle.entity2id[f"kc{i}"] for i in concepts], device=device)
    forward = torch.zeros_like(item)
    relation = model.base.nrelation + len(model.inverse_original_ids)
    source = torch.cat((graph.source, item, kc))
    return replace(
        graph, source=source, target=torch.cat((graph.target, kc, item)),
        direction=torch.cat((graph.direction, forward, forward + 1)),
        relation=torch.cat((graph.relation, forward + relation, forward + relation + 1)),
        family=torch.cat((graph.family, forward + 2, forward + 2)),
        degree=torch.bincount(source, minlength=graph.nentity),
        graph_id=digest([graph.graph_id, "Q", state.provenance["state_hash"]]),
    )
