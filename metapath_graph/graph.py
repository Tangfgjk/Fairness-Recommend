"""Six shared relation families and explicit source-to-receiver path selectors."""
from collections import defaultdict
from dataclasses import dataclass, replace
import csv

import torch

from debias.io import digest, sha256
from rich_graph import projected_pairs
from . import PATH_NAMES, VERSION

FAMILIES = (0, 1, 2, 3, 5, 6)  # Preserve RichLayer IDs; 4 (KC co-occurrence) is absent.
FAMILY_NAMES = {0: "mastery", 1: "forgetting", 2: "covers", 3: "exercise_related",
                5: "correct_history", 6: "wrong_history"}
# Each tuple is (family, direction). None accepts BOTH directions of item relatedness.
PATHS = {
    "student": (((2, 0), (0, 0)), ((1, 0),), ((3, None), (5, 1)), ((3, None), (6, 1))),
    "exercise": (((0, 1), (2, 1)), ((1, 1),), ((5, 0), (3, None)), ((6, 0), (3, None))),
}


def structural_hash(graph):
    """Device-independent identity, independent of experiment arm."""
    import hashlib
    h = hashlib.sha256()
    for name in ("source", "target", "relation", "direction", "family", "degree"):
        a = getattr(graph, name).detach().cpu().numpy()
        h.update(str((name, a.shape, str(a.dtype))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class SixRelationGraph:
    def __init__(self, ctx, bundle, protocol, neighbors=10):
        self.protocol = protocol
        self.entity2id = bundle.entity2id
        self.train = frozenset(map(int, ctx.train))
        self.test = frozenset(map(int, ctx.test))
        self.offset = len(bundle.relation2id) + len(protocol.inverse_original_ids)
        self.relation_families = torch.full((self.offset + 10,), -1, dtype=torch.long)
        self.relation_directions = torch.full_like(self.relation_families, -1)
        for name, rid in bundle.relation2id.items():
            if name == "rec":
                continue
            family = 0 if name.startswith("mlkc") else 1 if name.startswith("exfr") else -1
            if family < 0:
                raise ValueError("Unknown original state relation")
            self.relation_families[rid] = family
            self.relation_directions[rid] = 0
            inv = protocol.inverse_ids[rid]
            self.relation_families[inv] = family
            self.relation_directions[inv] = 1
        for kind in (0, 1, 3, 4):
            for direction in (0, 1):
                rid = self.offset + 2 * kind + direction
                self.relation_families[rid] = kind + 2
                self.relation_directions[rid] = direction
        e = lambda i: bundle.entity2id[f"ex{int(i)}"]
        c = lambda i: bundle.entity2id[f"kc{int(i)}"]
        self.static = [(e(i), c(j), 0) for i, j in zip(*ctx.q.nonzero())]
        self.ee = projected_pairs(ctx.q, 0, neighbors)
        self.static += [(e(i), e(j), 1) for i, j in self.ee]
        self.history = defaultdict(set)
        history_file = ctx.raw / "interactions_all.csv"
        with history_file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                uid = int(row["entity_id"].removeprefix("uid"))
                item = int(row["question"])
                response = float(row["response"])
                split = row["split"].lower()
                legal = (split == "train" and uid in self.train) or (split == "test" and uid in self.test)
                if not legal or response not in (0., 1.) or not 0 <= item < len(ctx.q):
                    raise ValueError("Invalid historical response/split")
                self.history[uid].add((bundle.entity2id[f"uid{uid}"], e(item), 3 if response else 4))
        self.train_history = sorted(t for uid in self.train for t in self.history[uid])
        self.entity_kinds = torch.full((len(bundle.entity2id),), -1, dtype=torch.long)
        for name, idx in bundle.entity2id.items():
            kind = 0 if name.startswith("uid") else 1 if name.startswith("ex") else 2 if name.startswith("kc") else -1
            if kind < 0:
                raise ValueError("Unknown semantic entity kind")
            self.entity_kinds[idx] = kind
        self.manifest = {
            "version": VERSION, "families": FAMILY_NAMES, "neighbors": neighbors,
            "projection": "positive Q-Jaccard top-k; symmetric union; binary edges; ID-stable ties",
            "exercise_pairs": len(self.ee), "static_hash": digest(self.static),
            "training_history_hash": digest(self.train_history), "history_sha256": sha256(history_file),
            "history_policy": "deduplicate student/item/outcome; train base plus current B query only",
            "context_hash": ctx.fingerprint, "paths": PATHS, "path_order": PATH_NAMES,
            "state_direction": "KC/exercise -> student is original direction=0",
            "test_state_policy": protocol.manifest["input_contract"],
        }
        self._training = self._expand(protocol.base)

    def _expand(self, graph):
        rows = self.static + self.train_history
        if graph.protocol == "B":
            if graph.query_uid not in self.test or graph.query_entity != self.entity2id[f"uid{graph.query_uid}"]:
                raise ValueError("Invalid B query identity")
            rows = rows + sorted(self.history[graph.query_uid])
        elif graph.protocol != "train":
            raise ValueError("Unknown graph protocol")
        data = torch.as_tensor(rows, dtype=torch.long, device=graph.source.device).reshape(-1, 3)
        s, t, kind = data.T
        rel = self.offset + 2 * kind
        source = torch.cat((graph.source, s, t))
        expanded = replace(graph, source=source, target=torch.cat((graph.target, t, s)),
            relation=torch.cat((graph.relation, rel, rel + 1)),
            direction=torch.cat((graph.direction, torch.zeros_like(s), torch.ones_like(s))),
            family=torch.cat((graph.family, kind + 2, kind + 2)),
            degree=torch.bincount(source, minlength=graph.nentity),
            graph_id=digest([VERSION, graph.graph_id, self.manifest, digest(rows)]))
        validate_graph(expanded, self.entity_kinds.to(source.device),
                       self.relation_families.to(source.device), self.relation_directions.to(source.device))
        return expanded

    def build_training(self):
        return self._training

    def build_query(self, uid):
        return self._expand(self.protocol.query(int(uid)))


def validate_graph(g, kinds, relation_families=None, relation_directions=None):
    if kinds.shape != (g.nentity,):
        raise ValueError("Entity kind space mismatch")
    arrays = [getattr(g, n) for n in ("source", "target", "relation", "direction", "family")]
    if any(a.dtype != torch.long or a.ndim != 1 or a.shape != g.source.shape for a in arrays):
        raise ValueError("Invalid graph arrays")
    if any(a.numel() and (int(a.min()) < 0 or int(a.max()) >= g.nentity) for a in arrays[:2]):
        raise ValueError("Graph endpoint outside ID space")
    if not torch.equal(torch.bincount(g.source, minlength=g.nentity), g.degree):
        raise ValueError("Graph degree mismatch")
    allowed = torch.zeros_like(g.family, dtype=torch.bool)
    original = {0: (2, 0), 1: (1, 0), 2: (1, 2), 3: (1, 1), 5: (0, 1), 6: (0, 1)}
    for family, (a, b) in original.items():
        keep = g.family == family
        allowed |= keep
        for direction in (0, 1):
            mask = keep & (g.direction == direction)
            src, dst = (a, b) if direction == 0 else (b, a)
            if not (kinds[g.source[mask]] == src).all() or not (kinds[g.target[mask]] == dst).all():
                raise ValueError("Wrong relation endpoint kinds/direction")
    if not allowed.all() or not ((g.direction == 0) | (g.direction == 1)).all():
        raise ValueError("Unexpected relation family/direction")
    if relation_families is not None:
        if g.relation.numel() and (int(g.relation.min()) < 0 or int(g.relation.max()) >= len(relation_families)):
            raise ValueError("Unknown propagation relation ID")
        if not torch.equal(relation_families[g.relation], g.family) or not torch.equal(relation_directions[g.relation], g.direction):
            raise ValueError("Relation ID/family/direction mismatch; rec and unused relations are forbidden")


@dataclass
class Hop:
    source: torch.Tensor
    target: torch.Tensor
    relation: torch.Tensor
    direction: torch.Tensor
    alpha: torch.Tensor
    nentity: int

    def mass(self, incoming=None):
        weight = self.alpha if incoming is None else self.alpha * incoming[self.source]
        return weight.new_zeros(self.nentity).index_add(0, self.target, weight)

    def counts(self, incoming=None):
        weight = torch.ones_like(self.source) if incoming is None else incoming[self.source]
        return torch.zeros(self.nentity, device=weight.device, dtype=torch.long).index_add(0, self.target, weight)


def compile_hops(g, dtype):
    hops = {}
    needed = {selector for group in PATHS.values() for path in group for selector in path}
    for family in FAMILIES:
        family_mask = g.family == family
        degree = torch.bincount(g.source[family_mask], minlength=g.nentity).to(dtype).clamp_min(1)
        for direction in (0, 1, None):
            if (family, direction) not in needed:
                continue
            mask = family_mask if direction is None else family_mask & (g.direction == direction)
            s, t = g.source[mask], g.target[mask]
            alpha = (degree[s] * degree[t]).rsqrt()
            hops[family, direction] = Hop(s, t, g.relation[mask], g.direction[mask], alpha, g.nentity)
    return hops


def path_counts(hops, selectors):
    counts = None
    for selector in selectors:
        counts = hops[selector].counts(counts)
    return counts


def path_support(hops, selectors):
    mass = counts = None
    for selector in selectors:
        hop = hops[selector]
        mass = hop.mass(mass)
        counts = hop.counts(counts)
    return mass, counts
