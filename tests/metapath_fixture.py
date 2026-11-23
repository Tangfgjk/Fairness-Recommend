from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from test_maed_v2 import fixture, small_base
from maed_v2.graph_protocol import GraphProtocol
from maed_v2.model import SemanticCompGCN
from metapath_graph.graph import SixRelationGraph
from metapath_graph.encoder import MetaPathEncoder
from rich_graph import RichLayer


def setup(folder, arm="MP1", seed=2024):
    folder = Path(folder)
    state, entities, relations = fixture(folder, 8)
    q = np.eye(3, dtype=int)[np.arange(8) % 3]
    history = "entity_id,question,response,split\nuid0,0,1,train\nuid0,0,1,train\nuid0,1,0,train\nuid1,2,1,train\nuid1,2,0,train\nuid2,3,0,test\nuid2,4,1,test\nuid3,5,1,test\n"
    (folder / "interactions_all.csv").write_text(history, encoding="utf-8")
    ctx = SimpleNamespace(q=q, train=state.train, test=state.test, raw=folder, fingerprint="fixture")
    bundle = SimpleNamespace(entity2id=entities, relation2id=relations)
    protocol = GraphProtocol(state, entities, relations)
    factory = SixRelationGraph(ctx, bundle, protocol, 2)
    torch.manual_seed(seed)
    base = small_base(entities, relations)
    model = SemanticCompGCN(base, protocol.inverse_original_ids, test_entities=protocol.test_entities, chunk_size=5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 240024)
        common = RichLayer(20, 5)
    common.load_state_dict(model.layer.state_dict(), strict=False)
    model.layer = MetaPathEncoder(common, factory.entity_kinds, arm, gate_seed=seed,
                                  relation_families=factory.relation_families,
                                  relation_directions=factory.relation_directions)
    return model, factory, ctx, state, bundle
