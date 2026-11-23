"""Attach the new encoder without editing the frozen semantic scoring model."""
import torch

from maed_v2.training import build_runtime
from rich_graph import RichLayer
from .encoder import MetaPathEncoder
from .graph import SixRelationGraph


def build_model(state, ctx, cfg, chunk, seed, device, arm, neighbors=10):
    model, bundle, protocol = build_runtime(state, cfg, chunk, seed, device)
    factory = SixRelationGraph(ctx, bundle, protocol, neighbors)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 240024)
        common = RichLayer(model.layer.dimension, chunk)
    common.load_state_dict(model.layer.state_dict(), strict=False)
    encoder = MetaPathEncoder(common, factory.entity_kinds, arm, gate_seed=seed,
                              relation_families=factory.relation_families,
                              relation_directions=factory.relation_directions)
    model.layer = encoder.to(device=device, dtype=model.base.b.dtype)
    return model, bundle, protocol, factory
