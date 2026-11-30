"""Model adapters that share MAED's scoring definition."""
import numpy as np
import torch

from debias.io import model_modules
from debias.training import build_model as build_base
from maed.scoring import fuse_logits
from maed.training import QScorer
from maed_v2.training import ACCEPTED_CHUNKS, GraphQScorer
from metapath_graph.experiment import export_scores as export_metapath
from metapath_graph.graph import structural_hash
from metapath_graph.model import build_model as build_metapath


class Runtime:
    def __init__(self, state, ctx, config, arm, scale, device):
        self.state = state
        self.device = device
        self.factory = None
        self.graph = None
        if arm.graph:
            self.model, self.bundle, _, self.factory = build_metapath(
                state, ctx, config, ACCEPTED_CHUNKS[state.dataset], config["seed"], device, "MP2"
            )
            self.graph = self.factory.build_training().to(device)
        else:
            original = model_modules()
            original.set_seed(config["seed"], deterministic=config["deterministic"])
            self.bundle = original.load_semantic_feature_bundle(state.graph, None, device=device)
            self.model = build_base(original, self.bundle, config).to(device)
        self.scorer = self.make_scorer(scale, arm.beta)

    def make_scorer(self, scale, beta):
        args = (self.state, self.bundle, scale, beta, self.device)
        return GraphQScorer(*args, self.graph) if self.graph is not None else QScorer(*args)

    @property
    def graph_hash(self):
        return structural_hash(self.graph) if self.graph is not None else None

    def probabilities(self, head, relation, tail):
        return self.scorer.probabilities(self.model, head, relation, tail)

    def export(self, uids=None):
        self.model.eval()
        if self.factory is not None:
            result = export_metapath(
                self.model, self.bundle, self.factory, self.state, self.device,
                uids=uids, progress=uids is None, collect_support=False,
            )
            uids = self.state.test if uids is None else uids
            with torch.no_grad():
                logits = torch.as_tensor(result.scores, device=self.device)
                if self.scorer.beta:
                    distances = self.scorer.distance[torch.as_tensor(uids, device=self.device)].to(logits.dtype)
                    logits = fuse_logits(logits, distances, self.scorer.scale, self.scorer.beta)
            return logits.cpu().numpy(), {"uids": uids, "weights": result.weights, "valid": result.valid}

        users = self.state.test if uids is None else uids
        if not np.isin(users, self.state.test).all():
            raise ValueError("Score export requires test students")
        return self._catalog(users, self.scorer), None

    def catalog(self, users, scorer=None):
        """Training-cohort catalog scores for calibration and monitoring."""
        self.state.training_distance(users)
        return self._catalog(users, self.scorer if scorer is None else scorer)

    @torch.no_grad()
    def _catalog(self, users, scorer):
        self.model.eval()
        encoded = self.model.encode_graph(self.graph) if self.graph is not None else None
        rows = []
        for start in range(0, len(users), 64):
            selected = users[start:start + 64]
            args = (self.model, selected, len(self.state.q))
            logits = scorer.rec_logits(*args, encoded=encoded) if encoded is not None else scorer.rec_logits(*args)
            rows.append(logits.cpu().numpy())
        return np.concatenate(rows)
