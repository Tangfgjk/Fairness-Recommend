"""Controlled SemanticConvE and MP2 experiments with MAED objectives."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    graph: bool
    beta: float
    exposure: float


ARMS = {
    "A0": Arm(False, 0.0, 0.0),
    "A2": Arm(True, 0.5, 0.01),
    "A3": Arm(False, 0.5, 0.01),
    "A4": Arm(True, 0.0, 0.01),
    "A5": Arm(True, 0.5, 0.0),
}
ORDER = ("A0", "A5", "A3", "A4", "A2")
CALIBRATION_REFERENCE = {"A2": "A5", "A3": "A0", "A4": "A5"}
DEFAULT_RUN = "maed_metapath_qde_seed2024_20261130"
SEED = 2024
AUX_USERS = 16
QUALITY_BUDGETS = {"Ada": .01, "KG4Ex-NOV-Set": .03}

# Common values in all three archived E0/seed2024 configurations.
E0_CONFIG = {
    "epochs": 25, "bs": 1024, "learning_rate": .001, "negative_ratio": 5,
    "embedding_dim": 200, "embedding_shape1": 20, "hidden_size": 9728,
    "input_drop": .2, "hidden_drop": .2, "feat_drop": .3, "use_bias": True,
    "ablation": "feature_only", "include_test_triples": False, "deterministic": False,
    "seed": SEED,
}
