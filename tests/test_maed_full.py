import tempfile
from pathlib import Path
from types import MethodType
import unittest
from unittest.mock import patch

import numpy as np
import torch

from debias.io import digest, read_json, sha256, write_json
from maed.scoring import EducationScale
from maed.state import EducationState
from maed.training import QScorer
from maed_v2.training import GraphQScorer
from metapath_fixture import setup

from maed_full import ARMS
from maed_full.experiment import dataset_lock, verify_outputs
from maed_full.model import Runtime
from maed_full.training import checkpoint, epoch_loader, fit, supervision, train_step


def fixture(folder, arm):
    model, factory, ctx, state, bundle = setup(folder, "MP2")
    state.q = ctx.q
    state.distance = np.linspace(.01, .6, 32).reshape(4, 8)
    state.training_distance = MethodType(EducationState.training_distance, state)
    bundle.id2relation = {v: k for k, v in bundle.relation2id.items()}
    bundle.exercise_entity_ids = torch.tensor([bundle.entity2id[f"ex{i}"] for i in range(8)])
    runtime = Runtime.__new__(Runtime)
    runtime.state, runtime.bundle, runtime.device = state, bundle, torch.device("cpu")
    scale = EducationScale.fit(state)
    if arm.graph:
        runtime.model, runtime.factory, runtime.graph = model, factory, factory.build_training()
        runtime.scorer = GraphQScorer(state, bundle, scale, arm.beta, runtime.device, runtime.graph)
    else:
        runtime.model, runtime.factory, runtime.graph = model.base, None, None
        runtime.scorer = QScorer(state, bundle, scale, arm.beta, runtime.device)
    return runtime


class FullModelTests(unittest.TestCase):
    def test_common_supervision_and_exact_original_bce_path(self):
        config = {"seed": 2024, "negative_ratio": 1, "bs": 6}
        with tempfile.TemporaryDirectory() as folder:
            base = fixture(Path(folder), ARMS["A0"])
            graph = fixture(Path(folder), ARMS["A5"])
            base_loader, base_hash = epoch_loader(supervision(base, config), config, 0)
            graph_loader, graph_hash = epoch_loader(supervision(graph, config), config, 0)
            self.assertEqual(base_hash, graph_hash)
            for a, b in zip(base_loader, graph_loader):
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y)
            head, relation, tail, _ = next(iter(base_loader))
            state = torch.get_rng_state()
            direct = base.model.score_triples(head, relation, tail)
            torch.set_rng_state(state)
            torch.testing.assert_close(base.probabilities(head, relation, tail), direct, rtol=0, atol=0)

    def test_mid_epoch_recovery_restores_positive_exposure_and_optimizer(self):
        config = {"seed": 2024, "negative_ratio": 1, "bs": 6, "learning_rate": .001, "epochs": 2}
        contract = {"dataset": "fixture", "arm": "A2"}
        temps, ns = [.1, .1], (2, 5)
        arm = ARMS["A2"]
        freq = np.ones(8)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            first = fixture(home, arm)
            expected = fit(first, config, arm, home / "serial", contract, temps, freq, ns=ns)
            initial = checkpoint(home / "serial/epoch0.pt", digest(contract))
            self.assertEqual(initial["epoch"], 0)
            self.assertEqual(initial["optimizer"]["state"], {})

            def interrupt(epoch, batch):
                if (epoch, batch) == (2, 2):
                    raise RuntimeError("test interruption")

            second = fixture(home, arm)
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                fit(second, config, arm, home / "replay", contract, temps, freq, ns=ns, after_batch=interrupt)
            self.assertEqual(checkpoint(home / "replay/last.pt", digest(contract))["epoch"], 1)

            resumed = fixture(home, arm)
            actual = fit(resumed, config, arm, home / "replay", contract, temps, freq, ns=ns)
            self.assertEqual(expected["best_epoch"], actual["best_epoch"])
            a, b = [checkpoint(home / name / "last.pt", digest(contract)) for name in ("serial", "replay")]
            for name, value in a["model"].items():
                torch.testing.assert_close(value, b["model"][name], rtol=0, atol=0)
            for param, entries in a["optimizer"]["state"].items():
                for name, value in entries.items():
                    torch.testing.assert_close(value, b["optimizer"]["state"][param][name], rtol=0, atol=0)
            self.assertEqual(a["exposure_rng"], b["exposure_rng"])
            self.assertGreater(read_json(home / "replay/epochs/002.json")["exposure_steps"], 0)

    def test_no_exposure_arm_never_constructs_auxiliary_sampler(self):
        config = {"seed": 2024, "negative_ratio": 1, "bs": 8, "learning_rate": .001, "epochs": 1}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            arm = ARMS["A5"]
            runtime = fixture(home, arm)
            with patch("maed_full.training.ExposureObjective", side_effect=AssertionError("unexpected exposure")):
                fit(runtime, config, arm, home / "run", {"dataset": "fixture", "arm": "A5"},
                    None, np.ones(8), ns=(2, 5))
            self.assertEqual(read_json(home / "run/epochs/001.json")["exposure_steps"], 0)

    def test_nonfinite_gradient_is_rejected_even_without_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = fixture(Path(folder), ARMS["A0"])
            config = {"seed": 2024, "negative_ratio": 1, "bs": 6}
            loader, _ = epoch_loader(supervision(runtime, config), config, 0)
            parameter = runtime.model.b
            before = parameter.detach().clone()
            hook = parameter.register_hook(lambda g: torch.full_like(g, float("nan")))
            optimizer = torch.optim.Adam(runtime.model.parameters())
            try:
                with self.assertRaisesRegex(FloatingPointError, "Nonfinite gradients"):
                    train_step(runtime, optimizer, next(iter(loader)), None, 0)
            finally:
                hook.remove()
            torch.testing.assert_close(parameter, before, rtol=0, atol=0)

    def test_completed_graph_run_checks_required_outputs_and_nested_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            contract = {"arm": "A5", "common": {"config": {"epochs": 1}}}
            stamp = digest(contract)
            names = ("best-001.pt", "epoch0.pt", "last.pt", "epochs/001.json")
            (path / "epochs").mkdir()
            for name in names:
                (path / name).write_bytes(b"fixture")
            write_json(path / "training_complete.json", {
                "contract_hash": stamp, "epochs": 1, "best": "best-001.pt", "best_epoch": 1,
                "files": {name: sha256(path / name) for name in names},
            })
            outputs = ("initialization.json", "scores.npy", "logits.npy", "uids.npy", "metrics.json", "path_weights.npz")
            for name in outputs:
                (path / name).write_bytes(b"fixture")
            fingerprints = {name: sha256(path / name) for name in (*outputs, "training_complete.json")}
            write_json(path / "complete.json", {"contract_hash": stamp, "files": fingerprints})
            self.assertEqual(verify_outputs(path, contract)["epochs"], 1)
            (path / "best-001.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "training file changed"):
                verify_outputs(path, contract)
            del fingerprints["path_weights.npz"]
            write_json(path / "complete.json", {"contract_hash": stamp, "files": fingerprints})
            with self.assertRaisesRegex(ValueError, "Invalid run receipt"):
                verify_outputs(path, contract)

    def test_dataset_lock_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with dataset_lock(root, "Eedi"):
                with self.assertRaisesRegex(RuntimeError, "Cannot acquire run lock"):
                    with dataset_lock(root, "Eedi"):
                        self.fail("second writer acquired the lock")
            with dataset_lock(root, "Eedi"):
                pass


if __name__ == "__main__":
    unittest.main()
