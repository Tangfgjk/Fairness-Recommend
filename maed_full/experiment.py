"""New run entry point with frozen calibration and verified experiment outputs."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

from debias.context import load_context
from debias.io import ROOT, TOP_NS, digest, read_json, sha256, write_json
from maed.boundary_exposure import calibrate_temperatures
from maed.io import lock_json
from maed.scoring import EducationScale
from maed.state import load_state
from maed.training import ExposureObjective
from maed.training_monitor import initialization_hash
from metapath_graph.diagnostics import gradient_summary
from metapath_graph.experiment import implementation_sources

from . import ARMS, AUX_USERS, CALIBRATION_REFERENCE, E0_CONFIG, QUALITY_BUDGETS, SEED
from .evaluation import measure
from .model import Runtime
from .training import checkpoint, epoch_loader, fit, supervision, train_step, verify_training


def run_root(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    return ROOT / "runs" / run_id


def arm_folder(root, dataset, arm):
    return root / dataset / arm / f"seed{SEED}"


@contextmanager
def dataset_lock(root, dataset):
    """Exclude concurrent writers while allowing recovery after process exit."""
    path = root / dataset / ".run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Cannot acquire run lock for {root.name}/{dataset}: {error}") from error
        yield  # Closing the handle releases the lock, even after an exception.


def verify_outputs(folder, contract):
    path = folder / "complete.json"
    if not path.exists():
        return False
    marker = read_json(path)
    required = {"training_complete.json", "initialization.json", "scores.npy", "logits.npy", "uids.npy", "metrics.json"}
    if ARMS[contract["arm"]].graph:
        required.add("path_weights.npz")
    stamp = digest(contract)
    if marker["contract_hash"] != stamp or required != set(marker["files"]):
        raise ValueError(f"Invalid run receipt: {folder}")
    for name, expected in marker["files"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Completed output changed: {folder / name}")
    training = verify_training(folder, stamp, epochs=contract["common"]["config"]["epochs"],
                               exposure=ARMS[contract["arm"]].exposure)
    if training is None:
        raise ValueError(f"Missing training receipt: {folder}")
    return training


def calibration_key(reference, contract, best, users):
    return {"reference": reference, "reference_contract": digest(contract),
            "reference_checkpoint_sha256": best["files"][best["best"]],
            "users": users.tolist(), "beta": ARMS["A2"].beta, "top_ns": list(TOP_NS)}


class Experiment:
    def __init__(self, root, dataset, device_name):
        self.root = root
        self.device = torch.device(device_name)
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.state = load_state(dataset)
        self.ctx = load_context(dataset)
        if any(not np.array_equal(getattr(self.state, k), getattr(self.ctx, k))
               for k in ("q", "train", "test", "distance")):
            raise ValueError("Training and evaluation inputs differ")
        self.config = E0_CONFIG.copy()
        self.scale = EducationScale.fit(self.state, clip=3.)
        self.common = {
            "version": 2, "dataset": dataset, "config": self.config,
            "context_hash": self.ctx.fingerprint,
            "source_hash": digest({
                "inherited": implementation_sources(),
                "full": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                "calibration_metrics": {name: sha256(ROOT / name) for name in
                                        ("knowledge_calibration.py", "kc_popularity_audit.py", "paper_popularity.py")},
            }),
            "torch": str(torch.__version__), "device": device_name, "top_ns": list(TOP_NS),
            "gpu": torch.cuda.get_device_name(self.device) if device_name == "cuda" else None,
            "schedule": "one shuffled visit per original sample index, epoch seed 2024 + zero-based epoch",
            "checkpoint_selection": "minimum mean supervised BCE; earliest on ties",
            "auxiliary_users": AUX_USERS, "quality_budgets": QUALITY_BUDGETS,
        }

    def runtime(self, name):
        return Runtime(self.state, self.ctx, self.config, ARMS[name], self.scale, self.device)

    def calibrate(self, name):
        reference = CALIBRATION_REFERENCE.get(name)
        if reference is None:
            return None
        folder = arm_folder(self.root, self.state.dataset, reference)
        if not (folder / "training_complete.json").is_file():
            raise ValueError(f"Run {reference} on {self.state.dataset} before {name} to calibrate temperatures")
        contract = read_json(folder / "run_config.json")
        if (contract["common"] != self.common or contract["arm"] != reference
            or contract["dataset"] != self.state.dataset
            or contract["settings"] != asdict(ARMS[reference])):
            raise ValueError("Calibration reference training protocol differs")
        marker = verify_training(folder, digest(contract), epochs=self.config["epochs"], exposure=ARMS[reference].exposure)
        best = folder / marker["best"]
        key = calibration_key(reference, contract, marker, self.state.train)
        path = self.root / self.state.dataset / f"calibration-{reference}.json"
        if path.exists():
            record = read_json(path)
            if record["key"] != key or record["sha256"] != digest(record["calibration"]):
                raise ValueError(f"Frozen temperature calibration changed: {path}")
            return record

        runtime = self.runtime(reference)
        runtime.model.load_state_dict(checkpoint(best, digest(contract))["model"])
        scorer = runtime.make_scorer(self.scale, key["beta"]) if reference == "A0" else runtime.scorer
        values = runtime.catalog(self.state.train, scorer)
        calibration = calibrate_temperatures(values, TOP_NS)
        record = {"key": key, "calibration": calibration, "sha256": digest(calibration)}
        lock_json(path, record)
        return record

    def run(self, name):
        folder = arm_folder(self.root, self.state.dataset, name)
        arm = ARMS[name]
        calibration = self.calibrate(name)
        contract = {"dataset": self.state.dataset, "arm": name, "settings": asdict(arm),
                    "common": self.common, "calibration": calibration, "scale": self.scale.to_dict()}
        # JSON round-trip normalizes tuples for exact lock/receipt comparisons.
        contract = json.loads(json.dumps(contract))
        lock_json(self.root / self.state.dataset / "common.json", self.common)
        lock_json(folder / "run_config.json", contract)
        stamp = digest(contract)
        if verify_outputs(folder, contract):
            print(f"Verified complete: {folder}", flush=True)
            return

        runtime = self.runtime(name)
        base = runtime.model.base if arm.graph else runtime.model
        initial = {
            "base_sha256": initialization_hash(base),
            "full_sha256": initialization_hash(runtime.model),
            "training_graph_sha256": runtime.graph_hash,
        }
        lock_json(folder / "initialization.json", initial)
        lock_json(self.root / self.state.dataset / "base-initialization.json", {"sha256": initial["base_sha256"]})
        if arm.graph:
            lock_json(self.root / self.state.dataset / "mp2-initialization.json", initial)
        temperatures = [row["temperature"] for row in calibration["calibration"]["per_N"]] if calibration else None
        receipt = fit(runtime, self.config, arm, folder, contract, temperatures, self.ctx.frequency)
        saved = checkpoint(folder / receipt["best"], stamp)
        runtime.model.load_state_dict(saved["model"])
        del saved

        logits, paths = runtime.export()
        # The exact original ranking path used float32 sigmoid for E0.
        scores = torch.sigmoid(torch.as_tensor(logits, device=self.device)).cpu().numpy() if name == "A0" else logits
        metrics = measure(self.ctx, scores)
        metrics["score_kind"] = "original_float32_probability" if name == "A0" else "ranking_logit"
        metrics["best_epoch"] = receipt["best_epoch"]
        np.save(folder / "logits.npy", logits, allow_pickle=False)
        np.save(folder / "scores.npy", scores, allow_pickle=False)
        np.save(folder / "uids.npy", self.state.test, allow_pickle=False)
        files = ["training_complete.json", "initialization.json", "scores.npy", "logits.npy", "uids.npy", "metrics.json"]
        if paths is not None:
            np.savez_compressed(folder / "path_weights.npz", **paths)
            files.append("path_weights.npz")
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "complete.json", {"contract_hash": stamp,
                   "files": {name: sha256(folder / name) for name in files}})
        print(f"Completed: {folder}", flush=True)

    def prepare(self):
        path = self.root / self.state.dataset / "engineering.json"
        if path.exists() and read_json(path)["common"] == self.common:
            print(f"Verified engineering: {self.state.dataset}", flush=True)
            return
        # One disposable full-size step, using only a train-graph auxiliary cohort.
        runtime = self.runtime("A2")
        dataset = supervision(runtime, self.config)
        loader, checksum = epoch_loader(dataset, self.config, 0)
        batch = next(batch for batch in loader if bool((batch[1] == runtime.scorer.rec).any()))
        temperatures = [row["temperature"] for row in calibrate_temperatures(
            runtime.catalog(self.state.train), TOP_NS
        )["per_N"]]
        objective = ExposureObjective(self.state, runtime.scorer, temperatures, TOP_NS, SEED, AUX_USERS)
        # Inspect exposure-only gradients before the combined training step.
        runtime.model.train()
        auxiliary, _ = objective(runtime.model)
        auxiliary.backward()
        gradients = gradient_summary(runtime.model)
        if not all(row["finite"] and row["norm"] > 0 for row in gradients.values()):
            raise FloatingPointError(f"Exposure gradient did not reach all parameter groups: {gradients}")
        del auxiliary
        optimizer = torch.optim.Adam(runtime.model.parameters(), lr=self.config["learning_rate"])
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        bce, exposure, _, _ = train_step(runtime, optimizer, batch, objective, ARMS["A2"].exposure)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        update = {"seconds": time.perf_counter() - start, "BCE": bce, "exposure": exposure,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None}
        del optimizer
        runtime.model.zero_grad(set_to_none=True)
        users = self.state.test[:1]
        scores, paths = runtime.export(users)
        if not np.isfinite(scores).all() or not np.allclose(paths["weights"].sum(1), 1):
            raise ValueError("Invalid B query output")
        with torch.no_grad():
            graph = runtime.factory.build_query(int(users[0])).to(self.device)
            encoded = runtime.model.encode_graph(graph)
            heads = torch.full_like(runtime.scorer.items, runtime.bundle.entity2id[f"uid{users[0]}"])
            relations = torch.full_like(heads, runtime.scorer.rec)
            z = runtime.model.score_logits(heads, relations, runtime.scorer.items, encoded)
            z = runtime.scorer.fuse_triples(z, heads, relations, runtime.scorer.items)
            error = float(np.max(np.abs(scores[0] - z.cpu().numpy())))
            np.testing.assert_allclose(scores[0], z.cpu().numpy(), rtol=1e-4, atol=1e-4)
        write_json(path, {"common": self.common, "update": update, "schedule_sha256": checksum,
                          "exposure_gradients": gradients, "query_uid": int(users[0]), "aligned_logit_max_error": error})
        print(f"Engineering passed: {self.state.dataset} {update}", flush=True)
