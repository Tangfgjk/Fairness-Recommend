"""Paired training schedules and complete-epoch checkpoint recovery."""
import hashlib
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from debias.io import digest, model_modules, read_json, sha256, write_json, TOP_NS
from debias.training import atomic_checkpoint, restore_rng, rng_state
from maed.training import ExposureObjective
from maed.training_monitor import score_audit
from maed.exposure import rule_targets
from metapath_graph.diagnostics import gradient_summary

from . import AUX_USERS


def supervision(runtime, config):
    original = model_modules()
    bundle = runtime.bundle
    triples = original.read_triples(
        runtime.state.graph / "triples.txt", bundle.entity2id, bundle.relation2id,
    )
    return original.TripleDataset(
        triples, bundle.id2relation, bundle.exercise_entity_ids.cpu().tolist(),
        original.build_positive_tails_by_hr(triples), config["negative_ratio"], config["seed"],
    )


def epoch_loader(dataset, config, epoch):
    # Same original sample index and seeded filtered negatives in every arm.
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    order = torch.randperm(len(dataset), generator=generator)
    checksum = hashlib.sha256(order.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    loader = DataLoader(dataset, batch_size=config["bs"], sampler=order.tolist(), generator=generator)
    # Keep BatchNorm batches valid if a future catalog leaves a singleton remainder.
    if len(dataset) % config["bs"] == 1:
        raise ValueError("The supervised schedule leaves a singleton BatchNorm batch")
    return loader, checksum


def train_step(runtime, optimizer, batch, objective, weight, audit=False):
    head, relation, tail, labels = (v.to(runtime.device) for v in batch)
    optimizer.zero_grad(set_to_none=True)
    bce = F.binary_cross_entropy(runtime.probabilities(head, relation, tail), labels)
    if not torch.isfinite(bce):
        raise FloatingPointError("Nonfinite supervised BCE")
    bce.backward()
    base = float(bce.detach())
    del bce
    auxiliary = None
    per_n = None
    if weight and bool((relation == runtime.scorer.rec).any()):
        loss, details = objective(runtime.model)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite exposure loss")
        # Two backward calls sum gradients before the single Adam update.
        # The BCE graph can be released before building the auxiliary graph.
        (weight * loss).backward()
        auxiliary = float(loss.detach())
        per_n = details["per_N_soft_TV"]
    gradients = gradient_summary(runtime.model) if audit else None
    norms = [torch.linalg.vector_norm(p.grad.detach()) for p in runtime.model.parameters() if p.grad is not None]
    if not norms or not torch.isfinite(torch.stack(norms)).all():
        raise FloatingPointError("Nonfinite gradients")
    optimizer.step()
    return base, auxiliary, per_n, gradients


def checkpoint(path, contract_hash):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["contract_hash"] != contract_hash:
        raise ValueError(f"Checkpoint belongs to another run: {path}")
    return saved


def verify_training(folder, contract_hash, *, epochs, exposure):
    path = folder / "training_complete.json"
    if not path.exists():
        return None
    marker = read_json(path)
    expected_files = training_files(marker["best"], epochs, exposure)
    if (marker["contract_hash"] != contract_hash or marker["epochs"] != epochs
        or not 1 <= marker["best_epoch"] <= marker["epochs"]
        or marker["best"] != f'best-{marker["best_epoch"]:03d}.pt'
        or set(marker["files"]) != expected_files):
        raise ValueError(f"Training receipt belongs to another run: {folder}")
    for name, expected in marker["files"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Completed training file changed: {folder / name}")
    return marker


def training_files(best, epochs, exposure):
    files = {best, "epoch0.pt", "last.pt", *(f"epochs/{e:03d}.json" for e in range(1, epochs + 1))}
    if exposure:
        files.add("initial_exposure_audit.json")
    return files


def fit(runtime, config, arm, folder, contract, temperatures, frequency, *, ns=TOP_NS, after_batch=None):
    folder.mkdir(parents=True, exist_ok=True)
    contract_hash = digest(contract)
    complete = verify_training(folder, contract_hash, epochs=config["epochs"], exposure=arm.exposure)
    if complete is not None:
        return complete
    model = runtime.model
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    dataset = supervision(runtime, config)
    objective = (
        ExposureObjective(runtime.state, runtime.scorer, temperatures, ns, config["seed"], AUX_USERS)
        if arm.exposure else None
    )
    last = folder / "last.pt"
    initial = folder / "epoch0.pt"
    epoch, best_epoch, best_loss = 0, 0, None
    initial_core, initial_ratios = None, None

    if objective:
        users = np.sort(np.random.default_rng(config["seed"] + 820001).choice(
            runtime.state.train, min(48, len(runtime.state.train)), replace=False,
        ))
        distances = runtime.state.training_distance(users)
        target = rule_targets(distances, ns)
        core_scorer = runtime.make_scorer(runtime.scorer.scale, 0.) if arm.beta else runtime.scorer

        def training_audit():
            core = runtime.catalog(users, core_scorer)
            reward = (arm.beta * runtime.scorer.scale.transform(distances.astype(core.dtype))
                      if arm.beta else np.zeros_like(core))
            audit = score_audit(core, reward, frequency, target, ns, temperatures, initial_core, initial_ratios)
            return core, audit

    def snapshot():
        return {
            "contract_hash": contract_hash, "epoch": epoch, "best_epoch": best_epoch,
            "best_loss": best_loss, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": rng_state(), "exposure_rng": objective.state_dict() if objective else None,
            "initial_core": initial_core, "initial_ratios": initial_ratios,
        }

    if last.exists() or initial.exists():
        saved = checkpoint(last if last.exists() else initial, contract_hash)
        epoch, best_epoch, best_loss = saved["epoch"], saved["best_epoch"], saved["best_loss"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if objective:
            objective.load_state_dict(saved["exposure_rng"])
            initial_core, initial_ratios = saved["initial_core"], saved["initial_ratios"]
        restore_rng(saved["rng"])
        del saved
    else:
        if objective:
            initial_core, audit = training_audit()
            initial_ratios = [row["median_gap_over_temperature"] for row in audit["boundary_per_N"]]
            write_json(folder / "initial_exposure_audit.json", audit)
        atomic_checkpoint(initial, snapshot())

    def best_path(number):
        return folder / f"best-{number:03d}.pt"

    if not 0 <= best_epoch <= epoch <= config["epochs"] or (epoch and not best_epoch):
        raise ValueError("Invalid checkpoint epoch")
    if best_epoch and not best_path(best_epoch).is_file():
        raise ValueError("Missing committed best checkpoint")

    while epoch < config["epochs"]:
        model.train()
        loader, order_hash = epoch_loader(dataset, config, epoch)
        start = time.perf_counter()
        supervised = 0.0
        exposure = 0.0
        steps = 0
        first_gradients = None
        per_n_sum = np.zeros(len(ns))
        batches = tqdm(loader, desc=f"{contract['dataset']}/{contract['arm']} {epoch + 1}/{config['epochs']}",
                       mininterval=2, leave=False)
        for index, batch in enumerate(batches):
            bce, aux, per_n, gradients = train_step(
                runtime, optimizer, batch, objective, arm.exposure, audit=index == 0,
            )
            supervised += bce
            if aux is not None:
                exposure += aux
                steps += 1
                per_n_sum += per_n
            if index == 0:
                first_gradients = gradients
            if after_batch:
                after_batch(epoch + 1, index + 1)

        epoch += 1
        previous_best = best_epoch
        average = supervised / len(loader)
        if best_loss is None or average < best_loss:
            best_epoch, best_loss = epoch, average

        log = {
            "epoch": epoch, "batches": len(loader), "supervised_bce": average,
            "exposure_steps": steps, "exposure_loss": exposure / max(1, steps),
            "exposure_per_n": (per_n_sum / max(1, steps)).tolist() if objective else None,
            "schedule_sha256": order_hash, "best_epoch": best_epoch,
            "first_batch_gradients": first_gradients,
        }
        if objective:
            _, log["training_audit"] = training_audit()
        log["seconds"] = time.perf_counter() - start
        write_json(folder / "epochs" / f"{epoch:03d}.json", log)
        saved = snapshot()
        if best_epoch == epoch:
            atomic_checkpoint(best_path(epoch), saved)
        atomic_checkpoint(last, saved)
        if previous_best and best_epoch != previous_best:
            best_path(previous_best).unlink(missing_ok=True)
        print(f"{contract['dataset']}/{contract['arm']} epoch {epoch}: BCE={average:.6f} "
              f"exposure_steps={steps} elapsed={log['seconds']:.1f}s", flush=True)

    best = best_path(best_epoch).name
    files = training_files(best, epoch, arm.exposure)
    marker = {"contract_hash": contract_hash, "best": best, "best_epoch": best_epoch,
              "epochs": epoch, "files": {name: sha256(folder / name) for name in sorted(files)}}
    write_json(folder / "training_complete.json", marker)
    return marker
