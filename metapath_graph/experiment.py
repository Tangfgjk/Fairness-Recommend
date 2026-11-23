"""One training loop for all arms, verified receipts, and complete-epoch recovery."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import re
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from debias.context import load_scores
from debias.io import ROOT, DATASETS, digest, model_modules, read_json, sha256, write_json
from debias.metrics import evaluate
from debias.prepare import prepared
from debias.training import atomic_checkpoint, restore_rng, rng_state
from graph_causal import RecSampler
from maed.io import lock_json as frozen_lock_json
from maed.state import load_state
from maed_v2.training import source_hash as frozen_source_hash
from scripts.run_graph_causal_debias import read_reference, verify_reference_graph, report
from . import ARMS, PATH_NAMES, VERSION
from .diagnostics import gradient_summary, support_summary, weight_summary, full_test_support_summary
from .graph import PATHS, structural_hash
from .model import build_model

DEFAULT_RUN = "metapath_compgcn_seed2024_20261122"
HISTORY = ROOT / "runs/maed_v2_semantic_compgcn_seed2024_20261024_provenance"
RECEIPT_VERSION = 2
REQUIRED_OUTPUTS = frozenset(('run_config.json','initialization.json','graph_manifest.json','path_manifest.json',
    'last.pt','logits.npy','metrics.json','path_weights.npz','path_support.npz','diagnostics.json'))


def lock_json(path, value):
    # JSON turns integer mapping keys into strings and tuples into lists.
    frozen_lock_json(path, json.loads(json.dumps(value, allow_nan=False)))


def implementation_sources():
    files = sorted((ROOT / "metapath_graph").glob("*.py"))
    files += [ROOT / p for p in ("rich_graph.py", "graph_causal.py", "scripts/run_graph_causal_debias.py",
                                "scripts/run_metapath.py", "scripts/report_metapath.py", "scripts/run_metapath_all.ps1",
                                "scripts/check_metapath_engineering.py")]
    return {"frozen": frozen_source_hash(), "extension": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}}


def state_hash(model, include_gate=True):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not include_gate and name.startswith("layer.gate."):
            continue
        value = tensor.detach().cpu().contiguous().numpy()
        h.update(str((name, value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def git_snapshot():
    try:
        head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip())
        return {'head':head,'dirty':dirty,'authority':'Actual dependency hashes in run_config, including untracked source'}
    except (OSError, subprocess.CalledProcessError):
        return {'head':None,'authority':'Actual dependency hashes in run_config'}


def lock_initialization(path, value):
    if Path(path).exists():
        old = read_json(path)
        if {k:v for k,v in old.items() if k != 'git'} != {k:v for k,v in value.items() if k != 'git'}:
            raise ValueError('Model initialization/graph differs')
    else:
        write_json(path,value)


def verify_complete(output, contract=None):
    output = Path(output)
    receipt_path = output / "complete.json"
    if not receipt_path.exists():
        return False
    receipt = read_json(receipt_path)
    saved = read_json(output / "run_config.json")
    outputs = receipt.get('outputs')
    if receipt.get('receipt_version') != RECEIPT_VERSION or not isinstance(outputs,dict) or not REQUIRED_OUTPUTS.issubset(outputs):
        raise ValueError('Invalid/incomplete completion receipt: missing required outputs/schema')
    epochs = saved.get('config',{}).get('epochs')
    if not isinstance(epochs,int) or epochs < 1 or receipt.get('final_epoch') != epochs:
        raise ValueError('Completion receipt does not declare the final configured epoch')
    if not {f'epochs/{epoch:03d}.json' for epoch in range(1,epochs+1)}.issubset(outputs):
        raise ValueError('Completion receipt lacks complete epoch logs')
    if receipt.get("contract_hash") != digest(saved) or (contract is not None and saved != contract):
        raise ValueError("Completed run belongs to a different contract")
    for name, checksum in receipt["outputs"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or not path.is_file() or sha256(path) != checksum:
            raise ValueError(f"Completed output changed: {name}")
    return True


class EpochIndices(Sampler):
    def __init__(self, sampler, epoch):
        sampler.epoch = epoch
        self.indices = np.fromiter(iter(sampler), dtype="<i8", count=len(sampler))
        self.checksum = hashlib.sha256(self.indices.tobytes()).hexdigest()

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return (int(v) for v in self.indices)


def fit(model, graph, dataset, sampler, cfg, output, contract, device, *, after_batch=None, progress=True):
    """A failed partial epoch is replayed from the previous committed checkpoint."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    last = output / "last.pt"
    start = 0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["contract_hash"] != digest(contract):
            raise ValueError("Checkpoint contract/source/config mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"]
        restore_rng(saved["rng"])
    else:
        atomic_checkpoint(last, {"contract_hash": digest(contract), "epoch": 0,
                                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()})
    if not 0 <= start <= cfg["epochs"]:
        raise ValueError("Checkpoint epoch outside formal budget")
    for epoch in range(start, cfg["epochs"]):
        model.train()
        schedule = EpochIndices(sampler, epoch)
        loader = DataLoader(dataset, batch_size=cfg["bs"], sampler=schedule, num_workers=0)
        loss_sum = 0.
        started = time.perf_counter()
        gradients = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for batch, (head, rel, tail, labels) in enumerate(tqdm(loader, desc=f"{contract.get('dataset','toy')}/{contract.get('arm','MP')} epoch {epoch+1}/{cfg['epochs']}", disable=not progress)):
            head, rel, tail, labels = [v.to(device) for v in (head, rel, tail, labels)]
            optimizer.zero_grad(set_to_none=True)
            encoded = model.encode_graph(graph)
            loss = F.binary_cross_entropy(torch.sigmoid(model.score_logits(head, rel, tail, encoded)), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite BCE")
            loss.backward()
            if batch == 0:
                gradients = gradient_summary(model)
                if not all(row["finite"] for row in gradients.values()):
                    raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            loss_sum += float(loss.detach())
            if after_batch is not None:
                after_batch(epoch, batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {"epoch": epoch+1, "batches": len(loader), "loss": loss_sum/len(loader),
                  "sampling_sha256": schedule.checksum, "training_seconds": time.perf_counter()-started,
                  "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "first_batch_gradients": gradients,
                  "rec_draw_counts": {str(k):v for k,v in sampler.draw_counts.items()}}
        write_json(output / "epochs" / f"{epoch+1:03d}.json", record)
        atomic_checkpoint(last, {"contract_hash": digest(contract), "epoch": epoch+1,
                                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()})
    return optimizer


@dataclass
class ScoreExport:
    scores: np.ndarray
    weights: np.ndarray
    valid: np.ndarray
    resources: dict
    support: dict


def export_scores(model, bundle, factory, state, device, *, uids=None, progress=True, collect_support=True):
    model.eval()
    uids = np.asarray(state.test if uids is None else uids, dtype=int)
    if uids.ndim != 1 or not len(uids) or len(np.unique(uids)) != len(uids) or not np.isin(uids,state.test).all():
        raise ValueError('Export requires a nonempty, unique subset of test students')
    items = torch.tensor([bundle.entity2id[f"ex{i}"] for i in range(len(state.q))], device=device)
    rows, weights, masks = [], [], []
    student_counts, exercise_counts = [], []
    support_seconds = 0.
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        initial = model.semantic_initials()
        for uid in tqdm(uids, desc="Meta-path full-catalog B inference", disable=not progress):
            graph = factory.build_query(int(uid)).to(device)
            head = torch.tensor([bundle.entity2id[f"uid{uid}"]], device=device)
            encoded = model.encode_graph(graph, initial=initial, diagnostics=True)
            rows.append(model.score_rec_all(head, items, encoded, bundle.relation2id["rec"])[0].cpu().numpy())
            if model.layer.arm != "MP0":
                diag = encoded.diagnostics["student"]
                index = torch.where(diag["ids"] == head[0])[0]
                weights.append(diag["weights"][index][0].cpu().numpy())
                masks.append(diag["valid"][index][0].cpu().numpy())
            if collect_support and model.layer.arm != 'MP0':
                audit_started = time.perf_counter()
                counts = model.layer.support_counts(graph)
                student_counts.append(counts['student'][head[0]].cpu().numpy())
                exercise_counts.append(counts['exercise'][items].cpu().numpy())
                del counts
                support_seconds += time.perf_counter()-audit_started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-started
    resource = {"seconds": elapsed-support_seconds, "wall_seconds":elapsed, 'support_audit_seconds':support_seconds,
                "users": len(uids), 'peak_scope':'Scoring plus optional integer path-support audit',
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    support = {'applicable':np.asarray(bool(student_counts)), 'uids':uids,
               'path_names':np.asarray(PATH_NAMES), 'exercise_ids':np.arange(len(items)),
               'student_instance_counts':np.stack(student_counts) if student_counts else np.empty((len(uids),0),dtype=np.int64),
               'exercise_instance_counts':np.stack(exercise_counts) if exercise_counts else np.empty((len(uids),len(items),0),dtype=np.int64)}
    return ScoreExport(np.stack(rows),np.stack(weights) if weights else np.empty((len(uids),0)),
        np.stack(masks) if masks else np.empty((len(uids),0),dtype=bool),resource,support)


def run(dataset, arm, *, seed=2024, device_name="cuda", run_id=DEFAULT_RUN, neighbors=10, stage="run"):
    if dataset not in DATASETS or arm not in ARMS or stage not in ("prepare", "run", "evaluate"):
        raise ValueError("Unknown experiment setting")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or neighbors < 1 or not 0 <= seed < 2**32:
        raise ValueError("Invalid run ID/neighbor budget/seed")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no automatic CPU fallback")
    state = load_state(dataset)
    ctx, arrays, context = prepared(dataset)
    path = HISTORY / dataset / "C0/seed2024/best.pt"
    reference = read_reference(state, path)
    cfg = dict(reference["config"], seed=seed)
    e0 = ROOT / "runs/merit_frequency_20261022" / dataset / "E0/seed2024/uid_ex_scores.json"
    source = implementation_sources()
    contract = {"version": VERSION, "dataset": dataset, "arm": arm, "seed": seed,
        "device": device_name, "neighbors": neighbors, "config": cfg, "reference_sha256": sha256(path),
        "reference_usage": "configuration and provenance only; training initializes fresh weights",
        "state_hash": state.provenance["state_hash"], "context_hash": ctx.fingerprint,
        "pairs_sha256": context["pairs_sha256"], "E0_sha256": sha256(e0), "sources": source,
        "protocol": "six-family full training graph; independent current-student B query; final epoch",
        "sampling": "R-series RecSampler alpha=0; same epoch seed schedule across arms",
        "gate_hidden": 64, "residual": .5, "quality_budgets": {"Ada": .01, "KG4Ex-NOV-Set": .03}}
    contract = json.loads(json.dumps(contract))
    root = ROOT / "runs" / run_id
    output = root / dataset / arm / f"seed{seed}"
    if stage != "prepare" and verify_complete(output, contract):
        print("Verified complete:", output, flush=True)
        return
    model, bundle, protocol, factory = build_model(state, ctx, cfg, reference["assets"]["chunk_size"], seed, device, arm, neighbors)
    verify_reference_graph(protocol, reference)
    del reference
    graph = factory.build_training().to(device)
    initial = {"shared_state_sha256": state_hash(model, False), "full_state_sha256": state_hash(model),
               "parameters": sum(p.numel() for p in model.parameters()),
               "graph_sha256": structural_hash(graph), "git":git_snapshot()}
    common = {k:v for k,v in contract.items() if k != "arm"}
    common.update(shared_initial_sha256=initial["shared_state_sha256"], train_graph_sha256=initial["graph_sha256"])
    lock_json(root / "controls" / dataset / f"seed{seed}.json", common)
    query = factory.build_query(int(state.test[0]))
    path_manifest = {"formula": "weighted-instance-mean; intermediate h0; CompGCN mult; shared LN+tanh",
        "path_names": PATH_NAMES, "receiver_paths": PATHS,
        "student_fusion": 'not_applicable' if arm=='MP0' else 'learned' if arm=='MP2' else 'equal',
        "exercise_fusion": 'not_applicable' if arm=='MP0' else "equal",
        "KC_branch": 'mixed CompGCN for all entity types' if arm=='MP0' else "shared two-layer mixed CompGCN; auxiliary supervision only",
        "train_support": support_summary(graph, factory.entity_kinds.to(device), [bundle.entity2id[f"uid{u}"] for u in state.train]),
        "first_query_sha256": structural_hash(query),
        "first_query_support": support_summary(query, factory.entity_kinds, [query.query_entity])}
    if stage == "prepare":
        write_json(root / "preflight" / dataset / f"{arm}_seed{seed}.json", {"contract": contract,
            "initialization": initial, "graph": factory.manifest, "paths": path_manifest})
        print(f"Meta-path input checks passed: {dataset}/{arm} | device={device}", flush=True)
        return
    lock_json(output / "run_config.json", contract)
    lock_initialization(output / "initialization.json", initial)
    lock_json(output / "graph_manifest.json", factory.manifest)
    lock_json(output / "path_manifest.json", path_manifest)
    if stage == "run":
        original = model_modules()
        triples = original.read_triples(state.graph / "triples.txt", bundle.entity2id, bundle.relation2id)
        data = original.TripleDataset(triples, bundle.id2relation, bundle.exercise_entity_ids.cpu().tolist(),
            original.build_positive_tails_by_hr(triples), cfg["negative_ratio"], seed)
        sampler = RecSampler(data, bundle.relation2id["rec"], state, bundle.entity2id, ctx.difficulty, 0., seed)
        fit(model, graph, data, sampler, cfg, output, contract, device)
        del data, sampler
    else:
        ck = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if ck["contract_hash"] != digest(contract) or ck["epoch"] != cfg["epochs"]:
            raise ValueError("Evaluation requires the final complete-epoch checkpoint")
        model.load_state_dict(ck["model"], strict=True)
    exported = export_scores(model, bundle, factory, state, device)
    scores, weights, valid, resources = exported.scores,exported.weights,exported.valid,exported.resources
    quality = evaluate(ctx, load_scores(e0, ctx), arrays["evaluation"])
    baseline_path = root / dataset / "MP0" / f"seed{seed}"
    baseline = scores if arm == "MP0" else None
    if arm != "MP0" and verify_complete(baseline_path):
        baseline = np.load(baseline_path / "logits.npy", allow_pickle=False)
    report(output, ctx, arrays["evaluation"], scores, reference=baseline, quality_reference=quality)
    np.savez_compressed(output / "path_weights.npz", uids=state.test, path_names=np.asarray(PATH_NAMES if weights.shape[1] else []), weights=weights, valid=valid)
    np.savez_compressed(output / 'path_support.npz',**exported.support)
    diagnostics = {"resources": resources, "weights": weight_summary(weights, valid, state.test, state, factory),
                   'full_test_support':full_test_support_summary(exported.support),
                   "sensitivity_scope": "First up to 3 test UIDs, fixed checkpoint; inference sensitivity only",
                   "path_masks": {}}
    if arm != "MP0":
        probe = state.test[:3]
        original_rank = np.argsort(-scores[:len(probe)], axis=1, kind="stable")
        for p, name in enumerate(PATH_NAMES):
            with model.layer.mask_paths([p]):
                changed = export_scores(model,bundle,factory,state,device,uids=probe,progress=False,collect_support=False).scores
            ranked = np.argsort(-changed, axis=1, kind="stable")
            diagnostics["path_masks"][name] = [{"uid": int(uid), "N": n,
                "set_overlap": len(set(a[:n]) & set(b[:n]))/n}
                for uid, a, b in zip(probe, original_rank, ranked) for n in (5,10,20,50)]
    write_json(output / "diagnostics.json", diagnostics)
    if implementation_sources() != source:
        raise ValueError('Source files changed during execution; completion receipt withheld')
    write_json(output / "complete.json", {"receipt_version":RECEIPT_VERSION,'final_epoch':cfg['epochs'],"contract_hash": digest(contract),
        "outputs": {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file() and p.name != "complete.json"}})
    print("Completed:", output, flush=True)
