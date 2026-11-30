"""Run one predeclared graph/rec-sampling arm, or the four fixed-checkpoint masks."""
import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import graph_causal
from debias.context import load_scores
from debias.io import digest, model_modules, read_json, sha256, write_json
from debias.metrics import conditional_preference, evaluate
from debias.prepare import prepared
from debias.training import atomic_checkpoint, restore_rng, rng_state
from graph_causal import RecSampler, RelationChannels, TwoStepChannels, add_content_edges, mask_messages
from maed.io import lock_json
from maed.state import load_state
from maed_v2.graph_protocol import make_graph
from maed_v2.training import build_runtime, read_checkpoint, source_hash

HISTORY = ROOT / "runs/maed_v2_semantic_compgcn_seed2024_20261024_provenance"
DATASETS = ("Eedi", "algebra2005", "XES3G5M-sub-small")


def dataset_hashes(files):
    """Compare archived Windows paths and current paths by their dataset suffix."""
    result = {}
    for path, checksum in files.items():
        _, marker, relative = path.replace("\\", "/").rpartition("/Data_Fin_New/")
        if not marker or relative in result:
            raise ValueError(f"Invalid dataset receipt path: {path}")
        result[relative] = checksum
    return result


def reference_source_hashes():
    """Reproduce frozen v2 receipts with either OS's relative-path spelling.

    File bytes and the inherited source digest remain exact. Only v2 dictionary
    keys differ: the historical writer used str(Path), which is OS-dependent.
    """
    from maed.io import source_hash as inherited_hash
    files = sorted((ROOT / 'maed_v2').glob('*.py'))
    files += [ROOT / 'scripts/run_maed_v2_training.py']
    posix = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    windows = {str(PureWindowsPath(name)): checksum for name, checksum in posix.items()}
    inherited = inherited_hash()
    return {style: digest({'inherited': inherited, 'v2': entries})
            for style, entries in (('posix', posix), ('windows', windows))}


def reference_checkpoint_reader(archived_source_hash):
    """Use the unchanged validator after proving platform-only equivalence."""
    current = source_hash()
    if archived_source_hash == current:
        return read_checkpoint
    equivalents = reference_source_hashes().values()
    if current not in equivalents or archived_source_hash not in equivalents:
        raise ValueError('Checkpoint source hash differs from current implementation')
    # Bind the verified historical digest in an isolated function namespace.
    # All frozen validation code stays intact; no module global or receipt is
    # modified, so concurrent/native readers keep their original behavior.
    namespace = dict(read_checkpoint.__globals__, source_hash=lambda: archived_source_hash)
    reader = FunctionType(read_checkpoint.__code__, namespace, read_checkpoint.__name__,
                          read_checkpoint.__defaults__, read_checkpoint.__closure__)
    reader.__kwdefaults__ = read_checkpoint.__kwdefaults__
    return reader


def read_reference(state, path):
    # Rebind dataset locations and accept source path spelling differences only
    # after independently proving byte-identical frozen implementations.
    archived = torch.load(path, map_location="cpu", weights_only=False)
    old_files = archived["assets"]["graph_audit"]["state_sources"]
    old_hash = archived["assets"]["state_hash"]
    if (digest(old_files) != old_hash
            or dataset_hashes(old_files) != dataset_hashes(state.provenance["files"])):
        raise ValueError("Reference education state files differ")
    reader = reference_checkpoint_reader(archived.get('source_hash'))
    del archived
    legacy_state = replace(state, provenance={**state.provenance, "state_hash": old_hash})
    return reader(legacy_state, path)


def verify_reference_graph(protocol, reference):
    assets = reference["assets"]
    old_audit = assets["graph_audit"]
    if dataset_hashes(old_audit["graph_sources"]) != dataset_hashes(protocol.manifest["graph_sources"]):
        raise ValueError("Reference graph input files differ")
    graph_id = protocol.base.graph_id
    if graph_id != assets["base_graph_id"]:
        graph_id = make_graph(protocol._train_rows, protocol.base.nentity,
                              protocol.inverse_ids, audit=old_audit).graph_id
    if graph_id != assets["base_graph_id"]:
        raise ValueError("Reference graph structure differs")


def score_variants(model, bundle, protocol, state, device, variants, content=False):
    model.eval()
    items = torch.tensor([bundle.entity2id[f"ex{i}"] for i in range(len(state.q))], device=device)
    rows = {name: [] for name in variants}
    with torch.no_grad():
        initial = model.semantic_initials()
        for user in tqdm(state.test, desc="Full B inference"):
            graph = protocol.query(int(user)).to(device)
            if content:
                graph = add_content_edges(graph, state, bundle, model)
            head = torch.tensor([bundle.entity2id[f"uid{user}"]], device=device)
            for name, family in variants.items():
                snapshot = mask_messages(graph, family) if family in (0, 1) else graph
                encoded = model.encode_graph(snapshot, initial=initial, neighbors=family != -1)
                logits = model.score_rec_all(head, items, encoded, bundle.relation2id["rec"])
                rows[name].append(logits.cpu().numpy()[0])
    return {name: np.stack(scores) for name, scores in rows.items()}


def report(output, ctx, pairs, scores, reference=None, quality_reference=None):
    if scores.shape != (len(ctx.test), len(ctx.q)) or not np.isfinite(scores).all():
        raise ValueError("Invalid full-catalog scores")
    result = evaluate(ctx, scores, pairs, baseline=reference)
    _, high, low = pairs.T
    eligible = (
        (ctx.q[high] == ctx.q[low]).all(1)
        & (np.abs(ctx.difficulty[high] - ctx.difficulty[low]) <= .1)
        & (np.abs(ctx.discrimination[high] - ctx.discrimination[low]) <= .1)
    )
    strict = pairs[eligible]
    result["strict_CFP"] = conditional_preference(scores, ctx.test, strict)
    supported = {int(u): set(strict[strict[:, 0] == u, 1:].ravel()) for u in np.unique(strict[:, 0])}
    for n, values in result["top_n"].items():
        k = int(n)
        values["strict_pair_slot_coverage"] = sum(
            len(set(row["exercises"][:k]) & supported.get(row["uid"], set()))
            for row in result["ranked_top50"]
        ) / (len(ctx.test) * k)
    if quality_reference is not None:
        reference_rows = {(row["uid"], row["N"]): row for row in quality_reference["per_user"]}
        for row in result["per_user"]:
            other = reference_rows[row["uid"], row["N"]]
            for metric in ("Ada", "KG4Ex-NOV-Set"):
                row[f"{metric}_delta_vs_E0"] = row[metric] - other[metric]
        for n, values in result["top_n"].items():
            students = [row for row in result["per_user"] if row["N"] == int(n)]
            for metric, budget in (("Ada", .01), ("KG4Ex-NOV-Set", .03)):
                deltas = [row[f"{metric}_delta_vs_E0"] for row in students]
                values[f"{metric}_delta_vs_E0"] = float(np.mean(deltas))
                values[f"{metric}_student_exceed_rate"] = float(np.mean(np.array(deltas) < -budget))
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "logits.npy", scores)
    write_json(output / "metrics.json", result)
    return result


def diagnostics(state, checkpoint, reference, output, ctx, arrays, device, quality_reference):
    receipt_path = checkpoint.parent / "diagnostics/best_C0/audit_complete.json"
    baseline = {}
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if (receipt["checkpoint_sha256"] != sha256(checkpoint)
                or receipt["source_hash"] != reference["source_hash"]
                or receipt["contract_hash"] != reference["contract_hash"]):
            raise ValueError("Cached masks belong to a different checkpoint or source")
        for arm, name in (("A0", "B_full"), ("A3", "B_no_neighbors")):
            filename = name + ".logits.npy"
            path = receipt_path.parent / filename
            if sha256(path) != receipt["outputs"][filename]:
                raise ValueError(f"Cached scores changed: {path}")
            baseline[arm] = np.load(path, allow_pickle=False)
    model, bundle, protocol = build_runtime(
        state, reference["config"], reference["assets"]["chunk_size"],
        reference["contract"]["seed"], torch.device(device),
    )
    verify_reference_graph(protocol, reference)
    model.load_state_dict(reference["model_state_dict"], strict=True)
    variants = {"A1": 0, "A2": 1}
    if not baseline:
        variants.update(A0=None, A3=-1)
    scores = {**baseline, **score_variants(model, bundle, protocol, state, device, variants)}
    summary = {}
    for arm in sorted(scores):
        result = report(output / arm, ctx, arrays["evaluation"], scores[arm],
                        scores["A0"], quality_reference)
        summary[arm] = {"Top10": result["top_n"]["10"], "strict_CFP": result["strict_CFP"]["value"]}
    write_json(output / "summary.json", summary)


def train_arm(state, reference, output, ctx, arrays, args, contract, graph_name, alpha, quality_reference):
    cfg = dict(reference["config"], seed=args.seed)
    chunk = reference["assets"]["chunk_size"]
    device = torch.device(args.device)
    model, bundle, protocol = build_runtime(state, cfg, chunk, args.seed, device)
    verify_reference_graph(protocol, reference)
    if graph_name != "G0":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 240024)
            layer_type = RelationChannels if graph_name == "G1" else TwoStepChannels
            layer = layer_type(model.layer.dimension, chunk)
        layer.load_state_dict(model.layer.state_dict(), strict=False)
        model.layer = layer.to(device=device, dtype=model.base.b.dtype)
    graph = protocol.base.to(device)
    if graph_name == "G3":
        graph = add_content_edges(graph, state, bundle, model)
    original = model_modules()
    triples = original.read_triples(state.graph / "triples.txt", bundle.entity2id, bundle.relation2id)
    dataset = original.TripleDataset(
        triples, bundle.id2relation, bundle.exercise_entity_ids.cpu().tolist(),
        original.build_positive_tails_by_hr(triples), cfg["negative_ratio"], args.seed,
    )
    sampler = RecSampler(dataset, bundle.relation2id["rec"], state, bundle.entity2id,
                         ctx.difficulty, alpha, args.seed)
    loader = DataLoader(dataset, batch_size=cfg["bs"], sampler=sampler)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    last = output / "last.pt"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["contract_hash"] != digest(contract):
            raise ValueError("Training checkpoint belongs to a different experiment")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        start = ck["epoch"]
    if alpha and not sampler.eligible_draws:
        raise ValueError("No training stratum contains both higher- and lower-frequency items")
    for epoch in range(start, cfg["epochs"]):
        model.train()
        sampler.epoch = epoch
        loss_sum = 0.
        for h, r, t, labels in tqdm(loader, desc=f"{args.arm} epoch {epoch + 1}/{cfg['epochs']}"):
            h, r, t, labels = (value.to(device) for value in (h, r, t, labels))
            optimizer.zero_grad(set_to_none=True)
            encoded = model.encode_graph(graph)
            probabilities = torch.sigmoid(model.score_logits(h, r, t, encoded))
            loss = F.binary_cross_entropy(probabilities, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite supervised loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        names = bundle.id2entity
        write_json(output / "epochs" / f"{epoch + 1:03d}.json", {
            "loss": loss_sum / len(loader), "batches": len(loader),
            "original_rec_counts": {names[k]: v for k, v in sampler.original_counts.items()},
            "draw_counts": {names[k]: v for k, v in sampler.draw_counts.items()},
            "eligible_draws": sampler.eligible_draws, "total_rec_draws": sum(sampler.draw_counts.values()),
        })
        atomic_checkpoint(last, {"contract_hash": digest(contract), "epoch": epoch + 1,
                                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "rng": rng_state()})
    scores = score_variants(model, bundle, protocol, state, device, {"final": None}, graph_name == "G3")
    report(output, ctx, arrays["evaluation"], scores["final"], quality_reference=quality_reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("audit", "G0", "G1", "G2", "G3", "F0", "F1"))
    parser.add_argument("--dataset", default="Eedi", choices=DATASETS)
    parser.add_argument("--selected-graph", choices=("G1", "G2", "G3"))
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--run-id", default="graph_causal_20261105")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if (args.arm == "F1") != (args.selected_graph is not None):
        parser.error("--selected-graph is required for F1 only")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be a 32-bit unsigned integer")
    path = args.reference or HISTORY / args.dataset / "C0/seed2024/best.pt"
    state = load_state(args.dataset)
    reference = read_reference(state, path)
    if reference["method"] != "C0":
        raise ValueError("Reference must be a C0 checkpoint")
    ctx, arrays, manifest = prepared(args.dataset)
    e0 = ROOT / "runs/merit_frequency_20261022" / args.dataset / "E0/seed2024/uid_ex_scores.json"
    graph_name = args.selected_graph or ("G0" if args.arm == "F0" else args.arm)
    alpha = .5 if args.arm in ("F0", "F1") else 0.
    output = ROOT / "runs" / args.run_id / args.dataset / args.arm / f"seed{args.seed}"
    contract = {"dataset": args.dataset, "arm": args.arm, "graph": graph_name, "alpha": alpha,
                "seed": args.seed, "device": args.device, "reference_sha256": sha256(path),
                "state_hash": state.provenance["state_hash"], "context_id": manifest["context_id"],
                "pairs_sha256": manifest["pairs_sha256"], "maed_v2_source": source_hash(),
                "quality_reference_seed2024_E0": sha256(e0),
                "experiment_source": [sha256(__file__), sha256(graph_causal.__file__)]}
    lock_json(output / "run_config.json", contract)
    complete = output / "complete.json"
    if complete.exists():
        receipt = read_json(complete)
        if all(sha256(output / name) == value for name, value in receipt["outputs"].items()):
            print(f"Verified complete: {output}")
            return
        raise ValueError("Completed output changed")
    quality_reference = evaluate(ctx, load_scores(e0, ctx), arrays["evaluation"])
    if args.arm == "audit":
        diagnostics(state, path, reference, output, ctx, arrays, args.device, quality_reference)
    else:
        train_arm(state, reference, output, ctx, arrays, args, contract, graph_name, alpha, quality_reference)
    write_json(complete, {"outputs": {p.relative_to(output).as_posix(): sha256(p)
                                    for p in output.rglob("*") if p.is_file()}})
    print(output)


if __name__ == "__main__":
    main()
