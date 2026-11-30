"""One evaluation definition for trained models, archived baselines, and Rule."""
import numpy as np

from debias.io import ROOT, TOP_NS, read_json, sha256
from debias.metrics import evaluate, total_variation
from kc_popularity_audit import projection, list_exposure
from knowledge_calibration import reference_jsd
from need_alignment import score_ranking
from scripts.analyze_model_need_alignment import ARCHIVE, BASELINES, archive_root


def measure(ctx, scores, *, ns=TOP_NS):
    scores = np.asarray(scores)
    if scores.shape != (len(ctx.test), len(ctx.q)) or not np.isfinite(scores).all():
        raise ValueError("Invalid aligned full-catalog scores")
    result = evaluate(ctx, scores, np.empty((0, 3), dtype=np.int64), top_ns=ns)
    projection_matrix = projection(ctx.q)
    ranking = np.array([row["exercises"] for row in result["ranked_top50"]])
    rule = np.array([ctx.rule(int(uid), max(ns)) for uid in ctx.test])
    user_rows = {(row["uid"], row["N"]): row for row in result["per_user"]}
    for n in ns:
        needs = list_exposure(rule[:, :n], projection_matrix)
        actual = list_exposure(ranking[:, :n], projection_matrix)
        jsd, valid = reference_jsd(needs, actual)
        if not valid.all():
            raise ValueError("Missing rule knowledge-point distribution")
        population_jsd, _ = reference_jsd(needs.sum(0, keepdims=True), actual.sum(0, keepdims=True))
        result["top_n"][str(n)].update(
            JSD_need=float(jsd.mean()), KC_JSD_population=float(population_jsd[0]),
            KC_TV_population=total_variation(needs.sum(0), actual.sum(0)),
        )
        for uid, value in zip(ctx.test, jsd):
            user_rows[int(uid), n]["JSD_need"] = float(value)
    result.pop("CFP")  # This experiment evaluates the agreed ranking metrics.
    return result


def archived_baselines(ctx, archive=ARCHIVE, reference_data_root=None):
    """Load original seed-2024 ranking artifacts with matching historical data."""
    if reference_data_root is None:
        reference_data_root = archive.parent.parent / "Data_Fin_New"
    canonical = ROOT / "Data_Fin_New"
    for current, names in (
        (ctx.graph, ("Q.txt", "entities.dict", "relations.dict", "triples.txt", "test_triples.txt",
                     "stu2know_mastery.json", "stu2ex_forget.json", "stu2ex_recommend_full_precision.json")),
        (ctx.raw, ("student_split.csv", "interactions_all.csv")),
    ):
        old = reference_data_root / current.relative_to(canonical)
        for name in names:
            if sha256(old / name) != sha256(current / name):
                raise ValueError(f"Historical and current evaluation data differ: {old / name}")
    folder = archive / archive_root(ctx.name).relative_to(ARCHIVE)
    source_graph = ctx.graph.relative_to(canonical).as_posix().lower()

    def same_source(path, suffix):
        return str(path).replace(chr(92), "/").lower().endswith("/" + suffix)

    manifest = read_json(folder / "manifest.json")
    if not same_source(manifest["data_dir"], source_graph):
        raise ValueError(f"Historical graph protocol differs: {folder}")
    traditional = folder / "traditional_baselines"
    cf_protocol_path = traditional / "cf_protocol.json"
    protocol = read_json(cf_protocol_path)
    if (protocol.get("mode") != "split_safe_knn" or protocol.get("neighbor_count") != 20
        or not same_source(protocol["raw_dir"], ctx.raw.relative_to(canonical).as_posix().lower())
        or protocol["library"] != "outer_train_learners_only"
        or protocol["queries"] != "outer_test_learners_observed_history_only"):
        raise ValueError(f"Historical collaborative filtering protocol differs: {traditional}")
    for model in BASELINES:
        if model in BASELINES[:3]:
            scores = traditional / "outputs"
            policy_path = cf_protocol_path
        else:
            root = folder / model / "seed2024"
            config = read_json(root / "config.json")
            expected_model = "TransE" if model == "TransE-adv" else model
            if (config["seed"] != 2024 or config["model"] != expected_model
                or config["negative_adversarial_sampling"] != (model == "TransE-adv")
                or not same_source(config["data_path"], source_graph)):
                raise ValueError(f"Historical KGE protocol differs: {root}")
            scores = root / "scores"
            policy_path = scores / "scoring_protocol.json"
            translation = model in {"TransE", "TransE-adv"}
            expected = {
                "model": model, "candidate_type": "exercise_only", "cognitive_relations": ["mlkc", "exfr"],
                "transE_policy": "legacy_kg4ex_compatible" if translation else None,
                "non_transE_policy": None if translation else "model_native_tail_state_then_rec",
            }
            policy = read_json(policy_path)
            if any(k not in policy or policy[k] != v for k, v in expected.items()):
                raise ValueError(f"Historical KGE ranking protocol differs: {policy_path}")
        path = scores / f"{model}_uid_ex_scores.json"
        checksum = sha256(path)
        matrix, _ = score_ranking(read_json(path), ctx.test, len(ctx.q))
        if sha256(path) != checksum:
            raise ValueError(f"Historical score file changed while reading: {path}")
        yield model, matrix, {"file": str(path), "sha256": checksum,
                              "scoring_protocol": str(policy_path), "protocol_sha256": sha256(policy_path)}
