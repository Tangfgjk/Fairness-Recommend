"""Read-only audit of the externally supplied XES graph package."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import datetime
import sys

import numpy as np
import pandas as pd
import networkx as nx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Software\WeiXin liaotianjilu\xwechat_files\wxid_3qg0g1bh75l622_b46e\msg\file\2026-11\data\data\xes3g5m")
OUT = ROOT / "runs" / "探索性实验" / "external_xes_graph_audit_20261122"


def read_json(name):
    return json.loads((SOURCE / name).read_text(encoding="utf-8-sig"))


def read_csv(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def histogram(values):
    return dict(sorted(Counter(values).items()))


def describe(values):
    a = np.asarray(list(values), dtype=float)
    return {k: float(v) for k, v in zip(["min", "median", "mean", "max"], [a.min(), np.median(a), a.mean(), a.max()])} if len(a) else {}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"source": str(SOURCE), "audit_date": "2026-11-22", "files": []}
    for f in sorted(SOURCE.iterdir()):
        if f.is_file() and f.suffix in {".csv", ".json"}:
            result["files"].append({"name": f.name, "bytes": f.stat().st_size,
                                    "modified_local": datetime.datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                                    "sha256": sha(f)})
    skills = read_json("id2skill.json")
    items = read_json("kc2items.json")
    name_ids = defaultdict(list)
    for k, name in skills.items():
        name_ids[name].append(k)
    result["dictionaries"] = {
        "skills": len(skills), "unique_skill_names": len(name_ids),
        "duplicate_skill_names": {k: v for k, v in name_ids.items() if len(v) > 1},
        "kc2items_keys_equal_skill_keys": set(items) == set(skills),
        "distinct_items": len({i for v in items.values() for i in v}),
        "item_skill_links": sum(map(len, items.values())),
        "items_per_skill": describe(map(len, items.values())),
    }
    q = defaultdict(set)
    for k, v in items.items():
        for i in v:
            q[int(i)].add(int(k))
    result["dictionaries"]["skills_per_item_histogram"] = histogram(map(len, q.values()))
    concepts = json.loads((ROOT / "Data_Fin_New/XES3G5M-sub-small/raw_compact/concept_metadata.json").read_text(encoding="utf-8"))["concepts"]
    exercises = json.loads((ROOT / "Data_Fin_New/XES3G5M-sub-small/raw_compact/exercise_metadata.json").read_text(encoding="utf-8"))["exercises"]
    own_names = {c["name"] for c in concepts}
    own_ext_ids = {i for name in own_names for i in name_ids.get(name, [])}
    matched = [{"our_entity": c["entity_id"], "our_raw_concept_id": c["raw_concept_id"],
                "name": c["name"], "external_skill_ids": name_ids.get(c["name"], [])} for c in concepts]
    (OUT / "concept_mapping.json").write_text(json.dumps(matched, ensure_ascii=False, indent=2), encoding="utf-8")
    result["our_subset_mapping"] = {
        "our_concepts": len(concepts), "names_matched": sum(bool(r["external_skill_ids"]) for r in matched),
        "names_unmatched": [r["name"] for r in matched if not r["external_skill_ids"]],
        "same_numeric_id_and_name": sum(skills.get(str(c["raw_concept_id"])) == c["name"] for c in concepts),
        "our_exercises": len(exercises),
    }
    hierarchy_versions = {}
    for filename in ["hierarchy_graph.csv", "hierarchy_graph_v1.csv"]:
        rows = read_csv(filename)
        hierarchy_rows = [r for r in rows if r["relationship"] == "HIERARCHY"]
        similarity_rows = [r for r in rows if r["relationship"] == "SIMILARITY"]
        leaf_parent = defaultdict(set)
        parent_ids, parent_names = defaultdict(set), defaultdict(set)
        unknown, bad_names = [], []
        for r in hierarchy_rows:
            leaf_parent[r["source_id"]].add(r["target_id"])
            parent_ids[r["target_id"]].add(r["target"])
            parent_names[r["target"]].add(r["target_id"])
            if r["source_id"] not in skills:
                unknown.append(r)
            elif skills[r["source_id"]] != r["source"]:
                bad_names.append(r)
        pairs = {(r["source_id"], r["target_id"]) for r in hierarchy_rows}
        g = nx.DiGraph(); g.add_edges_from(pairs)
        h = {
            "total_rows": len(rows), "hierarchy_rows": len(hierarchy_rows), "similarity_rows": len(similarity_rows),
            "distinct_hierarchy_edges": len(pairs), "duplicate_hierarchy_edges": len(hierarchy_rows)-len(pairs),
            "leaf_nodes": len(leaf_parent), "parent_nodes": len(parent_ids),
            "edge_types": dict(Counter(r["relationship"] for r in rows)),
            "unknown_leaf_ids": len(unknown), "leaf_name_mismatches": len(bad_names),
            "uncovered_leaves": len(set(skills) - set(leaf_parent)),
            "multi_parent_leaves": sum(len(v) > 1 for v in leaf_parent.values()),
            "parents_per_leaf": histogram(map(len, leaf_parent.values())),
            "parent_id_name_conflicts": {k: list(v) for k, v in parent_ids.items() if len(v) > 1},
            "duplicate_parent_names": {k: list(v) for k, v in parent_names.items() if len(v) > 1},
            "same_text_leaf_parent_edges": sum(r["source"] == r["target"] for r in hierarchy_rows),
            "is_DAG": nx.is_directed_acyclic_graph(g),
            "max_directed_path_length": nx.dag_longest_path_length(g) if nx.is_directed_acyclic_graph(g) else None,
            "our_subset_leaves_covered": len(set(leaf_parent) & own_ext_ids),
            "our_subset_parents": len({r["target_id"] for r in hierarchy_rows if r["source_id"] in own_ext_ids}),
            "examples": rows[:3],
        }
        hierarchy_versions[filename] = (hierarchy_rows, h, parent_names)
        result[filename] = h
    oldrows = hierarchy_versions["hierarchy_graph_v1.csv"][0]
    newrows = hierarchy_versions["hierarchy_graph.csv"][0]
    oldset = {(r["source"], r["target"]) for r in oldrows}
    newset = {(r["source"], r["target"]) for r in newrows}
    oldid = {r["target_id"]: r["target"] for r in oldrows}
    newid = {r["target_id"]: r["target"] for r in newrows}
    result["hierarchy_version_difference"] = {
        "retained_named_edges": len(oldset & newset), "added_named_edges": len(newset-oldset),
        "removed_named_edges": len(oldset-newset),
        "parent_ids_with_changed_meaning": sum(oldid[k] != newid[k] for k in oldid.keys() & newid.keys()),
    }
    for name, hierarchy_name in [("hierarchy_similarity.json", "hierarchy_graph.csv"), ("hierarchy_similarity_v2.json", "hierarchy_graph_v1.csv")]:
        rows = read_json(name)
        parents = set(hierarchy_versions[hierarchy_name][2])
        named_edges = [(r["source"], r["target"]) for r in rows]
        endpoints = {n for pair in named_edges for n in pair}
        keys = set(named_edges)
        result[name] = {
            "rows": len(rows), "nodes": len(endpoints), "distinct_directed_pairs": len(keys),
            "distinct_undirected_pairs": len({tuple(sorted(p)) for p in keys}),
            "duplicate_pairs": len(rows)-len(keys), "self_loops": sum(a == b for a,b in named_edges),
            "reverse_pair_count": sum((b,a) in keys for a,b in keys)//2,
            "score_histogram": histogram(r["score"] for r in rows),
            "endpoints_in_paired_hierarchy": len(endpoints & parents),
            "endpoints_outside_paired_hierarchy": sorted(endpoints-parents), "examples": rows[:3],
        }
    for name in ["hierarchy_raw_input.json", "hierarchy_raw_input_v1.json", "hierarchy_filtered_input.json"]:
        x = read_json(name)
        pairs = {(leaf,parent) for parent,leaves in x.items() for leaf in leaves}
        result[name] = {"parent_names": len(x), "named_pairs": len(pairs),
                        "unknown_leaf_names": sorted({a for a,b in pairs if a not in name_ids}),
                        "pairs_not_in_latest_graph": len(pairs-newset),
                        "latest_graph_pairs_not_in_input": len(newset-pairs)}
    rows = read_csv("prerequisite_graph.csv")
    pairs = {(r["source_id"],r["target_id"]) for r in rows}
    graph = nx.DiGraph(); graph.add_edges_from(pairs)
    scc = sorted([v for v in nx.strongly_connected_components(graph) if len(v)>1], key=len, reverse=True)
    subpairs = {(a,b) for a,b in pairs if a in own_ext_ids and b in own_ext_ids}
    allnodes = {a for a,b in pairs}|{b for a,b in pairs}
    result["prerequisite_graph.csv"] = {
        "rows": len(rows), "edges": len(pairs), "nodes": len(allnodes), "duplicate_edges": len(rows)-len(pairs),
        "unknown_nodes": sorted(allnodes-set(skills)),
        "name_mismatches": sum(skills.get(r["source_id"]) != r["source"] or skills.get(r["target_id"]) != r["target"] for r in rows),
        "weight_histogram": histogram(float(r["weight"]) for r in rows),
        "relation_types": dict(Counter(r["relationship"] for r in rows)),
        "self_loops": sum(a==b for a,b in pairs), "reverse_pair_count": sum((b,a) in pairs for a,b in pairs if a!=b)//2,
        "is_DAG": nx.is_directed_acyclic_graph(graph), "nontrivial_SCC_count": len(scc),
        "largest_SCC_sizes": [len(v) for v in scc[:10]],
        "SCC_name_examples": [[skills.get(n,n) for n in sorted(v)[:12]] for v in scc[:3]],
        "our_subset_induced_edges": len(subpairs), "our_subset_nodes_with_edges": len({n for p in subpairs for n in p}),
        "examples": rows[:5],
    }
    print('Graph structure audit complete', flush=True)
    total = missing = correct = encoded_bad = name_bad = q_bad = 0
    sets = {k:set() for k in ["user_id","user_idx","problem_id","item_idx","skill_id","skill_idx"]}
    mappings = {k:set() for k in ["users", "items", "skills"]}
    actual_q = defaultdict(set)
    external_original_item = defaultdict(set)
    tmin, tmax = None, None
    skill_pairs = set()
    hashes = []
    event_hashes = []
    years = Counter()
    for chunk in pd.read_csv(SOURCE / "xes3g5m.csv", chunksize=250000):
        total += len(chunk); missing += int(chunk.isna().sum().sum()); correct += int(chunk.correct.sum())
        encoded_bad += int((chunk.skill_with_answer != 2*chunk.skill_idx+chunk.correct).sum())
        for k in sets:
            sets[k].update(chunk[k].unique().tolist())
        for name,a,b in [("users","user_id","user_idx"),("items","problem_id","item_idx"),("skills","skill_id","skill_idx")]:
            mappings[name].update(map(tuple, chunk[[a,b]].drop_duplicates().to_numpy().tolist()))
        skill_pairs.update(map(tuple, chunk[["skill_idx","skill_name"]].drop_duplicates().to_numpy().tolist()))
        for item, skill in chunk[["item_idx","skill_idx"]].drop_duplicates().to_numpy():
            actual_q[int(item)].add(int(skill))
        for original, idx in chunk[["problem_id","item_idx"]].drop_duplicates().to_numpy():
            external_original_item[int(original)].add(int(idx))
        cmin, cmax = int(chunk.event_time.min()), int(chunk.event_time.max())
        tmin = cmin if tmin is None else min(cmin,tmin); tmax = cmax if tmax is None else max(cmax,tmax)
        hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())
        event_hashes.append(pd.util.hash_pandas_object(chunk[["user_idx","item_idx","event_time","correct"]], index=False).to_numpy())
        years.update(pd.to_datetime(chunk.event_time, unit="ms", utc=True).dt.year.value_counts().to_dict())
    name_bad = sum(skills.get(str(k)) != v for k,v in skill_pairs)
    qdiff = sum(actual_q[i] != q.get(i,set()) for i in actual_q.keys() | q.keys())
    result["interactions"] = {
        "rows":total,"distinct_counts":{k:len(v) for k,v in sets.items()},
        "correct_rate":correct/total,"missing_cells":missing,
        "duplicate_full_rows_by_64bit_hash": total-int(len(np.unique(np.concatenate(hashes)))),
        "unique_user_item_time_correct_keys_by_64bit_hash": int(len(np.unique(np.concatenate(event_hashes)))),
        "timestamp_year_row_counts": dict(sorted(years.items())),
        "skill_with_answer_formula": "2 * skill_idx + correct", "encoding_violations":encoded_bad,
        "skill_id_name_mismatches":name_bad,"kc2items_item_mismatches":qdiff,
        "time_range_UTC": [datetime.datetime.fromtimestamp(t/1000,datetime.timezone.utc).isoformat() for t in [tmin,tmax]],
        "mapping_pairs":{k:len(v) for k,v in mappings.items()},
        "mapping_one_to_one":{k:len(v)==len({a for a,b in v})==len({b for a,b in v}) for k,v in mappings.items()},
        "raw_and_index_same_pairs":{k:sum(a==b for a,b in v) for k,v in mappings.items()},
    }
    inverse_skills = defaultdict(list)
    for raw, idx in mappings["skills"]:
        inverse_skills[int(idx)].append(int(raw))
    result["interactions"]["merged_raw_skill_ids"] = [{"skill_idx":k,"skill_name":skills[str(k)],"raw_skill_ids":sorted(v)} for k,v in sorted(inverse_skills.items()) if len(v)>1]
    own_q = np.loadtxt(ROOT / "Data_Fin_New/XES3G5M-sub-small/forgetting_variants_rec50/drop_exfr0p00/er_graph/Q.txt", delimiter=",")
    concept_index_name = {int(c["concept_index"]):c["name"] for c in concepts}
    item_matches = 0; qmatched = 0; examples = []
    for e in exercises:
        original = int(e["original_question_id"])
        idxs = external_original_item.get(original,set())
        if idxs:
            item_matches += 1
            external_names = {skills[str(k)] for idx in idxs for k in actual_q[idx]}
            our_item_names = {concept_index_name[int(i)] for i in np.flatnonzero(own_q[int(e["exercise_index"])])}
            qmatched += int(external_names == our_item_names)
            if len(examples)<3:
                examples.append({"our_entity":e["entity_id"],"original_question_id":original,
                                 "external_item_idx": sorted(idxs),"our_KCs":sorted(our_item_names),"external_KCs":sorted(external_names)})
    result["our_subset_mapping"].update({"original_question_ids_found":item_matches,"exact_Q_name_agreements":qmatched,"item_examples":examples})
    result["folds"] = [{"folder":f.name,"files":[{"name":p.name,"bytes":p.stat().st_size} for p in sorted(f.iterdir()) if p.is_file()]} for f in sorted(SOURCE.glob("fold_*"))]
    (OUT / "audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    for k,v in result.items():
        if k not in {"files", "folds"}:
            print(k, json.dumps(v,ensure_ascii=False),flush=True)
    print('Saved',OUT/'audit.json')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding="utf-8")
    main()
