"""Descriptive path support and fixed-checkpoint sensitivity, never model selection."""
import numpy as np
import torch

from . import PATH_NAMES
from .graph import PATHS, compile_hops, path_support


def support_summary(graph, kinds, student_ids):
    hops = compile_hops(graph, torch.float64)
    result = {}
    for name, ids in (("student", torch.as_tensor(student_ids, device=kinds.device, dtype=torch.long)),
                      ("exercise", torch.where(kinds == 1)[0])):
        values = {}
        for path_name, selectors in zip(PATH_NAMES, PATHS[name]):
            _, counts = path_support(hops, selectors)
            a = counts[ids].detach().cpu().numpy()
            values[path_name] = {"receivers": len(a), "supported": int((a > 0).sum()),
                "instances": int(a.sum()), "quantiles": np.quantile(a, [0, .5, .9, 1]).tolist() if len(a) else []}
        result[name] = values
    return result


def weight_summary(weights, valid, uids, state, factory):
    if weights.shape[1] == 0:
        return {"applicable": False, "reason": "MP0 mixes relation families, without path weights"}
    out = {"applicable": True, "path_order": list(PATH_NAMES), "users": len(uids),
           "mean_weights": weights.mean(0).tolist(), "support_users": valid.sum(0).tolist(),
           "mean_entropy": float(-(weights * np.log(np.maximum(weights, 1e-30))).sum(1).mean()),
           "groups": {}}
    features = {"mastery_mean": state.mastery.mean(1), "forgetting_mean": state.forget.mean(1)}
    history = np.zeros(len(state.mastery))
    for uid in factory.train | factory.test:
        history[uid] = len(factory.history[uid])
    features["deduplicated_history_outcome_edges"] = history
    for name, values in features.items():
        cuts = np.quantile(values[state.train], [1/3, 2/3])
        groups = np.searchsorted(cuts, values[uids], side="right")
        out["groups"][name] = {"training_cuts": cuts.tolist(), "rows": [
            {"group": label, "users": int((groups == i).sum()),
             "mean_weights": weights[groups == i].mean(0).tolist() if (groups == i).any() else None}
            for i, label in enumerate(("low", "middle", "high"))]}
    return out


def full_test_support_summary(support):
    if not bool(support['applicable']):
        return {'applicable':False,'reason':'MP0 has no path encoder; same-graph path support is audited by MP1/MP2'}
    students = support['student_instance_counts']
    exercises = support['exercise_instance_counts']
    nitems = exercises.shape[1]
    result = {'applicable':True,'users':len(students),'candidate_exercises':nitems,
              'path_order':list(PATH_NAMES),'scope':'All independent B queries; instance sums repeat the shared training base',
              'student_valid_path_count_histogram':np.bincount((students>0).sum(1),minlength=5).tolist(),
              'candidate_valid_path_count_histogram':np.bincount((exercises>0).sum(2).ravel(),minlength=5).tolist(),
              'paths':{}}
    for p,name in enumerate(PATH_NAMES):
        s,e=students[:,p],exercises[:,:,p]
        result['paths'][name]={'supported_students':int((s>0).sum()),'student_instances':int(s.sum()),
            'student_instance_quantiles':np.quantile(s,[0,.5,.9,1]).tolist(),
            'candidate_coverage_mean':float((e>0).mean()),
            'candidate_coverage_per_query_quantiles':np.quantile((e>0).mean(1),[0,.5,.9,1]).tolist(),
            'candidate_instances_across_queries':int(e.sum()),
            'candidate_instance_quantiles':np.quantile(e,[0,.5,.9,1]).tolist()}
    return result


def gradient_summary(model):
    groups = {"semantic_and_decoder": [], "compgcn": [], "student_gate": []}
    for name, p in model.named_parameters():
        group = "student_gate" if name.startswith("layer.gate.") else "compgcn" if name.startswith("layer.common.") else "semantic_and_decoder"
        if p.grad is not None:
            groups[group].append((float(p.grad.detach().double().square().sum()), bool(torch.isfinite(p.grad).all()),
                                  p.numel(), int(torch.count_nonzero(p.grad))))
    return {name: {"norm": float(sum(v for v, _, _, _ in rows) ** .5),
                   "finite": all(ok for _, ok, _, _ in rows), "parameters_with_gradient": len(rows),
                   "elements_with_gradient": sum(size for _, _, size, _ in rows),
                   "nonzero_gradient_elements": sum(count for _, _, _, count in rows)} for name, rows in groups.items()}
