"""Paper tables for the controlled full model and the archived comparisons."""
import argparse
from dataclasses import asdict
from html import escape
from itertools import chain
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from debias.context import load_context
from debias.io import DATASETS, ROOT, TOP_NS, digest, read_json, write_json
from maed.io import write_csv
from maed_full import ARMS, CALIBRATION_REFERENCE, DEFAULT_RUN, E0_CONFIG, QUALITY_BUDGETS
from maed_full.evaluation import ARCHIVE, BASELINES, archived_baselines, measure
from maed_full.experiment import arm_folder, calibration_key, dataset_lock, run_root, verify_outputs
from scripts.report_metapath import METRICS, highlighted


PRIMARY = ("Ada", "KG4Ex-NOV-Set", "JSD_need", "DED")
ALL_METRICS = {key: (label, higher, meaning) for key, label, higher, meaning in METRICS}
ALL_METRICS.update({
    "JSD_need": ("个人需求 JSD", False, "逐学生计算推荐知识点分布与其规则需求的偏离，再对学生取平均。"),
    "KC_JSD_population": ("群体知识点 JSD", False, "先汇总测试学生的知识点推荐份额，再与规则分布比较。"),
    "KC_TV_population": ("群体知识点 TV", False, "汇总后的模型与规则知识点份额之总变差距离。"),
})
CONTRASTS = ("A0", "A3", "A4", "A5")


def ablations(root, ctx):
    models, common, schedules, bases, graphs, contracts, markers = {}, [], [], [], [], {}, {}
    for arm in ARMS:
        folder = arm_folder(root, ctx.name, arm)
        contract = read_json(folder / "run_config.json")
        if (contract["dataset"] != ctx.name or contract["arm"] != arm
            or contract["settings"] != asdict(ARMS[arm]) or contract["common"]["config"] != E0_CONFIG):
            raise ValueError(f"Incorrect arm identity or training settings: {folder}")
        marker = verify_outputs(folder, contract)
        if not marker:
            raise ValueError(f"Incomplete experiment: {folder}")
        if not np.array_equal(np.load(folder / "uids.npy", allow_pickle=False), ctx.test):
            raise ValueError(f"Score row order differs: {folder}")
        metric = read_json(folder / "metrics.json")
        if metric["context_hash"] != ctx.fingerprint or contract["common"]["context_hash"] != ctx.fingerprint:
            raise ValueError(f"Evaluation data changed: {folder}")
        models[arm] = metric
        common.append(contract["common"])
        schedules.append(tuple(read_json(folder / "epochs" / f"{e:03d}.json")["schedule_sha256"]
                               for e in range(1, marker["epochs"] + 1)))
        initial = read_json(folder / "initialization.json")
        bases.append(initial["base_sha256"])
        if ARMS[arm].graph:
            graphs.append(initial)
        contracts[arm] = contract
        markers[arm] = marker
    if (not all(c == common[0] for c in common) or len(set(schedules)) != 1 or len(set(bases)) != 1
        or not all(g == graphs[0] for g in graphs) or contracts["A2"]["calibration"] != contracts["A4"]["calibration"]
        or any(c["scale"] != contracts["A0"]["scale"] for c in contracts.values())):
        raise ValueError(f"Controlled comparison inputs differ for {ctx.name}")
    for arm, contract in contracts.items():
        reference = CALIBRATION_REFERENCE.get(arm)
        calibration = contract["calibration"]
        if reference is None:
            if calibration is not None:
                raise ValueError(f"Unexpected calibration for {ctx.name}/{arm}")
        elif (not calibration
              or calibration["key"] != calibration_key(reference, contracts[reference], markers[reference], ctx.train)
              or calibration["sha256"] != digest(calibration["calibration"])):
            raise ValueError(f"Calibration provenance differs for {ctx.name}/{arm}")
    return models


def metric_table(models, key):
    label, higher, meaning = ALL_METRICS[key]
    names = [m for m in models if m != "Rule"]
    lines = [f"<section><h2>{escape(label)} {'↑' if higher else '↓'}</h2><p>{escape(meaning)}</p>",
             "<table><thead><tr><th>N</th>" + "".join(f"<th>{escape(m)}</th>" for m in models)
             + "</tr></thead><tbody>"]
    for n in TOP_NS:
        values = [models[m]["top_n"][str(n)][key] for m in names]
        # Coverage and diversity are descriptive, so the appendix avoids declaring winners.
        cells = highlighted(values, higher) if key in PRIMARY else [f"{v:.4f}" for v in values]
        if "Rule" in models:
            cells.append(f'{models["Rule"]["top_n"][str(n)][key]:.4f}')
        lines.append(f"<tr><th>{n}</th>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return "".join(lines) + "</tbody></table></section>"


def render(path, dataset, label, models, appendix=False):
    content = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(dataset)} {label}</title>",
        """<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#203249;margin:30px auto;max-width:1260px;padding:0 20px}
table{width:100%;border-collapse:collapse;border-block:1px solid #30485f;margin:14px 0}td,th{text-align:right;padding:7px 10px}
thead{border-bottom:1px solid #30485f}tbody tr:nth-child(even){background:#f5f7fa}main{overflow-x:auto}section{margin:30px 0}@media print{@page{size:A4 landscape}section{break-inside:avoid}}</style>""",
        f"<main><h1>{escape(dataset)} · {label}</h1><p>seed 2024，Top-5～50。主指标最优加粗，次优加下划线，按显示精度处理并列。</p>",
        "<p>A0 原始 E0，A2 完整模型，A3 移除图表示，A4 移除 Q，A5 移除 D/E。</p>",
    ]
    if "Rule" in models:
        content.append("<p>Rule 直接按原教育距离排序，其需求 JSD 和 DED 按定义为 0。Rule 单独列示，排除在最优标记之外。</p>")
    content.extend(metric_table(models, key) for key in PRIMARY)
    if appendix:
        content.append("<details><summary>补充指标</summary>")
        content.extend(metric_table(models, key) for key in ALL_METRICS if key not in PRIMARY)
        content.append("</details>")
        content.append("<section><h2>完整模型相对各组的变化</h2><p>差值为 A2 减去对应组。质量预算以 A0 为参照，Ada 允许下降 0.01，NOV 允许下降 0.03。</p>"
                       "<table><thead><tr><th>N</th><th>对照组</th><th>ΔAda</th><th>ΔNOV</th><th>Δ需求 JSD</th>"
                       "<th>ΔDED</th><th>A2 对 A0 质量预算</th></tr></thead><tbody>")
        for row in comparisons(dataset, models):
            status = ("通过" if row["quality_budget_pass_vs_A0"] else "超预算") if row["reference"] == "A0" else "—"
            content.append(f'<tr><td>{row["N"]}</td><td>{row["reference"]}</td>' +
                           "".join(f'<td>{row["delta_" + key]:+.4f}</td>' for key in PRIMARY) +
                           f"<td>{status}</td></tr>")
        content.append("</tbody></table></section>")
        content.append("<section><h2>各组相对 A0 的逐 N 质量预算</h2><table><thead><tr>"
                       "<th>N</th><th>模型</th><th>ΔAda</th><th>ΔNOV</th><th>质量预算</th></tr></thead><tbody>")
        for row in quality_rows(dataset, models):
            status = "通过" if row["quality_budget_pass_vs_A0"] else "超预算"
            content.append(f'<tr><td>{row["N"]}</td><td>{row["model"]}</td><td>{row["delta_Ada"]:+.4f}</td>'
                           f'<td>{row["delta_KG4Ex-NOV-Set"]:+.4f}</td><td>{status}</td></tr>')
        content.append("</tbody></table></section>")
    path.write_text("\n".join(content + ["</main></html>"]), encoding="utf-8")


def quality_delta(row, baseline):
    deltas = {key: row[key] - baseline[key] for key in QUALITY_BUDGETS}
    return {**{f"delta_{key}": value for key, value in deltas.items()},
            "quality_budget_pass_vs_A0": all(value >= -QUALITY_BUDGETS[key] - 1e-12 for key, value in deltas.items())}


def quality_rows(dataset, models):
    for n in TOP_NS:
        base = models["A0"]["top_n"][str(n)]
        for arm in ARMS:
            yield {"dataset": dataset, "N": n, "model": arm,
                   **quality_delta(models[arm]["top_n"][str(n)], base)}


def comparisons(dataset, models):
    for n in TOP_NS:
        a2 = models["A2"]["top_n"][str(n)]
        a0 = models["A0"]["top_n"][str(n)]
        quality = quality_delta(a2, a0)["quality_budget_pass_vs_A0"]
        for arm in CONTRASTS:
            ref = models[arm]["top_n"][str(n)]
            yield {"dataset": dataset, "N": n, "reference": arm, "quality_budget_pass_vs_A0": quality,
                   **{f"delta_{key}": a2[key] - ref[key] for key in PRIMARY}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--reference-data-root", type=Path)
    parser.add_argument("--ablation-only", action="store_true")
    parser.add_argument("--check-archive", action="store_true", help="Verify all comparison inputs before training")
    args = parser.parse_args()
    root = run_root(args.run_id)
    paper = ROOT / "runs/论文格式文档统计" / args.run_id
    for dataset in dict.fromkeys(args.dataset):
        with dataset_lock(root, dataset):
            ctx = load_context(dataset)
            if args.check_archive:
                entries = list(archived_baselines(ctx, args.archive, args.reference_data_root))
                print(f"Verified comparison inputs: {dataset} ({len(entries)} models)", flush=True)
                continue
            folder = paper / dataset
            folder.mkdir(parents=True, exist_ok=True)
            arms = ablations(root, ctx)
            render(folder / "ablation.html", dataset, "消融实验", arms, appendix=True)
            write_csv(folder / "paired_deltas.csv", list(comparisons(dataset, arms)))
            write_csv(folder / "quality_budget.csv", list(quality_rows(dataset, arms)))
            baseline_sources = {}
            external = {}
            if not args.ablation_only:
                for name, scores, source in archived_baselines(ctx, args.archive, args.reference_data_root):
                    external[name] = measure(ctx, scores)
                    baseline_sources[name] = source
                external["Rule"] = measure(ctx, -ctx.distance[ctx.test])
                render(folder / "comparison.html", dataset, "对比实验", {"A2": arms["A2"], "A0": arms["A0"], **external})
                write_json(folder / "comparison_sources.json", baseline_sources)
            rows = [{"dataset": dataset, "model": model, "N": n, **{
                        key: result["top_n"][str(n)][key] for key in ALL_METRICS
                     }} for model, result in chain(arms.items(), external.items()) for n in TOP_NS]
            write_csv(folder / ("ablation_metrics.csv" if args.ablation_only else "all_metrics.csv"), rows)
    if not args.check_archive:
        print(f"Paper tables: {paper}", flush=True)


if __name__ == "__main__":
    main()
