"""Duplicates, a diverse baseline without diffusion, and calibration on the saved confirmation repairs (CPU).

Usage (from the repository root):
    python scripts/proteins_diverse_baseline.py --input DIR [--config configs/hypstab/proteins_collection.toml]
DIR = the confirmation folder (scripts/proteins_confirm.py --run, or its unzipped zip). The run's own saved config
gives the confirmation / selection values; [diverse_baseline] comes from --config if the run predates it (stated in
the output). Writes DIR/diverse_baseline_summary.json and DIR/diverse_baseline_report.txt.
Definitions: hypstab/collection/diverse_baseline.py. Students 2026-12-03, fixed before the analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import confirmation as cf  # noqa: E402
from hypstab.collection import diverse_baseline as db  # noqa: E402
from scripts.proteins_confirm import load_saved_config  # noqa: E402

METRICS = ("return_rate", "frequency_auc", "excess_similarity", "distinct")


def group_summary(measures: dict, data, graphs, group, names) -> dict:
    per_graph = {m: db.graph_means(data, measures[m], graphs) for m in METRICS}
    out = {}
    for i, name in enumerate(["all"] + names):
        mask = np.ones(len(graphs), bool) if i == 0 else group == i - 1
        out[name] = {m: float(per_graph[m][mask].mean()) for m in METRICS}
    return out


def duplicates_summary(measures: dict, data, graphs, group, names) -> dict:
    k = data.reconstructions
    g_of = np.searchsorted(graphs, data.graph_index)
    out = {}
    for i, name in enumerate(["all"] + names):
        mask = np.ones(len(data), bool) if i == 0 else group[g_of] == i - 1
        out[name] = {
            "damaged_graphs": int(mask.sum()),
            "mean_distinct": float(measures["distinct"][mask].mean()),
            "mean_expected_distinct_random": float(measures["expected_distinct_random"][mask].mean()),
            "share_all_distinct": float(np.mean(measures["distinct"][mask] == k)),
            "share_fewer_possible_than_K": float(np.mean(measures["log_possible_repairs"][mask] < np.log(k))),
            "median_candidates": float(np.median(measures["candidates"][mask])),
            "median_removed": float(np.median(measures["removed"][mask])),
        }
    return out


def run(directory: Path, current: str | None = None) -> dict:
    config, filled = load_saved_config(directory, current)
    conf, base = config.confirmation, config.diverse_baseline
    data = {}
    for name in conf.settings:
        paths = [directory / "repairs" / f"{name}__series{s}.npz" for s in conf.series_ids]
        data[name] = cf.load_repairs(paths)
    data = cf.align(data)
    ref = data[conf.reference]
    graphs = np.unique(ref.graph_index)
    node_of_graph = np.array([ref.node_count[ref.graph_index == g][0] for g in graphs])
    group, names, group_info = cf.size_groups(node_of_graph)

    # (1) duplicates, all validation graphs, every method
    measures = {name: db.damaged_measures(d) for name, d in data.items()}
    duplicates = {name: duplicates_summary(m, data[name], graphs, group, names) for name, m in measures.items()}

    # (2) tune on one part, compare on the other
    tuning, evaluation = db.split_graphs(graphs, base.tuning_graphs, base.split_seed)
    targets = {}
    for net in conf.networks:
        sub = db.subset_graphs(data[net], tuning)
        ex = db.damaged_measures(sub)["excess_similarity"]
        targets[net] = float(db.graph_means(sub, ex, tuning).mean())
    tuned = db.tune_temperature(db.subset_graphs(ref, tuning), base.temperatures, base.noise_seed, targets)

    eval_data = {name: db.subset_graphs(d, evaluation) for name, d in data.items()}
    for net in conf.networks:
        t = tuned["chosen"][net]["temperature"]
        eval_data[f"baseline_for:{net}"] = db.make_baseline(eval_data[conf.reference], t, base.noise_seed)
    eval_ref = eval_data[conf.reference]
    eval_group = group[np.searchsorted(graphs, evaluation)]
    eval_measures = {name: db.damaged_measures(d) for name, d in eval_data.items()}
    multiplicities = cf.bootstrap_multiplicities(len(evaluation), conf.bootstrap, conf.bootstrap_seed)
    comparisons = {}
    for net in conf.networks:
        b = f"baseline_for:{net}"
        per_graph = {f"{m}:{who}": db.graph_means(eval_ref, eval_measures[who][m], evaluation)
                     for m in METRICS for who in (net, b)}
        within = cf.within_graph_auc(eval_ref, eval_ref.mean_score,
                                     {"net": eval_data[net].count.astype(float),
                                      "base": eval_data[b].count.astype(float),
                                      "reference_score": eval_ref.mean_score}, conf.strata)
        contrasts = {m: (f"{m}:{b}", f"{m}:{net}") for m in METRICS}
        stats = cf.within_statistics({"per_graph": per_graph}, multiplicities, contrasts, conf.confidence)
        # stratified ranking: only graphs with a usable stratum (its own NaN pattern), same resamples
        strat = cf.within_statistics({"per_graph": {f"stratified_auc:{net}": within["per_graph"]["net"],
                                                    f"stratified_auc:{b}": within["per_graph"]["base"]}},
                                     multiplicities, {"stratified_auc": (f"stratified_auc:{b}",
                                                                         f"stratified_auc:{net}")}, conf.confidence)
        comparisons[net] = {"temperature": tuned["chosen"][net]["temperature"],
                            "baseline_minus_network": {**stats["contrasts"], **strat["contrasts"]},
                            "means": {**stats["auc"], **strat["auc"]},
                            "stratified_graphs": int((~np.isnan(within["per_graph"]["net"])).sum())}

    realism = {name: cf.setting_measures(d, config.selection.realism_repairs_per_graph)
               for name, d in eval_data.items()}
    by_size = {name: group_summary(eval_measures[name], d, evaluation, eval_group, names)
               for name, d in eval_data.items()}
    calibration = {name: db.calibration_table(d, base.calibration_bins) for name, d in eval_data.items()}
    summary = {"filled_from_current_config": filled, "size_groups": group_info,
               "split": {"tuning": tuning.tolist(), "evaluation": evaluation.tolist()},
               "duplicates_all_validation": duplicates, "tuning": tuned, "comparisons": comparisons,
               "evaluation_measures": realism, "evaluation_by_size": by_size, "calibration": calibration}
    (directory / "diverse_baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = report(summary)
    (directory / "diverse_baseline_report.txt").write_text(text, encoding="utf-8")
    print(text)
    return summary


def report(s: dict) -> str:
    lines = ["DIVERSE BASELINE / DUPLICATES / CALIBRATION (fixed in advance)", ""]
    lines.append(f"tuning graphs {len(s['split']['tuning'])}, evaluation graphs {len(s['split']['evaluation'])}; "
                 f"config sections filled from the current file: {s['filled_from_current_config']}")
    lines += ["", "== duplicates (all validation damaged graphs): mean distinct of K | random expectation | share all "
              "distinct | share with fewer possible repairs than K"]
    for name, groups in s["duplicates_all_validation"].items():
        for g, v in groups.items():
            lines.append(f"  {name} [{g}]: {v['mean_distinct']:.1f} | {v['mean_expected_distinct_random']:.1f} | "
                         f"{v['share_all_distinct']:.2f} | {v['share_fewer_possible_than_K']:.2f} "
                         f"(n {v['damaged_graphs']}, median C {v['median_candidates']:g}, m {v['median_removed']:g})")
    t = s["tuning"]
    lines += ["", "== tuning: temperature -> mean excess similarity (tuning graphs)",
              "  " + ", ".join(f"{a:g}: {b:.3f}" for a, b in zip(t["temperatures"], t["excess_similarity"]))]
    for net, c in t["chosen"].items():
        lines.append(f"  {net}: target {c['target']:.3f} -> temperature {c['temperature']:g} "
                     f"(baseline {c['excess_similarity']:.3f}; target inside grid {c['target_inside_grid']})")
    lines += ["", "== comparison on evaluation graphs: baseline minus network (positive = baseline higher)"]
    for net, c in s["comparisons"].items():
        lines.append(f"  {net} (temperature {c['temperature']:g}; stratified graphs {c['stratified_graphs']})")
        for m, v in c["baseline_minus_network"].items():
            lines.append(f"    {m}: {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
        lines.append("    means: " + ", ".join(f"{k} {v:.4f}" for k, v in c["means"].items()))
    lines += ["", "== evaluation graphs: return rate, excess similarity, MMD (first repair per damaged graph)"]
    for name, m in s["evaluation_measures"].items():
        lines.append(f"  {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()))
    lines += ["", "== evaluation graphs by size group"]
    for name, groups in s["evaluation_by_size"].items():
        for g, v in groups.items():
            lines.append(f"  {name} [{g}]: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()))
    lines += ["", "== calibration on evaluation graphs: bin | pairs | mean count/K | share original"]
    for name, rows in s["calibration"].items():
        lines.append(f"  {name}: " + "; ".join(
            f"{r['bin']}: {r['pairs']}, " + ("-" if r["pairs"] == 0 else
                                             f"{r['mean_count_share']:.2f} -> {r['share_original']:.2f}")
            for r in rows))
    lines += ["", f"size groups: {json.dumps(s['size_groups'])}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="confirmation folder")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    args = parser.parse_args(argv)
    return run(Path(args.input), args.config)


if __name__ == "__main__":
    main()
