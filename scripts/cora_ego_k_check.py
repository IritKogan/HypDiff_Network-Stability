"""Cora ego collection: DIAGNOSTIC check of the number of communities k without a denoiser (VALIDATION only, CPU).

Usage (from the repository root):
    python scripts/cora_ego_k_check.py --split <cora_ego_split run>/ego_split.npz --encoder <sweep>/variants/
        lap_centre_pe4_r0/encoder.pt [--config configs/hypstab/cora_ego.toml] [--run-dir DIR] [--set k=v ...]

For every validation ego network: [k_check] series damage series at damage_fraction (attack), all from the graph's
own edges; candidates = every NON-visible pair (removed edges + true non-edges), m = removed edges. Methods, all on the
same damaged graphs and the same candidates / m:
  no_diffusion            Fermi-Dirac logits of the encoder's points (features from the visible edges);
  clamp_<k candidate>     the same points' latent (K-means with k communities, standardised tangent coordinates)
                          clipped to [-1, 1] and decoded (= repair.py "clamp_only");
  rules                   common_neighbours, adamic_adar, centre, centre_disconnected, degree_sum (visible edges);
  random                  uniform random repair (expected return rate m / C, AUC 0.5 by definition).
Per damaged graph: within-graph AUC (removed vs true non-edges; ties count one half; undefined if no true non-edge
is left), expected return rate at m (ties broken uniformly at random, exact), damage diagnostics (components,
isolated nodes) and per k candidate the community diagnostics (k, distinct encoder points, used / empty communities,
degenerate latent). Summary: means, pooled AUC, graph-level bootstrap (all series of a graph together, the same
resamples for every method) with paired differences to degree_sum and to no_diffusion.
The test ego networks are dropped on loading (never read). Saves rows.csv, diagnostics.csv, summary.json,
config.toml, run_info.json, split_check.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.cora_ego import (  # noqa: E402
    RULE_NAMES, community_diagnostics, cora_ego_config_from_dict, damage_diagnostics, expected_return, k_candidates,
    to_collection_graphs)
from hypstab.collection.data import node_features  # noqa: E402
from hypstab.collection.diffusion import community_count, graph_latent  # noqa: E402
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.collection.repair import (  # noqa: E402
    _to_ball, candidate_pairs, damage_series_for_graph, fermi_dirac_scores, split_damage)
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.metrics import roc_auc  # noqa: E402
from hypstab.runinfo import start_run  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402
from scripts.cora_ego_encoder_sweep import load_checked_split  # noqa: E402


def load_encoder(path: Path, config, device):
    feature_dim = node_features(np.array([[0, 1]]), 2, config.features.mode, config.features.pe_dim,
                                centre=0).shape[1]
    model = build_autoencoder(feature_dim, config)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def score_damaged_graph(model, graph, visible, removed, config, device, candidates_k) -> tuple[dict, list[dict]]:
    """Scores of every method on one damaged graph + per-k community diagnostics."""
    n = graph.node_count
    cand = candidate_pairs(visible, n)
    embeddings = encode_graphs(model, [graph], [visible], config, device)[0]
    scores = {"no_diffusion": fermi_dirac_scores(embeddings.unsqueeze(0), cand, config)[0]}
    diagnostics = []
    for name, rule, value in candidates_k:
        k = community_count(n, rule, value)
        latent = graph_latent(embeddings, graph.index, k, config)
        points = _to_ball(latent.x0.clamp(-1.0, 1.0), latent, config).unsqueeze(0)
        scores[f"clamp_{name}"] = fermi_dirac_scores(points, cand, config)[0]
        diagnostics.append({"candidate": name, **community_diagnostics(embeddings, latent, k)})
    scores.update(rule_scores_for(graph, visible, cand))
    is_removed = np.isin(cand[:, 0] * n + cand[:, 1], pair_keys(removed, n))
    return {"candidates": cand, "is_removed": is_removed, "scores": scores}, diagnostics


def rule_scores_for(graph, visible, cand):
    from hypstab.collection.cora_ego import rule_scores

    return rule_scores(visible, graph.node_count, graph.centre, cand)


def measure(scores: np.ndarray, is_removed: np.ndarray) -> dict[str, float]:
    m = int(is_removed.sum())
    auc = roc_auc(scores[is_removed], scores[~is_removed]) if (~is_removed).any() and m else float("nan")
    return {"within_auc": float(auc), "return_rate": expected_return(scores, is_removed, m) / m}


def bootstrap(rows: list[dict], methods: list[str], graphs: list[int], samples: int, seed: int,
              compare_to: tuple[str, ...]) -> dict:
    """Graph-level bootstrap of the mean within-graph AUC and mean return rate (all series of a graph together)."""
    rng = np.random.default_rng(seed)
    table = {(r["graph"], r["series"], r["method"]): r for r in rows}
    series = sorted({r["series"] for r in rows})

    def means(picked):
        out = {}
        for method in methods:
            for key in ("within_auc", "return_rate"):
                values = [table[(g, s, method)][key] for g in picked for s in series]
                values = [v for v in values if np.isfinite(v)]
                out[(method, key)] = float(np.mean(values))
        return out

    point = means(graphs)
    draws = [means(rng.choice(graphs, size=len(graphs), replace=True)) for _ in range(samples)]

    def ci(values):
        lo, hi = np.quantile(values, [0.025, 0.975])
        return [float(lo), float(hi)]

    result = {"samples": samples, "graphs": len(graphs), "series": len(series), "mean": {}, "difference": {}}
    for method in methods:
        result["mean"][method] = {key: {"value": point[(method, key)], "ci95": ci([d[(method, key)] for d in draws])}
                                  for key in ("within_auc", "return_rate")}
        for other in compare_to:
            if other == method:
                continue
            result["difference"][f"{method} - {other}"] = {
                key: {"value": point[(method, key)] - point[(other, key)],
                      "ci95": ci([d[(method, key)] - d[(other, key)] for d in draws])}
                for key in ("within_auc", "return_rate")}
    return result


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        config = cora_ego_config_from_dict(apply_overrides(tomllib.load(handle), args.overrides))
    run_dir, device = start_run(config, args.run_dir)
    _, validation_ego, check = load_checked_split(Path(args.split), config)
    check["encoder_file"] = str(args.encoder)
    check["encoder_sha256"] = hashlib.sha256(Path(args.encoder).read_bytes()).hexdigest()
    (run_dir / "split_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    graphs = to_collection_graphs(validation_ego)
    model = load_encoder(Path(args.encoder), config, device)
    kc = config.k_check
    candidates_k = k_candidates(config.community)

    rows, diag_rows = [], []
    pooled: dict[str, tuple[list, list]] = {}
    for graph in graphs:
        series_list = damage_series_for_graph(graph, [kc.damage_fraction], [kc.attack], kc.series,
                                              kc.perturbation_seed)[kc.attack]
        for s, series in enumerate(series_list):
            visible, removed = split_damage(graph, series, 0)
            scored, diagnostics = score_damaged_graph(model, graph, visible, removed, config, device, candidates_k)
            base = {"graph": graph.index, "series": s, "nodes": graph.node_count, "edges": len(graph.edges),
                    "removed": len(removed), "candidates": len(scored["candidates"]),
                    **damage_diagnostics(visible, graph.node_count)}
            for method, sc in scored["scores"].items():
                rows.append({**base, "method": method, **measure(sc, scored["is_removed"])})
                pooled.setdefault(method, ([], []))
                pooled[method][0].append(sc[scored["is_removed"]])
                pooled[method][1].append(sc[~scored["is_removed"]])
            m, c = len(removed), len(scored["candidates"])
            rows.append({**base, "method": "random", "within_auc": 0.5 if c > m else float("nan"),
                         "return_rate": m / c})
            for d in diagnostics:
                diag_rows.append({**base, **d})

    for name, data in (("rows.csv", rows), ("diagnostics.csv", diag_rows)):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    methods = list(dict.fromkeys(r["method"] for r in rows))
    graph_ids = sorted({r["graph"] for r in rows})
    summary = {"k_candidates": [list(c) for c in candidates_k],
               "k_distribution": {name: dict(sorted(
                   {int(k): int(v) for k, v in zip(*np.unique([community_count(g.node_count, rule, value)
                                                                for g in graphs], return_counts=True))}.items()))
                   for name, rule, value in candidates_k},
               "damage": {key: float(np.mean([r[key] for r in rows if r["method"] == "no_diffusion"]))
                          for key in ("components", "isolated_nodes", "largest_component")},
               "damaged_graphs_split": int(sum(r["components"] > 1 for r in rows if r["method"] == "no_diffusion")),
               "damaged_graphs": int(sum(r["method"] == "no_diffusion" for r in rows)),
               "auc_undefined": int(sum(not np.isfinite(r["within_auc"]) for r in rows if r["method"] == "no_diffusion")),
               "community_diagnostics": {
                   name: {key: int(sum(d[key] > 0 for d in diag_rows if d["candidate"] == name))
                          for key in ("empty_communities", "k_above_distinct_points", "degenerate")}
                   for name, _, _ in candidates_k},
               "pooled_auc": {method: roc_auc(np.concatenate(pos), np.concatenate(neg))
                              for method, (pos, neg) in pooled.items()}}
    summary["bootstrap"] = bootstrap(rows, methods, graph_ids, kc.bootstrap_samples, kc.bootstrap_seed,
                                     ("degree_sum", "no_diffusion"))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "bootstrap"}, indent=2))
    return summary


if __name__ == "__main__":
    main()
