"""Cora ego collection: helpers of the validation selection stage (protocol = configs/hypstab/cora_ego.toml
[selection], fixed 2026-12-09 23:02 before any denoiser existed).

Per damaged graph: candidates = every non-visible pair (removed edges + true non-edges), m = removed edges.
- STOCHASTIC methods (diffusion, its noise-only twin, encoder + randomness, random repair) make K real repairs; the
  m pairs of a repair are its m highest scores, TIES broken by a random order drawn per repair from a recorded seed
  (never node order; the same tie order for every method on the same damaged graph). Measures: frequency AUC (count
  of each candidate over the K repairs, removed vs true non-edges, ties one half), return rate (mean over repairs),
  distinct repairs, Jaccard diversity, excess similarity, possible repairs C(C, m) when <= cap.
- DETERMINISTIC methods (encoder without diffusion, clamp, rules) have one score per candidate: score AUC and the
  EXPECTED return rate under uniform random tie-breaking (exact, cora_ego.expected_return).
"""

from __future__ import annotations

import math

import numpy as np

from hypstab.collection.cora_ego import expected_return
from hypstab.collection.diverse_baseline import jaccard_diversity
from hypstab.collection.measures import excess_similarity, random_jaccard
from hypstab.metrics import roc_auc

TIE_STREAM = 41
GUMBEL_STREAM = 42


def tie_orders(seed: int, graph: int, series: int, repairs: int, candidates: int) -> np.ndarray:
    """(K, P) random ranks used ONLY to break ties; the same for every method on the same damaged graph."""
    rng = np.random.default_rng([seed, TIE_STREAM, graph, series])
    return np.stack([rng.permutation(candidates) for _ in range(repairs)])


def gumbel_noise(seed: int, graph: int, series: int, repairs: int, candidates: int) -> np.ndarray:
    """(K, P) Gumbel noise of the encoder + randomness baseline; the same for every temperature (paired)."""
    return np.random.default_rng([seed, GUMBEL_STREAM, graph, series]).gumbel(size=(repairs, candidates))


def top_m(scores: np.ndarray, keys: np.ndarray, m: int, ties: np.ndarray) -> np.ndarray:
    """(K, m) keys of the m highest scores of each row; ties -> the row's random rank (never the key order)."""
    out = np.empty((scores.shape[0], m), dtype=np.int64)
    for row in range(scores.shape[0]):
        order = np.lexsort((ties[row], -scores[row]))
        out[row] = keys[order[:m]]
    return out


def possible_repairs(candidates: int, m: int, cap: int) -> int | None:
    """C(candidates, m) when it is <= cap, else None ("more than cap")."""
    value = math.comb(candidates, m)
    return value if value <= cap else None


def stochastic_measures(added: np.ndarray, keys: np.ndarray, is_removed: np.ndarray, cap: int) -> dict:
    k, m = added.shape
    c = len(keys)
    counts = np.zeros(c)
    np.add.at(counts, np.searchsorted(keys, added.ravel()), 1)
    removed_keys = keys[is_removed]
    hits = np.isin(added, removed_keys)
    diversity = jaccard_diversity(added, keys)
    base = random_jaccard(c, m)
    return {"within_auc": roc_auc(counts[is_removed], counts[~is_removed]) if (~is_removed).any() else float("nan"),
            "return_rate": float(hits.mean()),
            "distinct": len({tuple(sorted(r.tolist())) for r in added}),
            "diversity": diversity,
            "excess_similarity": excess_similarity(diversity, c, m) if base < 1.0 else float("nan"),
            "possible": possible_repairs(c, m, cap)}


def deterministic_measures(scores: np.ndarray, is_removed: np.ndarray) -> dict:
    m = int(is_removed.sum())
    return {"within_auc": roc_auc(scores[is_removed], scores[~is_removed]) if (~is_removed).any() else float("nan"),
            "return_rate": expected_return(scores, is_removed, m) / m}


def choose_setting(means: dict[str, dict], threshold: float) -> dict:
    """The pre-set rule: among DIFFUSION settings with mean excess similarity <= threshold, the highest mean
    within-graph frequency AUC. Returns the choice and the list of settings that failed the threshold."""
    eligible = {name: v for name, v in means.items() if name.startswith("diffusion_")
                and np.isfinite(v["excess_similarity"]) and v["excess_similarity"] <= threshold}
    failed = sorted(name for name in means if name.startswith("diffusion_") and name not in eligible)
    if not eligible:
        return {"chosen": None, "failed_threshold": failed}
    chosen = max(eligible, key=lambda name: (eligible[name]["within_auc"], name))
    return {"chosen": chosen, "failed_threshold": failed}


def match_temperature(excess_by_temperature: dict[float, float], target: float) -> dict:
    """Label-free choice: the temperature whose mean excess similarity is closest to the target; its neighbours
    in the grid are reported for sensitivity."""
    grid = sorted(excess_by_temperature)
    best = min(grid, key=lambda t: (abs(excess_by_temperature[t] - target), t))
    i = grid.index(best)
    return {"temperature": best, "neighbours": [grid[j] for j in (i - 1, i + 1) if 0 <= j < len(grid)],
            "excess_by_temperature": {str(t): excess_by_temperature[t] for t in grid}, "target": target}


def bootstrap_graphs(values: dict[str, dict[int, list[float]]], compare: list[tuple[str, str]], samples: int,
                     seed: int) -> dict:
    """values[method][graph] = per-damaged-graph values (the series of a graph stay together). Graph-level bootstrap
    of the mean of per-graph means; paired differences for `compare`. NaN values are dropped (counted)."""
    methods = list(values)
    graphs = sorted(next(iter(values.values())))

    def graph_means(method):
        out = {}
        for g in graphs:
            v = [x for x in values[method][g] if np.isfinite(x)]
            out[g] = float(np.mean(v)) if v else float("nan")
        return out

    per_graph = {m: graph_means(m) for m in methods}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(graphs), size=(samples, len(graphs)))

    def stat(method, picks):
        vals = [per_graph[method][graphs[i]] for i in picks]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def interval(xs):
        xs = np.asarray(xs)
        xs = xs[np.isfinite(xs)]
        return [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))] if len(xs) else [None, None]

    full = list(range(len(graphs)))
    out = {"graphs": len(graphs), "samples": samples, "mean": {}, "difference": {},
           "dropped": {m: int(sum(not np.isfinite(x) for g in graphs for x in values[m][g])) for m in methods}}
    for method in methods:
        out["mean"][method] = {"value": stat(method, full), "ci95": interval([stat(method, d) for d in draws])}
    for a, b in compare:
        if a in values and b in values:
            out["difference"][f"{a} - {b}"] = {
                "value": stat(a, full) - stat(b, full),
                "ci95": interval([stat(a, d) - stat(b, d) for d in draws])}
    return out
