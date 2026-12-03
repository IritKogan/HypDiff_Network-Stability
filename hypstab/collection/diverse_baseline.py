"""Duplicates, a diverse baseline without diffusion, and calibration (students 2026-12-03; [diverse_baseline]).

All from the SAVED confirmation repairs (hypstab/collection/confirmation.py), CPU only.
- Duplicates: per damaged graph, C candidates and m added edges -> C choose m possible repairs; the expected number of
  distinct repairs among K independent uniform random repairs, N (1 - (1 - 1/N)^K) with N = C choose m (exact); the
  observed number of distinct repairs (added sets compared as sets).
- Diverse baseline: repair k adds the m candidates with the highest  score + temperature * G_k  (G_k standard Gumbel
  noise, one draw per candidate and repair). Temperature 0 = the deterministic reference (ties broken by the noise);
  a large temperature = a uniformly random repair. Sampling the top m of score + Gumbel noise draws the m pairs
  without replacement with probabilities proportional to exp(score / temperature) (Gumbel-top-k; Kool et al. 2019).
  The noise depends only on (noise_seed, graph, series), so every temperature sees the same draws.
- Calibration: candidate pairs by count bin (repairs out of K); per bin the mean count / K (what the repairs "say")
  and the share of original (removed) edges (what is true).
"""

from __future__ import annotations

from math import lgamma, log

import numpy as np

from hypstab.collection.confirmation import SavedRepairs, _subset
from hypstab.collection.measures import excess_similarity
from hypstab.collection.noise_start import pair_counts
from hypstab.metrics import roc_auc


# --------------------------------------------------------------------------- duplicates


def log_possible_repairs(candidates: int, m: int) -> float:
    """log(C choose m)."""
    return lgamma(candidates + 1) - lgamma(m + 1) - lgamma(candidates - m + 1)


def expected_distinct_random(candidates: int, m: int, k: int) -> float:
    """E[number of distinct sets] among k independent uniform m-subsets of C candidates."""
    log_n = log_possible_repairs(candidates, m)
    if log_n > 700:
        return float(k)
    n = np.exp(log_n)
    return float(n * -np.expm1(k * np.log1p(-1.0 / n))) if n > 1 else 1.0


def distinct_repairs(added: np.ndarray) -> int:
    return len({tuple(sorted(row.tolist())) for row in added})


def jaccard_diversity(added: np.ndarray, candidate_keys: np.ndarray) -> float:
    """Mean pairwise Jaccard of the K added sets (same value as realism.added_jaccard_diversity; vectorised)."""
    k, m = added.shape
    if k < 2:
        return 1.0
    position = np.searchsorted(candidate_keys, added)
    onehot = np.zeros((k, len(candidate_keys)))
    np.put_along_axis(onehot, position, 1.0, axis=1)
    inter = onehot @ onehot.T
    union = 2 * m - inter
    upper = np.triu_indices(k, 1)
    return float(np.mean(inter[upper] / union[upper]))


# --------------------------------------------------------------------------- the baseline


def baseline_noise(noise_seed: int, graph_index: int, series: int, k: int, candidates: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, int(graph_index), int(series)]))
    return rng.gumbel(size=(k, candidates))


def gumbel_top_m(score: np.ndarray, candidate_keys: np.ndarray, m: int, temperature: float,
                 noise: np.ndarray) -> np.ndarray:
    """(K, m) keys: the m highest of score + temperature * noise per repair (ties: lower key first)."""
    perturbed = score[None, :] + temperature * noise
    out = np.empty((noise.shape[0], m), dtype=np.int64)
    for row, values in enumerate(perturbed):
        order = np.lexsort((candidate_keys, -values))
        out[row] = candidate_keys[order[:m]]
    return out


def make_baseline(reference: SavedRepairs, temperature: float, noise_seed: int,
                  uniform: bool = False) -> SavedRepairs:
    """The diverse baseline on the reference's damaged graphs (same candidates, labels, visible edges).
    ``uniform=True``: every candidate gets the same score, so each repair is a uniformly random m-subset."""
    k = reference.reconstructions
    counts, added = [], []
    for d in range(len(reference)):
        sl = reference.candidates(d)
        keys, score = reference.candidate_key[sl], reference.mean_score[sl]
        if uniform:
            score = np.zeros_like(score)
        noise = baseline_noise(noise_seed, reference.graph_index[d], reference.series[d], k, len(keys))
        rows = gumbel_top_m(score, keys, int(reference.removed_count[d]), temperature, noise)
        counts.append(pair_counts(rows, keys))
        added.append(rows.ravel())
    return SavedRepairs(k, reference.graph_index, reference.series, reference.node_count, reference.removed_count,
                        reference.noise_seed, reference.candidate_offsets, reference.candidate_key,
                        np.concatenate(counts), reference.mean_score, reference.removed,
                        np.concatenate([[0], np.cumsum([len(a) for a in added])]).astype(np.int64),
                        np.concatenate(added), reference.visible_offsets, reference.visible_key)


# --------------------------------------------------------------------------- per damaged graph


def damaged_measures(data: SavedRepairs) -> dict[str, np.ndarray]:
    """Per damaged graph: return rate, frequency AUC, excess similarity, distinct repairs, random expectations."""
    k = data.reconstructions
    out = {name: np.zeros(len(data)) for name in ("return_rate", "frequency_auc", "excess_similarity", "distinct",
                                                  "expected_distinct_random", "log_possible_repairs",
                                                  "candidates", "removed")}
    for d in range(len(data)):
        sl = data.candidates(d)
        keys, label, count = data.candidate_key[sl], data.removed[sl], data.count[sl]
        m, c = int(data.removed_count[d]), len(keys)
        added = data.added_sets(d)
        out["return_rate"][d] = count[label].sum() / (k * m)
        out["frequency_auc"][d] = roc_auc(count[label].astype(float), count[~label].astype(float))
        out["excess_similarity"][d] = excess_similarity(jaccard_diversity(added, keys), c, m)
        out["distinct"][d] = distinct_repairs(added)
        out["expected_distinct_random"][d] = expected_distinct_random(c, m, k)
        out["log_possible_repairs"][d] = log_possible_repairs(c, m)
        out["candidates"][d], out["removed"][d] = c, m
    return out


def graph_means(data: SavedRepairs, values: np.ndarray, graphs: np.ndarray) -> np.ndarray:
    """Mean over each graph's damaged graphs (every graph counts once afterwards)."""
    return np.array([values[data.graph_index == g].mean() for g in graphs])


def subset_graphs(data: SavedRepairs, graphs) -> SavedRepairs:
    keep = set(int(g) for g in graphs)
    return _subset(data, [d for d in range(len(data)) if int(data.graph_index[d]) in keep])


def split_graphs(graphs: np.ndarray, tuning: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(tuning graphs, evaluation graphs), sorted; a fixed random split of the validation graphs."""
    graphs = np.sort(np.asarray(graphs))
    if not 1 <= tuning < len(graphs):
        raise ValueError(f"diverse_baseline.tuning_graphs = {tuning} must leave evaluation graphs "
                         f"({len(graphs)} validation graphs)")
    chosen = np.random.default_rng(seed).permutation(len(graphs))[:tuning]
    mask = np.zeros(len(graphs), dtype=bool)
    mask[chosen] = True
    return graphs[mask], graphs[~mask]


def tune_temperature(reference: SavedRepairs, temperatures, noise_seed: int, targets: dict[str, float]) -> dict:
    """Mean (over graphs) excess similarity of the baseline at every temperature; per target the closest one."""
    graphs = np.unique(reference.graph_index)
    curve = []
    for t in temperatures:
        base = make_baseline(reference, t, noise_seed)
        excess = damaged_measures(base)["excess_similarity"]
        curve.append(float(graph_means(base, excess, graphs).mean()))
    chosen = {}
    for name, target in targets.items():
        i = int(np.argmin([abs(v - target) for v in curve]))
        chosen[name] = {"target": target, "temperature": float(temperatures[i]), "excess_similarity": curve[i],
                        "target_inside_grid": bool(min(curve) <= target <= max(curve))}
    return {"temperatures": [float(t) for t in temperatures], "excess_similarity": curve, "chosen": chosen}


# --------------------------------------------------------------------------- calibration


def calibration_table(data: SavedRepairs, bins: tuple[int, ...]) -> list[dict]:
    """Per count bin: candidate pairs, mean count / K, share of original edges. Every candidate counts once."""
    k = data.reconstructions
    edges = list(bins) + [k + 1]
    which = np.searchsorted(edges, data.count, side="right") - 1
    rows = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        inside = which == i
        n = int(inside.sum())
        label = f"{lo}" if hi == lo + 1 else f"{lo}-{min(hi - 1, k)}"
        rows.append({"bin": label, "pairs": n,
                     "mean_count_share": float(data.count[inside].mean() / k) if n else None,
                     "share_original": float(data.removed[inside].mean()) if n else None})
    return rows
