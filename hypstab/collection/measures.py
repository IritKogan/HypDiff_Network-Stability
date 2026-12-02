"""Measures of the repairs of damaged graphs of ANY size (Decision 16 items 5-6; PROTEINS module 5).

For one damaged graph (n nodes, visible edges O, m removed edges, K repairs from repair.repair_damaged_graphs):
- candidates = all non-visible pairs = the m removed edges + the true non-edges (C pairs);
- return_rate = share of (repair, removed edge) in which the edge came back (= mean p_e of that damaged graph);
- random_reference = m / C: the expected return rate of a RANDOM repair (adds m of the C candidates uniformly) -
  the chance level of p_e in that graph (students 2026-12-02); small dense graphs have a high chance level;
- frequency_auc = P(count of a removed edge > count of a non-edge) + half the ties, over the candidates, where
  count = in how many of the K repairs the pair was added (check 1 of item 5). Deterministic methods add the same m
  pairs every time, so only m pairs get a count: compare them by score_auc instead (item 6);
- score_auc = the same AUC for the candidates' score averaged over the K repairs (the DIRECT ranking: Fermi-Dirac
  logit, common neighbours, ...);
- diversity = mean Jaccard similarity between the added sets of every pair of repairs (1 = all identical);
- excess_similarity = (diversity - J_random) / (1 - J_random), J_random = the EXACT expected Jaccard of two random
  repairs (two independent uniform m-subsets of the C candidates; overlap ~ hypergeometric): 0 = as diverse as
  random, 1 = all repairs identical. Small graphs have a high J_random, so the raw Jaccard would mislead
  (students 2026-12-02; threshold selection.excess_similarity_max);
- frequency bins (left edges ``bins``, in repairs): pairs and how many of them are removed edges.
Pooled over graphs: means of the per-graph values (every graph counts once) and summed bins.

Realism (check 3): MMD of degree / clustering / spectre between the COMPLETE graphs and the repaired graphs
(visible + added), realism.realism - histograms of graphs of different sizes are padded there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import hypergeom

from hypstab.collection.noise_start import pair_counts
from hypstab.collection.realism import added_jaccard_diversity, adjacency_from_keys, realism
from hypstab.data.split import pair_keys
from hypstab.metrics import roc_auc


def random_jaccard(candidates: int, m: int) -> float:
    """Exact E[|A n B| / |A u B|] for two independent uniform m-subsets A, B of C candidates."""
    if not 1 <= m <= candidates:
        raise ValueError("need 1 <= m <= candidates")
    overlap = np.arange(max(0, 2 * m - candidates), m + 1)
    weights = hypergeom(candidates, m, m).pmf(overlap)
    return float(np.sum(weights * overlap / (2 * m - overlap)))


def excess_similarity(jaccard: float, candidates: int, m: int) -> float:
    base = random_jaccard(candidates, m)
    if base >= 1.0:
        raise ValueError("every candidate is removed: random repairs are identical, nothing to compare")
    return (jaccard - base) / (1.0 - base)


@dataclass(frozen=True)
class GraphMeasures:
    node_count: int
    removed: int
    candidates: int
    return_rate: float
    random_reference: float
    frequency_auc: float
    score_auc: float
    diversity: float
    excess_similarity: float
    bin_pairs: np.ndarray        # (bins,)
    bin_removed: np.ndarray      # (bins,)


def graph_measures(node_count: int, removed_edges: np.ndarray, added: np.ndarray, hits: np.ndarray,
                   candidate_keys: np.ndarray, mean_score: np.ndarray, bins: tuple[int, ...]) -> GraphMeasures:
    removed_keys = pair_keys(removed_edges, node_count)
    is_removed = np.isin(candidate_keys, removed_keys)
    if is_removed.sum() != len(removed_keys):
        raise ValueError("every removed edge must be a candidate pair")
    if is_removed.all():
        raise ValueError("no true non-edge among the candidates (complete graph): nothing to measure")
    counts = pair_counts(added, candidate_keys)
    edges = list(bins) + [np.inf]
    which = np.searchsorted(edges, counts, side="right") - 1
    m, c = len(removed_keys), len(candidate_keys)
    diversity = added_jaccard_diversity(added) if len(added) > 1 else 1.0
    return GraphMeasures(
        node_count=node_count, removed=m, candidates=c,
        return_rate=float(hits.mean()), random_reference=m / c,
        frequency_auc=roc_auc(counts[is_removed].astype(float), counts[~is_removed].astype(float)),
        score_auc=roc_auc(mean_score[is_removed], mean_score[~is_removed]),
        diversity=diversity, excess_similarity=excess_similarity(diversity, c, m),
        bin_pairs=np.bincount(which, minlength=len(bins)),
        bin_removed=np.bincount(which[is_removed], minlength=len(bins)),
    )


def pool_measures(measures: list[GraphMeasures], bins: tuple[int, ...]) -> dict:
    """Every damaged graph counts once (means); bins are summed."""
    def mean(name: str) -> float:
        return float(np.mean([getattr(x, name) for x in measures]))

    edges = list(bins) + [np.inf]
    labels = [f"{lo}-{int(hi) - 1}" if np.isfinite(hi) else f"{lo}+" for lo, hi in zip(edges, edges[1:])]
    pairs = np.sum([x.bin_pairs for x in measures], axis=0)
    removed = np.sum([x.bin_removed for x in measures], axis=0)
    return {
        "graphs": len(measures),
        "return_rate": mean("return_rate"), "random_reference": mean("random_reference"),
        "return_minus_random": float(np.mean([x.return_rate - x.random_reference for x in measures])),
        "frequency_auc": mean("frequency_auc"), "score_auc": mean("score_auc"), "diversity": mean("diversity"),
        "excess_similarity": mean("excess_similarity"),
        "frequency_bins": {lab: {"pairs": int(p), "share_original": (float(r) / p if p else None)}
                           for lab, p, r in zip(labels, pairs, removed)},
    }


def repaired_adjacency(node_count: int, visible_edges: np.ndarray, added_row: np.ndarray) -> np.ndarray:
    """Adjacency of one repaired graph = visible edges + the pairs one repair added."""
    keys = np.concatenate([pair_keys(visible_edges, node_count), np.asarray(added_row, dtype=np.int64)])
    return adjacency_from_keys(keys, node_count)


def realism_of_repairs(complete: list[tuple[int, np.ndarray]], repaired: list[np.ndarray]) -> dict[str, float]:
    """MMD between the complete graphs ((n, edges) pairs) and repaired adjacency matrices (any sizes)."""
    reference = [adjacency_from_keys(pair_keys(edges, n), n) for n, edges in complete]
    return realism(reference, repaired)
