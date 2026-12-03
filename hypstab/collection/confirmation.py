"""Confirmation of the uncertainty check on PROTEINS (students 2026-12-03; config [confirmation]).

Two questions, fixed before the run:
1. Does the repair COUNT of a setting (in how many of the K repairs a candidate pair was added) rank removed edges
   above non-edges better than the reference predictor's continuous score, among pairs the reference scores alike?
   delta_1(X) = A(count_X) - A(reference score)
2. Does the trained network's count do better than its noise-only twin on the same damaged graphs?
   delta_2 = A(count_network) - A(count_twin)

A(x) = stratified AUC of x: removed edges vs non-edges compared only INSIDE a stratum of the reference score
(+ half the ties). Strata = quantiles of the reference score over ALL candidate pairs (labels never used to build
them; students 2026-12-03); pairs with equal scores always fall in the same stratum. A stratum without a removed
edge or without a non-edge contributes nothing; its removed edges are counted and reported.
- WITHIN (primary): strata inside each damaged graph; A per damaged graph; a graph's value = mean over its damaged
  graphs (series) with at least one usable stratum; the result = mean over graphs (every graph weighs the same).
- POOLED (consistency): strata over all candidates of all damaged graphs; removed edges of one graph are also compared
  with non-edges of another; every candidate has weight 1 / (C_d * S_g) (C_d candidates of its damaged graph, S_g
  damaged graphs of its graph), so every graph weighs the same. A = sum_gh m_g m_h N_gh / sum_gh m_g m_h D_gh with
  graph multiplicities m (1 for the data, bootstrap counts otherwise).
Uncertainty: bootstrap over validation GRAPHS (each resampled graph brings all its damaged graphs and the results of
every setting, so every difference stays paired); the same resamples are used for every statistic; percentile
interval. A difference counts as positive iff its lower bound is > 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from hypstab.collection.measures import excess_similarity
from hypstab.collection.realism import added_jaccard_diversity, adjacency_from_keys, realism

RECORD_FIELDS = ("graph_index", "series", "node_count", "removed_count", "noise_seed")


# --------------------------------------------------------------------------- saved repairs


@dataclass
class SavedRepairs:
    """All damaged graphs of one setting (any number of series), concatenated with offsets."""
    reconstructions: int
    graph_index: np.ndarray      # (D,)
    series: np.ndarray           # (D,) the REAL series id
    node_count: np.ndarray       # (D,)
    removed_count: np.ndarray    # (D,) m
    noise_seed: np.ndarray       # (D,) batch noise seed (the same for every setting: paired)
    candidate_offsets: np.ndarray  # (D + 1,)
    candidate_key: np.ndarray    # sorted keys per damaged graph (removed edges + true non-edges)
    count: np.ndarray            # repairs (of K) in which the candidate was added
    mean_score: np.ndarray       # the setting's score averaged over the K repairs
    removed: np.ndarray          # bool: the candidate is a removed (original) edge
    added_offsets: np.ndarray    # (D + 1,) into added (K * m per damaged graph, row-major (K, m))
    added: np.ndarray            # keys added by every repair
    visible_offsets: np.ndarray  # (D + 1,)
    visible_key: np.ndarray      # keys of the visible edges of every damaged graph

    def __len__(self) -> int:
        return len(self.graph_index)

    def candidates(self, d: int) -> slice:
        return slice(self.candidate_offsets[d], self.candidate_offsets[d + 1])

    def added_sets(self, d: int) -> np.ndarray:
        rows = self.added[self.added_offsets[d]:self.added_offsets[d + 1]]
        return rows.reshape(self.reconstructions, self.removed_count[d])

    def visible(self, d: int) -> np.ndarray:
        return self.visible_key[self.visible_offsets[d]:self.visible_offsets[d + 1]]


def _offsets(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)


def save_repairs(path: Path, reconstructions: int, records: list[dict]) -> None:
    """records: one dict per damaged graph with RECORD_FIELDS and candidate_key, count, mean_score, removed,
    added (K, m), visible_key."""
    arrays = {name: np.array([r[name] for r in records], dtype=np.int64) for name in RECORD_FIELDS}
    for name, dtype in (("candidate_key", np.int64), ("count", np.int64), ("mean_score", np.float64),
                        ("removed", bool), ("visible_key", np.int64)):
        parts = [np.asarray(r[name], dtype=dtype) for r in records]
        arrays[name] = np.concatenate(parts) if parts else np.zeros(0, dtype)
        if name == "candidate_key":
            arrays["candidate_offsets"] = _offsets(parts)
        if name == "visible_key":
            arrays["visible_offsets"] = _offsets(parts)
    added = [np.asarray(r["added"], dtype=np.int64).ravel() for r in records]
    arrays["added"] = np.concatenate(added) if added else np.zeros(0, np.int64)
    arrays["added_offsets"] = _offsets(added)
    np.savez_compressed(path, reconstructions=reconstructions, **arrays)


def load_repairs(paths: list[Path]) -> SavedRepairs:
    """Concatenate several saved files (e.g. one per series) of ONE setting."""
    loaded = [np.load(p) for p in paths]
    ks = {int(f["reconstructions"]) for f in loaded}
    if len(ks) != 1:
        raise ValueError("files with different K")

    def cat(name):
        return np.concatenate([f[name] for f in loaded])

    def cat_offsets(name, data):
        out, shift = [np.zeros(1, np.int64)], 0
        for f in loaded:
            out.append(f[name][1:] + shift)
            shift += len(f[data])
        return np.concatenate(out)

    return SavedRepairs(ks.pop(), *(cat(n) for n in RECORD_FIELDS),
                        cat_offsets("candidate_offsets", "candidate_key"), cat("candidate_key"), cat("count"),
                        cat("mean_score"), cat("removed"), cat_offsets("added_offsets", "added"), cat("added"),
                        cat_offsets("visible_offsets", "visible_key"), cat("visible_key"))


def align(settings: dict[str, SavedRepairs]) -> dict[str, SavedRepairs]:
    """Same damaged graphs in the same order for every setting; candidates / labels / noise seeds must agree."""
    names = list(settings)
    first = settings[names[0]]
    order = np.lexsort((first.series, first.graph_index))
    keys = list(zip(first.graph_index[order], first.series[order]))
    out = {}
    for name in names:
        s = settings[name]
        index = {k: i for i, k in enumerate(zip(s.graph_index, s.series))}
        if len(index) != len(s) or set(index) != set(keys):
            raise ValueError(f"{name}: different damaged graphs than {names[0]}")
        out[name] = _subset(s, [index[k] for k in keys])
    ref = out[names[0]]
    for name in names[1:]:
        s = out[name]
        for field in ("candidate_offsets", "candidate_key", "removed", "removed_count", "noise_seed",
                      "visible_key"):
            if not np.array_equal(getattr(s, field), getattr(ref, field)):
                raise ValueError(f"{name}: {field} differs from {names[0]} (not the same damaged graphs / seeds)")
    return out


def _subset(s: SavedRepairs, rows: list[int]) -> SavedRepairs:
    def gather(offsets, data):
        parts = [data[offsets[d]:offsets[d + 1]] for d in rows]
        return _offsets(parts), (np.concatenate(parts) if parts else data[:0])

    co, ck = gather(s.candidate_offsets, s.candidate_key)
    _, cnt = gather(s.candidate_offsets, s.count)
    _, ms = gather(s.candidate_offsets, s.mean_score)
    _, rm = gather(s.candidate_offsets, s.removed)
    ao, ad = gather(s.added_offsets, s.added)
    vo, vk = gather(s.visible_offsets, s.visible_key)
    rows_arr = np.asarray(rows, dtype=np.int64)
    return SavedRepairs(s.reconstructions, s.graph_index[rows_arr], s.series[rows_arr], s.node_count[rows_arr],
                        s.removed_count[rows_arr], s.noise_seed[rows_arr], co, ck, cnt, ms, rm, ao, ad, vo, vk)


# --------------------------------------------------------------------------- strata and stratified AUC


def quantile_strata(score: np.ndarray, n_strata: int) -> np.ndarray:
    """Stratum of every pair: quantiles of the score (no labels); equal scores share a stratum."""
    score = np.asarray(score, dtype=np.float64)
    if len(score) == 0:
        return np.zeros(0, dtype=np.int64)
    inner = np.quantile(score, np.linspace(0.0, 1.0, n_strata + 1)[1:-1])
    return np.searchsorted(inner, score, side="right").astype(np.int64)


def stratified_auc_parts(x: np.ndarray, label: np.ndarray, strata: np.ndarray) -> tuple[float, float]:
    """(numerator, denominator): sum over strata of (pairs with x_removed > x_non-edge + half the ties) and of
    n_removed * n_non-edge. Strata lacking either kind add nothing."""
    num = den = 0.0
    for s in np.unique(strata):
        inside = strata == s
        y = label[inside]
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(x[inside])
        num += ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
        den += n_pos * n_neg
    return num, den


def unusable_removed(label: np.ndarray, strata: np.ndarray) -> int:
    """Removed edges in strata without any non-edge (they cannot be compared)."""
    lost = 0
    for s in np.unique(strata):
        inside = strata == s
        if label[inside].all():
            lost += int(label[inside].sum())
    return lost


def within_graph_auc(data: SavedRepairs, reference_score: np.ndarray, scores: dict[str, np.ndarray],
                     n_strata: int) -> dict:
    """Per damaged graph stratified AUC of every score; per-graph means; coverage."""
    graphs = np.unique(data.graph_index)
    per_damaged = {name: np.full(len(data), np.nan) for name in scores}
    lost = np.zeros(len(data), dtype=np.int64)
    for d in range(len(data)):
        sl = data.candidates(d)
        label = data.removed[sl]
        strata = quantile_strata(reference_score[sl], n_strata)
        lost[d] = unusable_removed(label, strata)
        for name, x in scores.items():
            num, den = stratified_auc_parts(x[sl], label, strata)
            if den > 0:
                per_damaged[name][d] = num / den
    usable = ~np.isnan(next(iter(per_damaged.values())))
    per_graph = {}
    for name, values in per_damaged.items():
        if not np.array_equal(~np.isnan(values), usable):
            raise AssertionError("usable damaged graphs differ between scores (they depend only on the strata)")
        per_graph[name] = np.array([np.mean(values[(data.graph_index == g) & usable])
                                    if np.any((data.graph_index == g) & usable) else np.nan for g in graphs])
    return {"graphs": graphs, "per_graph": per_graph, "usable_damaged": usable, "lost_removed": lost}


def pooled_matrices(data: SavedRepairs, reference_score: np.ndarray, scores: dict[str, np.ndarray],
                    n_strata: int) -> dict:
    """N (per score) and D: graph x graph sums of weighted concordance / pair weights inside pooled strata."""
    graphs = np.unique(data.graph_index)
    g_of = np.searchsorted(graphs, data.graph_index)
    series_per_graph = np.bincount(g_of, minlength=len(graphs))
    sizes = np.diff(data.candidate_offsets)
    damaged_of = np.repeat(np.arange(len(data)), sizes)
    gid = g_of[damaged_of]
    weight = 1.0 / (sizes[damaged_of] * series_per_graph[gid])
    label = data.removed
    strata = quantile_strata(reference_score, n_strata)
    G = len(graphs)
    denominator = np.zeros((G, G))
    numerators = {name: np.zeros((G, G)) for name in scores}
    lost = np.zeros(len(data), dtype=np.int64)
    for s in np.unique(strata):
        inside = np.flatnonzero(strata == s)
        pos, neg = inside[label[inside]], inside[~label[inside]]
        if len(pos) == 0:
            continue
        if len(neg) == 0:
            np.add.at(lost, damaged_of[pos], 1)
            continue
        pos_w = np.bincount(gid[pos], weights=weight[pos], minlength=G)
        neg_w = np.bincount(gid[neg], weights=weight[neg], minlength=G)
        denominator += np.outer(pos_w, neg_w)
        for name, x in scores.items():
            order = np.argsort(x[neg], kind="stable")
            xs = x[neg][order]
            onehot = np.zeros((len(neg), G))
            onehot[np.arange(len(neg)), gid[neg][order]] = weight[neg][order]
            cum = np.vstack([np.zeros((1, G)), np.cumsum(onehot, axis=0)])
            left = np.searchsorted(xs, x[pos], side="left")
            right = np.searchsorted(xs, x[pos], side="right")
            rows = 0.5 * (cum[left] + cum[right]) * weight[pos][:, None]
            np.add.at(numerators[name], gid[pos], rows)
    return {"graphs": graphs, "numerators": numerators, "denominator": denominator, "lost_removed": lost}


def pooled_auc(numerator: np.ndarray, denominator: np.ndarray, multiplicity: np.ndarray) -> float:
    m = np.asarray(multiplicity, dtype=np.float64)
    return float(m @ numerator @ m / (m @ denominator @ m))


# --------------------------------------------------------------------------- bootstrap


def bootstrap_multiplicities(graph_count: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, graph_count): how many times each graph is drawn (graphs drawn with replacement)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, graph_count, size=(resamples, graph_count))
    return np.stack([np.bincount(row, minlength=graph_count) for row in draws]).astype(np.float64)


def interval(estimate: float, samples: np.ndarray, confidence: float) -> dict:
    """Percentile interval; resamples that could not be computed (NaN) are dropped and counted."""
    alpha = 1.0 - confidence
    valid = samples[~np.isnan(samples)]
    if len(valid) == 0:
        return {"estimate": float(estimate), "low": np.nan, "high": np.nan, "positive": False,
                "skipped_resamples": int(len(samples))}
    low, high = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(estimate), "low": float(low), "high": float(high), "positive": bool(low > 0),
            "skipped_resamples": int(len(samples) - len(valid))}


def within_statistics(within: dict, multiplicities: np.ndarray, contrasts: dict[str, tuple[str, str]],
                      confidence: float, graph_mask: np.ndarray | None = None) -> dict:
    """Mean over usable graphs (weighted by bootstrap multiplicity) of each score and each contrast a - b.
    ``graph_mask`` restricts to a subset of graphs (e.g. graphs whose damaged graphs were all usable); a bootstrap
    resample that draws none of them is skipped and counted."""
    values = within["per_graph"]
    usable = ~np.isnan(next(iter(values.values())))
    if graph_mask is not None:
        usable = usable & np.asarray(graph_mask, dtype=bool)

    def mean(v, m):
        total = np.sum(m[usable])
        return float(np.sum(m[usable] * v[usable]) / total) if total > 0 else np.nan

    ones = np.ones(len(usable))
    out = {"graphs": int(usable.sum()), "auc": {name: mean(v, ones) for name, v in values.items()},
           "contrasts": {}}
    for label, (a, b) in contrasts.items():
        diff = values[a] - values[b]
        samples = np.array([mean(diff, m) for m in multiplicities])
        out["contrasts"][label] = interval(mean(diff, ones), samples, confidence)
    return out


def pooled_statistics(pooled: dict, multiplicities: np.ndarray, contrasts: dict[str, tuple[str, str]],
                      confidence: float) -> dict:
    num, den = pooled["numerators"], pooled["denominator"]
    ones = np.ones(len(pooled["graphs"]))
    out = {"auc": {name: pooled_auc(n, den, ones) for name, n in num.items()}, "contrasts": {}}
    for label, (a, b) in contrasts.items():
        samples = np.array([pooled_auc(num[a], den, m) - pooled_auc(num[b], den, m) for m in multiplicities])
        out["contrasts"][label] = interval(out["auc"][a] - out["auc"][b], samples, confidence)
    return out


# --------------------------------------------------------------------------- other reported measures


def size_groups(node_counts: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    """Tertiles of the graphs' node counts (students 2026-12-03: no fixed cut points): small / medium / large.
    Tie rule: a graph whose node count EQUALS a cut point goes to the LOWER group (small <= cut 1 < medium <= cut 2
    < large), so equal sizes always share a group. Returns (group per graph, names, info with the cuts and counts)."""
    node_counts = np.asarray(node_counts)
    cuts = np.quantile(node_counts, [1 / 3, 2 / 3])
    group = np.searchsorted(cuts, node_counts, side="left")
    names = [f"small (<= {cuts[0]:g} nodes)", f"medium ({cuts[0]:g} < n <= {cuts[1]:g})",
             f"large (> {cuts[1]:g} nodes)"]
    info = {"cuts": [float(c) for c in cuts], "tie_rule": "a size equal to a cut goes to the lower group",
            "graphs": {name: int(np.sum(group == i)) for i, name in enumerate(names)}}
    return group, names, info


def setting_measures(data: SavedRepairs, realism_repairs: int) -> dict:
    """Return rate, random reference, excess similarity (graph means) and MMD of the first repairs."""
    graphs = np.unique(data.graph_index)
    rate, chance, excess = (np.zeros(len(data)) for _ in range(3))
    complete, repaired = [], []
    for d in range(len(data)):
        sl = data.candidates(d)
        removed = data.removed[sl]
        m, c, n = int(data.removed_count[d]), int(sl.stop - sl.start), int(data.node_count[d])
        rate[d] = data.count[sl][removed].sum() / (data.reconstructions * m)
        chance[d] = m / c
        sets = data.added_sets(d)
        jac = added_jaccard_diversity(sets) if len(sets) > 1 else 1.0
        excess[d] = excess_similarity(jac, c, m)
        full = np.concatenate([data.visible(d), data.candidate_key[sl][removed]])
        for row in sets[:realism_repairs]:
            complete.append(adjacency_from_keys(full, n))
            repaired.append(adjacency_from_keys(np.concatenate([data.visible(d), row]), n))

    def graph_mean(v):
        return float(np.mean([v[data.graph_index == g].mean() for g in graphs]))

    return {"return_rate": graph_mean(rate), "random_reference": graph_mean(chance),
            "excess_similarity": graph_mean(excess), **realism(complete, repaired)}


def duplicate_damage(removed_sets: dict[int, dict[int, np.ndarray]]) -> dict:
    """removed_sets[graph][series] = sorted removed keys. Graphs with two series removing the same edge set."""
    graphs_with, pairs = 0, 0
    for per_series in removed_sets.values():
        keys = [tuple(v.tolist()) for _, v in sorted(per_series.items())]
        dup = len(keys) - len(set(keys))
        pairs += dup
        graphs_with += dup > 0
    return {"graphs_with_duplicates": graphs_with, "duplicate_series": pairs, "graphs": len(removed_sets)}
