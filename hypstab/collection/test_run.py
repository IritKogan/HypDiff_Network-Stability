"""Helpers for the analysis of the first PROTEINS test run (config [test_run]; scripts/proteins_test_run.py).

- load_level: every method's saved repairs of one damage level, aligned (same damaged graphs, candidates, labels,
  visible edges and noise seeds - confirmation.align refuses anything else).
- check_nested: inside every (graph, series) the removed edges of a lower level are a subset of a higher level's.
- edge_pe: per original edge of a graph, over the series in which it was removed at that level: n_e, p_e = share of
  (series, repair) in which it came back, and the mean random-repair reference m / C of those damaged graphs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hypstab.collection.confirmation import SavedRepairs, align, load_repairs


def level_files(directory: Path, setting: str, tag: str) -> list[Path]:
    return sorted((directory / "repairs").glob(f"{setting}__{tag}__s*.npz"))


def load_level(directory: Path, settings, tag: str, expected_series: int | None = None) -> dict[str, SavedRepairs]:
    data = {}
    for name in settings:
        files = level_files(directory, name, tag)
        if not files:
            raise FileNotFoundError(f"no files for {name} {tag} (run not finished?)")
        data[name] = load_repairs(files)
        if expected_series is not None and len(np.unique(data[name].series)) != expected_series:
            raise ValueError(f"{name} {tag}: {len(np.unique(data[name].series))} series, expected {expected_series}")
    return align(data)


def removed_sets(data: SavedRepairs) -> dict[tuple[int, int], frozenset]:
    out = {}
    for d in range(len(data)):
        sl = data.candidates(d)
        out[(int(data.graph_index[d]), int(data.series[d]))] = frozenset(
            data.candidate_key[sl][data.removed[sl]].tolist())
    return out


def check_nested(levels: list[SavedRepairs]) -> int:
    """Raise unless removed(level i) is a subset of removed(level i + 1) for every (graph, series)."""
    sets = [removed_sets(d) for d in levels]
    checked = 0
    for low, high in zip(sets, sets[1:]):
        if set(low) != set(high):
            raise ValueError("levels have different (graph, series) damaged graphs")
        for key, removed in low.items():
            if not removed < high[key]:
                raise ValueError(f"damage not nested for graph {key[0]} series {key[1]}")
            checked += 1
    return checked


def edge_pe(data: SavedRepairs) -> list[dict]:
    """Per (graph, original edge removed at least once): n_e, p_e, mean random reference."""
    k = data.reconstructions
    acc: dict[tuple[int, int], list[float]] = {}
    for d in range(len(data)):
        sl = data.candidates(d)
        removed = data.removed[sl]
        keys, counts = data.candidate_key[sl][removed], data.count[sl][removed]
        chance = data.removed_count[d] / (sl.stop - sl.start)
        g = int(data.graph_index[d])
        for key, count in zip(keys.tolist(), counts.tolist()):
            row = acc.setdefault((g, key), [0, 0, 0.0])
            row[0] += 1
            row[1] += count
            row[2] += chance
    return [{"graph_index": g, "edge_key": key, "n_e": n, "p_e": hits / (n * k), "random_reference": chance / n}
            for (g, key), (n, hits, chance) in sorted(acc.items())]


def edge_quantiles(values: np.ndarray, probs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict[str, float]:
    """Quantiles of per-edge values (every edge counts once)."""
    return {f"q{int(p * 100):02d}": float(np.quantile(values, p)) for p in probs}
