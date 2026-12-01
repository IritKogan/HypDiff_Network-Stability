"""Stage 9 (Decision 15): does a repaired graph look like the original network? + diversity of the repairs.

MMD as in the HypDiff code (stat_rnn.py / mmd_rnn.py, RingBDStack/HypDiff 1620e3c, = GraphRNN evaluation):
kernel gaussian_tv(x, y) = exp(-TV(x, y)^2 / (2 sigma^2)) with TV = sum |x - y| / 2 on histograms normalised to
sum 1; MMD^2 = mean k(ref, ref) + mean k(pred, pred) - 2 mean k(ref, pred) (biased estimate, as upstream).
- degree:     histogram of node degrees (networkx degree_histogram: bins 0, 1, ..., max), sigma 1;
- clustering: histogram of local clustering coefficients, 100 bins on [0, 1], sigma 0.1;
- spectre:    histogram of the eigenvalues of the normalised Laplacian, 200 bins on [-1e-5, 2], sigma 1.
Implemented with numpy (no networkx / pyemd); local clustering = triangles / (d (d - 1) / 2), 0 for d < 2, as
networkx. Isolated nodes: zero row / column in the normalised Laplacian (as networkx: eigenvalue 0).
"""

from __future__ import annotations

import numpy as np


def adjacency_from_keys(keys: np.ndarray, node_count: int) -> np.ndarray:
    a = np.zeros((node_count, node_count))
    keys = np.asarray(keys, dtype=np.int64)
    u, v = keys // node_count, keys % node_count
    a[u, v] = a[v, u] = 1.0
    return a


def degree_histogram(adjacency: np.ndarray) -> np.ndarray:
    return np.bincount(adjacency.sum(axis=1).astype(np.int64)).astype(float)


def clustering_histogram(adjacency: np.ndarray, bins: int = 100) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    triangles = np.diag(adjacency @ adjacency @ adjacency) / 2.0
    possible = degree * (degree - 1) / 2.0
    coeff = np.divide(triangles, possible, out=np.zeros_like(triangles), where=possible > 0)
    return np.histogram(coeff, bins=bins, range=(0.0, 1.0))[0].astype(float)


def spectral_histogram(adjacency: np.ndarray, bins: int = 200) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    scale = np.where(degree > 0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
    laplacian = np.diag((degree > 0).astype(float)) - scale[:, None] * adjacency * scale[None, :]
    eigs = np.linalg.eigvalsh(laplacian)
    return np.histogram(eigs, bins=bins, range=(-1e-5, 2.0))[0].astype(float)


def _pad(histograms: list[np.ndarray]) -> np.ndarray:
    size = max(len(h) for h in histograms)
    out = np.zeros((len(histograms), size))
    for i, h in enumerate(histograms):
        out[i, :len(h)] = h / h.sum()
    return out


def mmd_gaussian_tv(reference: list[np.ndarray], predicted: list[np.ndarray], sigma: float) -> float:
    both = _pad(reference + predicted)
    x, y = both[:len(reference)], both[len(reference):]

    def mean_kernel(p, q):
        tv = np.abs(p[:, None, :] - q[None, :, :]).sum(axis=2) / 2.0
        return float(np.exp(-tv ** 2 / (2 * sigma ** 2)).mean())

    return mean_kernel(x, x) + mean_kernel(y, y) - 2 * mean_kernel(x, y)


def realism(reference: list[np.ndarray], predicted: list[np.ndarray]) -> dict[str, float]:
    """MMD^2 (degree, clustering, spectre) between two lists of adjacency matrices."""
    return {
        "mmd_degree": mmd_gaussian_tv([degree_histogram(a) for a in reference],
                                      [degree_histogram(a) for a in predicted], sigma=1.0),
        "mmd_clustering": mmd_gaussian_tv([clustering_histogram(a) for a in reference],
                                          [clustering_histogram(a) for a in predicted], sigma=0.1),
        "mmd_spectre": mmd_gaussian_tv([spectral_histogram(a) for a in reference],
                                       [spectral_histogram(a) for a in predicted], sigma=1.0),
    }


def added_jaccard_diversity(added: np.ndarray) -> float:
    """Mean Jaccard similarity between the added edge sets of every pair of repairs (1 = all identical)."""
    sets = [set(row.tolist()) for row in added]
    if len(sets) < 2:
        return 1.0
    values = [len(a & b) / len(a | b) if a | b else 1.0
              for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(values))
