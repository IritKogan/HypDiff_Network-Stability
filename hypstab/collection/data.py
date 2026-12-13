"""SBM graph collection, graph-level split and node features (Decision 15, stages 1-2).

Stage 1 - collection: ``collection.graphs`` independent SBM graphs, each drawn with the torch_geometric
generator (as hypstab/data/synthetic.py, Decision 2) from its own seed SeedSequence([collection.seed, g]);
``blocks`` equal blocks of ``nodes_per_block`` nodes, p_in inside a block, p_out between blocks. PyG numbers
the nodes block by block, so with identity features the node number would reveal the block: with
``shuffle_nodes`` every graph's nodes are relabelled by its own random permutation
(SeedSequence([collection.seed, g, 1])). The block labels are kept ONLY for analysis (within / between-block
edges, oracle value); no model input is ever built from them.

Graph-level split: one permutation of the graph indices (split.seed) -> train / validation / test graphs
(sorted inside each part). Validation / test graphs are never used in training (leakage rule).

Stage 2 - features: computed from the edges the model SEES (a complete train graph, or a damaged graph at
repair time), never from removed edges: "identity" = I_n; "identity_degree" = upstream HypDiff graph-level
recipe [I_n, (degree + 1) / n] (hypstab/data/features.identity_degree_features); "laplacian_degree" = [U_k,
(degree + 1) / n] with U_k = eigenvectors 2 .. k+1 (ascending eigenvalues) of the normalised Laplacian
L = I - D^-1/2 A D^-1/2 (isolated nodes: zero row / column of D^-1/2 A D^-1/2), the Laplacian positional
encodings of Dwivedi et al. 2020. They do not depend on node numbers (a relabelled graph gets the same rows,
relabelled; tested up to the arbitrary eigenvector signs).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hypstab.collection.config import CollectionSection, GraphSplitSection
from hypstab.data.features import identity_degree_features, train_adjacency
from hypstab.data.split import canonical_edges
from hypstab.data.synthetic import _canonical, _seeded


@dataclass(frozen=True)
class CollectionGraph:
    index: int
    node_count: int
    edges: np.ndarray            # (m, 2) int64, source < target, canonical order
    blocks: np.ndarray           # (n,) int64 - ANALYSIS ONLY, never a model input


@dataclass(frozen=True)
class GraphSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def part_of(self, graph_index: int) -> str:
        for name in ("train", "validation", "test"):
            if graph_index in getattr(self, name):
                return name
        raise KeyError(graph_index)


def graph_seed(collection_seed: int, graph_index: int, stream: int = 0) -> int:
    words = [collection_seed, graph_index] + ([stream] if stream else [])
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


def generate_sbm_graph(section: CollectionSection, graph_index: int) -> CollectionGraph:
    from torch_geometric.utils import stochastic_blockmodel_graph

    n = section.nodes
    probs = torch.full((section.blocks, section.blocks), float(section.p_out))
    probs.fill_diagonal_(float(section.p_in))
    edge_index = _seeded(graph_seed(section.seed, graph_index),
                         lambda: stochastic_blockmodel_graph([section.nodes_per_block] * section.blocks,
                                                             probs, directed=False))
    edges = _canonical(edge_index, n)
    blocks = np.repeat(np.arange(section.blocks, dtype=np.int64), section.nodes_per_block)
    if section.shuffle_nodes:
        # new_label[old] = permutation[old]
        permutation = np.random.default_rng(graph_seed(section.seed, graph_index, stream=1)).permutation(n)
        edges = canonical_edges(permutation[edges], n)
        relabelled = np.empty_like(blocks)
        relabelled[permutation] = blocks
        blocks = relabelled
    return CollectionGraph(index=graph_index, node_count=n, edges=edges, blocks=blocks)


def generate_sbm_collection(section: CollectionSection) -> list[CollectionGraph]:
    return [generate_sbm_graph(section, g) for g in range(section.graphs)]


def split_graphs(graph_count: int, section: GraphSplitSection) -> GraphSplit:
    total = section.train_graphs + section.validation_graphs + section.test_graphs
    if total != graph_count:
        raise ValueError(f"split sizes sum to {total}, collection has {graph_count} graphs")
    order = np.random.default_rng(section.seed).permutation(graph_count)
    a = section.train_graphs
    b = a + section.validation_graphs
    return GraphSplit(train=np.sort(order[:a]), validation=np.sort(order[a:b]), test=np.sort(order[b:]))


def laplacian_eigenvectors(visible_edges: np.ndarray, node_count: int, k: int) -> np.ndarray:
    """Eigenvectors 2 .. k+1 (ascending eigenvalues) of the normalised Laplacian of the visible edges, (n, k)."""
    if not 1 <= k < node_count:
        raise ValueError(f"pe_dim must be in [1, {node_count - 1}], got {k}")
    edges = np.asarray(visible_edges, dtype=np.int64).reshape(-1, 2)
    adjacency = np.zeros((node_count, node_count))
    adjacency[edges[:, 0], edges[:, 1]] = adjacency[edges[:, 1], edges[:, 0]] = 1.0
    degree = adjacency.sum(axis=1)
    scale = np.where(degree > 0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
    laplacian = np.eye(node_count) - scale[:, None] * adjacency * scale[None, :]
    _, vectors = np.linalg.eigh(laplacian)
    return vectors[:, 1:k + 1]


def padded_laplacian_eigenvectors(visible_edges: np.ndarray, node_count: int, k: int) -> np.ndarray:
    """(n, k): eigenvectors 2 .. k+1 as laplacian_eigenvectors; a graph with n <= k has only n - 1 of them and the
    missing columns are ZERO (Decision 16 item 2: small PROTEINS graphs). Identical to laplacian_eigenvectors when
    k < n (every SBM graph)."""
    if k < 1:
        raise ValueError(f"pe_dim must be >= 1, got {k}")
    out = np.zeros((node_count, k))
    available = min(k, node_count - 1)
    if available >= 1:
        out[:, :available] = laplacian_eigenvectors(visible_edges, node_count, available)
    return out


class EigensolverError(RuntimeError):
    """The sparse eigensolver did not converge or returned eigenpairs that fail the residual check. Raised, never
    skipped: a graph whose features cannot be computed must stop the run (students / second chat 2026-12-11)."""


EIGENSOLVER_COUNTS = {"dense_small": 0, "sparse": 0, "dense_fallback": 0}   # per process; reported by the HepTh runs


def sparse_laplacian_eigenvectors(visible_edges: np.ndarray, node_count: int, k: int, tol: float,
                                  dense_max_nodes: int, residual_max: float, block_guard: int = 4,
                                  max_iter: int = 5000, seed: int = 0,
                                  dense_fallback_max_nodes: int = 0) -> np.ndarray:
    """(n, k) eigenvectors 2 .. k+1 of the normalised Laplacian, as ``padded_laplacian_eigenvectors``, computed
    with a SPARSE BLOCK eigensolver for large graphs (HepTh pilot 2026-12-11: the dense n x n path took 56 s / 3 GB
    for a 7,509-node neighbourhood on the cloud CPU).

    - n <= dense_max_nodes (or too few nodes for the block): the dense path, bit for bit
      ``padded_laplacian_eigenvectors`` (small graphs keep exactly the old features).
    - otherwise: scipy LOBPCG on N = D^-1/2 A D^-1/2 (eigenvalues of L = 1 - eigenvalues of N; isolated nodes have a
      zero row, i.e. L-eigenvalue 1), block of k + 1 + block_guard vectors from a fixed seed. A BLOCK method, not
      Lanczos (eigsh): with one start vector Lanczos returned ONE vector per repeated eigenvalue and skipped the
      rest (caught by the tied-eigenvalue test on a cycle). Every returned pair must satisfy
      ||L u - lambda u|| <= residual_max; if not, graphs up to dense_fallback_max_nodes use the exact dense path
      (counted in EIGENSOLVER_COUNTS["dense_fallback"]), larger ones raise EigensolverError.
    - eigenvector SIGNS are made canonical (largest-magnitude entry positive); the dense path keeps its own signs.
      With tied eigenvalues at the cut (or a disconnected graph) any orthonormal basis of the eigenspace is valid and
      the two paths may return different bases; the encoder is trained with sign augmentation (features.pe_augment)
      and a HepTh encoder is trained on these features anyway.
    """
    import warnings

    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import lobpcg

    if k < 1:
        raise ValueError(f"pe_dim must be >= 1, got {k}")
    block = k + 1 + block_guard
    if node_count <= dense_max_nodes or 5 * block >= node_count:
        EIGENSOLVER_COUNTS["dense_small"] += 1
        return padded_laplacian_eigenvectors(visible_edges, node_count, k)
    edges = np.asarray(visible_edges, dtype=np.int64).reshape(-1, 2)
    a = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                   shape=(node_count, node_count)).tocsr()
    a.data[:] = 1.0                                   # duplicate edges count once, as the dense path
    degree = np.asarray(a.sum(axis=1)).ravel()
    scale = np.where(degree > 0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
    norm = (diags(scale) @ a @ diags(scale)).tocsr()
    start = np.random.default_rng(seed).standard_normal((node_count, block))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")               # non-convergence is judged by the residual check below
        try:
            values, vectors = lobpcg(norm, start, largest=True, tol=tol, maxiter=max_iter)
        except Exception as error:                    # scipy raises e.g. LinAlgError on a breakdown
            raise EigensolverError(f"lobpcg failed (n={node_count}, k={k}): {error}") from error
    order = np.argsort(-values, kind="stable")[:k + 1]
    lam = 1.0 - values[order]
    vectors = vectors[:, order]
    residual = np.linalg.norm((vectors - norm @ vectors) - vectors * lam[None, :], axis=0)
    if not np.all(residual <= residual_max):
        if node_count <= dense_fallback_max_nodes:
            # LOBPCG stopped short of the residual bound (first full HepTh run, n = 947: 1.21e-06 > 1e-06): use the
            # exact dense path for this graph and COUNT it (never silent); above the bound the run stops
            EIGENSOLVER_COUNTS["dense_fallback"] += 1
            return padded_laplacian_eigenvectors(visible_edges, node_count, k)
        raise EigensolverError(f"eigenpair residual {residual.max():.2e} > {residual_max} (n={node_count} > "
                               f"dense_fallback_max_nodes {dense_fallback_max_nodes}); the solver did not converge")
    EIGENSOLVER_COUNTS["sparse"] += 1
    out = vectors[:, 1:k + 1]
    peak = np.argmax(np.abs(out), axis=0)
    signs = np.sign(out[peak, np.arange(k)])
    return out * np.where(signs == 0, 1.0, signs)[None, :]


def tag_one_hot(node_tags: np.ndarray, tag_count: int) -> np.ndarray:
    """(n, tag_count) one-hot of integer node tags in 0 .. tag_count - 1 (PROTEINS: 3 secondary-structure tags)."""
    tags = np.asarray(node_tags, dtype=np.int64)
    if tag_count < 1 or tags.min(initial=0) < 0 or tags.max(initial=0) >= tag_count:
        raise ValueError(f"node tags must lie in 0 .. {tag_count - 1}")
    return np.eye(tag_count)[tags]


CENTRE_DISTANCE_COLUMNS = 3     # distance from the ego centre: 0 | 1 | "2 or more, or not connected"


def centre_distance_one_hot(visible_edges: np.ndarray, node_count: int, centre: int) -> np.ndarray:
    """(n, 3) one-hot of each node's hop distance from the ego centre IN THE VISIBLE GRAPH (Cora ego collection,
    students 2026-12-09): column 0 = the centre, 1 = a neighbour of the centre, 2 = "distance 2 or more, or not
    connected to the centre" (NOT simply "distance 2": far / disconnected nodes share it; information is lost). Why one shared last column: training graphs are complete 2-hop ego
    networks, where every node is at distance <= 2; distance > 2 / no path appears only once edges are hidden or
    removed, so a column of its own would never be seen in training (an untrained weight). [Claude's choice]"""
    if not 0 <= centre < node_count:
        raise ValueError(f"centre {centre} outside 0 .. {node_count - 1}")
    edges = np.asarray(visible_edges, dtype=np.int64).reshape(-1, 2)
    neighbours = [[] for _ in range(node_count)]
    for u, v in edges.tolist():
        neighbours[u].append(v)
        neighbours[v].append(u)
    distance = np.full(node_count, CENTRE_DISTANCE_COLUMNS - 1, dtype=np.int64)
    distance[centre] = 0
    for v in neighbours[centre]:
        if v != centre:
            distance[v] = 1
    return np.eye(CENTRE_DISTANCE_COLUMNS)[distance]


def centre_common_neighbours(visible_edges: np.ndarray, node_count: int, centre: int) -> np.ndarray:
    """(n, 1) log(1 + number of VISIBLE neighbours each node shares with the centre) (HepTh pilot, students
    2026-12-13: the encoder trailed Adamic-Adar; the shared-neighbour count is the signal Adamic-Adar uses). From the
    visible graph only. The centre's own row is 0 (its count with itself would be its degree, a different
    quantity). log1p scaling: counts reach the hundreds in large neighbourhoods [NO SOURCE]."""
    from scipy.sparse import coo_matrix

    if not 0 <= centre < node_count:
        raise ValueError(f"centre {centre} outside 0 .. {node_count - 1}")
    edges = np.asarray(visible_edges, dtype=np.int64).reshape(-1, 2)
    a = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                   shape=(node_count, node_count)).tocsr()
    a.data[:] = 1.0
    counts = np.asarray((a[centre] @ a).todense()).ravel()
    counts[centre] = 0.0
    return np.log1p(counts).reshape(-1, 1)


def node_features(visible_edges: np.ndarray, node_count: int, mode: str, pe_dim: int = 0,
                  node_tags: np.ndarray | None = None, tag_count: int = 0,
                  centre: int | None = None, eig_tol: float | None = None, dense_max_nodes: int | None = None,
                  residual_max: float | None = None, block_guard: int | None = None, eig_max_iter: int | None = None,
                  eig_seed: int | None = None, dense_fallback_max_nodes: int | None = None) -> torch.Tensor:
    """Node features from the edges the model sees (complete train graph or damaged graph).

    "laplacian_degree_centre" (Cora ego collection) = [U_k, (degree + 1) / n, one-hot distance from the centre in
    the visible graph: 0 | 1 | 2-or-further-or-no-path] (centre_distance_one_hot).
    "laplacian_degree_tags" (Decision 16 item 2, option (c)) = [U_k, (degree + 1) / n, one-hot node tag]; the
    tags are node information from the dataset, not edges (no leakage). Eigenvector columns always come first
    (the training-only sign / rotation augmentation acts on the first pe_dim columns).
    """
    if mode == "identity":
        values = np.eye(node_count)
    elif mode == "identity_degree":
        values = identity_degree_features(visible_edges, node_count)
    elif mode in ("laplacian_degree", "laplacian_degree_tags", "laplacian_degree_centre",
                  "laplacian_degree_centre_sparse", "laplacian_degree_centre_cn_sparse"):
        sparse_mode = mode in ("laplacian_degree_centre_sparse", "laplacian_degree_centre_cn_sparse")
        if sparse_mode:
            # the same column as identity_degree_features(...)[:, -1:] without building the n x n identity block
            # (959 MB for a 7,928-node neighbourhood in the HepTh benchmark)
            degree = np.asarray(train_adjacency(visible_edges, node_count).sum(axis=1)).reshape(-1)
            degree_column = ((degree + 1.0) / node_count).reshape(-1, 1)
        else:
            degree_column = identity_degree_features(visible_edges, node_count)[:, -1:]
        if sparse_mode:
            if None in (eig_tol, dense_max_nodes, residual_max, block_guard, eig_max_iter, eig_seed,
                        dense_fallback_max_nodes):
                raise ValueError("laplacian_degree_centre_sparse needs eig_tol, dense_max_nodes, residual_max, "
                                 "block_guard, eig_max_iter, eig_seed and dense_fallback_max_nodes (no hidden defaults)")
            vectors = sparse_laplacian_eigenvectors(visible_edges, node_count, pe_dim, eig_tol, dense_max_nodes,
                                                    residual_max, block_guard, eig_max_iter, eig_seed,
                                                    dense_fallback_max_nodes)
        else:
            vectors = padded_laplacian_eigenvectors(visible_edges, node_count, pe_dim)
        parts = [vectors, degree_column]
        if mode in ("laplacian_degree_centre", "laplacian_degree_centre_sparse", "laplacian_degree_centre_cn_sparse"):
            if centre is None:
                raise ValueError("laplacian_degree_centre needs the ego centre's local index")
            parts.append(centre_distance_one_hot(visible_edges, node_count, centre))
        if mode == "laplacian_degree_centre_cn_sparse":
            parts.append(centre_common_neighbours(visible_edges, node_count, centre))
        if mode == "laplacian_degree_tags":
            if node_tags is None or len(node_tags) != node_count:
                raise ValueError("laplacian_degree_tags needs one node tag per node")
            parts.append(tag_one_hot(node_tags, tag_count))
        values = np.concatenate(parts, axis=1)
    else:
        raise ValueError(f"unknown feature mode {mode!r}")
    return torch.as_tensor(values, dtype=torch.float32).contiguous()


# --------------------------------------------------------------------------- saving / summary


def save_collection(path: str | Path, graphs: list[CollectionGraph], split: GraphSplit) -> None:
    counts = np.array([len(g.edges) for g in graphs], dtype=np.int64)
    np.savez_compressed(
        path,
        node_counts=np.array([g.node_count for g in graphs], dtype=np.int64),
        edge_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        edges=np.concatenate([g.edges for g in graphs]).astype(np.int64),
        blocks=np.concatenate([g.blocks for g in graphs]).astype(np.int64),
        train=split.train, validation=split.validation, test=split.test,
    )


def load_collection(path: str | Path) -> tuple[list[CollectionGraph], GraphSplit]:
    with np.load(path) as data:
        node_counts = data["node_counts"]
        offsets = data["edge_offsets"]
        node_offsets = np.concatenate([[0], np.cumsum(node_counts)])
        graphs = [
            CollectionGraph(index=g, node_count=int(node_counts[g]),
                            edges=data["edges"][offsets[g]:offsets[g + 1]].copy(),
                            blocks=data["blocks"][node_offsets[g]:node_offsets[g + 1]].copy())
            for g in range(len(node_counts))
        ]
        split = GraphSplit(train=data["train"].copy(), validation=data["validation"].copy(),
                           test=data["test"].copy())
    return graphs, split


def collection_summary(graphs: list[CollectionGraph]) -> dict:
    """Descriptive numbers of the collection (block labels used for analysis only)."""
    edges = np.array([len(g.edges) for g in graphs])
    within = np.array([np.mean(g.blocks[g.edges[:, 0]] == g.blocks[g.edges[:, 1]]) if len(g.edges) else np.nan
                       for g in graphs])
    isolated = np.array([g.node_count - len(np.unique(g.edges)) for g in graphs])
    degree = np.array([2 * len(g.edges) / g.node_count for g in graphs])
    return {
        "graphs": len(graphs),
        "edges_mean": float(edges.mean()), "edges_min": int(edges.min()), "edges_max": int(edges.max()),
        "mean_degree": float(degree.mean()),
        "within_block_share": float(np.nanmean(within)),
        "isolated_nodes_mean": float(isolated.mean()), "graphs_with_isolated_nodes": int((isolated > 0).sum()),
    }
