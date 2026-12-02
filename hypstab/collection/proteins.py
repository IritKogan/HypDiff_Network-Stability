"""PROTEINS graph collection: loading, size filter, graph-level split (Decision 16 item 1).

Source = the same file upstream HypDiff reads: upstream data.py loads PROTEINS with
``dgl.data.GINDataset(name='PROTEINS', self_loop=False)``, and DGL's GINDataset downloads the archive of the GIN
repository (Xu et al. 2019, weihua916/powerful-gnns, ``dataset.zip``). We read the same text file
(``dataset/PROTEINS/PROTEINS.txt``) directly, without DGL; the archive's SHA-256 is fixed in the config.

GIN text format: first line = number of graphs; per graph a line ``n graph_label`` followed by n node lines
``node_tag k neighbour_1 .. neighbour_k``. The parser checks that every neighbour list is symmetric and has no
self-loop / repeat (raises otherwise; holds for PROTEINS), and returns undirected edges once (source < target).

Size filter: upstream keeps a graph only if ``adjacency_matrix().shape[0] < 100`` (strictly fewer than 100
nodes); here ``data.max_nodes_exclusive``. The paper's Table C.2 describes the UNFILTERED set (1,113 graphs, mean
39.1 nodes, max 620; its "145.6 edges" is the directed count = 2 x 72.8 undirected). The filter keeps the small
proteins only: state it in the book.

Node tags (3 values) and graph labels (2 classes) are kept. The node tag is a possible model input (Decision 16
item 2, option (c), compared on validation); the graph label is for analysis only and is never a model input.
Edges of validation / test graphs are never used in training (leakage rule; graph-level split).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import io
from pathlib import Path
import tomllib
from typing import Any
import urllib.request
import zipfile

import networkx as nx
import numpy as np

from hypstab.collection.config import GraphSplitSection
from hypstab.collection.data import GraphSplit, split_graphs
from hypstab.config import ConfigError, RunSection, _build, _toml_value, config_to_dict


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ProteinsDataSection:
    source_url: str
    archive_sha256: str
    archive_member: str
    cache_dir: str
    max_nodes_exclusive: int
    expected_total_graphs: int
    expected_kept_graphs: int

    def validate(self) -> None:
        if not self.source_url.startswith("https://"):
            raise ConfigError("data.source_url must be an https URL")
        if len(self.archive_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.archive_sha256):
            raise ConfigError("data.archive_sha256 must be 64 lower-case hex characters")
        if not self.archive_member or not self.cache_dir:
            raise ConfigError("data.archive_member and data.cache_dir must not be empty")
        if self.max_nodes_exclusive < 2:
            raise ConfigError(f"data.max_nodes_exclusive must be >= 2, got {self.max_nodes_exclusive}")
        if not 1 <= self.expected_kept_graphs <= self.expected_total_graphs:
            raise ConfigError("data: need 1 <= expected_kept_graphs <= expected_total_graphs")


@dataclass(frozen=True)
class ProteinsConfig:
    run: RunSection
    data: ProteinsDataSection
    split: GraphSplitSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        total = self.split.train_graphs + self.split.validation_graphs + self.split.test_graphs
        if total != self.data.expected_kept_graphs:
            raise ConfigError(f"split graph counts sum to {total}, data.expected_kept_graphs = "
                              f"{self.data.expected_kept_graphs}")


def proteins_config_from_dict(raw: dict[str, Any]) -> ProteinsConfig:
    config = _build(ProteinsConfig, raw, prefix="")
    config.validate()
    return config


def load_proteins_config(path: str | Path) -> ProteinsConfig:
    with Path(path).open("rb") as handle:
        return proteins_config_from_dict(tomllib.load(handle))


def proteins_config_to_toml(config: ProteinsConfig) -> str:
    lines: list[str] = []
    for section, table in config_to_dict(config).items():
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- graphs


@dataclass(frozen=True)
class ProteinGraph:
    index: int                   # position in the UNFILTERED file (0 .. 1112), kept for traceability
    node_count: int
    edges: np.ndarray            # (m, 2) int64, source < target, sorted
    node_tags: np.ndarray        # (n,) int64 - possible model input (Decision 16 item 2, option (c))
    graph_label: int             # ANALYSIS ONLY, never a model input


class DatasetError(ValueError):
    """Raised when the source file is not what the config expects."""


def parse_gin_text(text: str) -> list[ProteinGraph]:
    """Parse a GIN-format text file into undirected graphs (checks symmetry, no self-loops / repeats)."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise DatasetError("empty dataset file")
    count = int(lines[0])
    pos = 1
    graphs: list[ProteinGraph] = []
    for g in range(count):
        n, label = (int(v) for v in lines[pos].split()[:2])
        pos += 1
        tags = np.empty(n, dtype=np.int64)
        arcs: set[tuple[int, int]] = set()
        for i in range(n):
            parts = lines[pos].split()
            pos += 1
            tags[i] = int(parts[0])
            k = int(parts[1])
            neighbours = [int(v) for v in parts[2:2 + k]]
            if len(neighbours) != k:
                raise DatasetError(f"graph {g} node {i}: expected {k} neighbours, got {len(neighbours)}")
            if len(set(neighbours)) != k:
                raise DatasetError(f"graph {g} node {i}: repeated neighbour")
            for j in neighbours:
                if j == i:
                    raise DatasetError(f"graph {g} node {i}: self-loop")
                if not 0 <= j < n:
                    raise DatasetError(f"graph {g} node {i}: neighbour {j} outside 0..{n - 1}")
                arcs.add((i, j))
        if any((j, i) not in arcs for (i, j) in arcs):
            raise DatasetError(f"graph {g}: neighbour lists are not symmetric")
        edges = np.array(sorted((i, j) for (i, j) in arcs if i < j), dtype=np.int64).reshape(-1, 2)
        graphs.append(ProteinGraph(index=g, node_count=n, edges=edges, node_tags=tags, graph_label=label))
    if pos != len(lines):
        raise DatasetError(f"{len(lines) - pos} unread line(s) after {count} graphs")
    return graphs


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_archive_member(archive: bytes, member: str, expected_sha256: str) -> str:
    """Check the archive's SHA-256 and return the text of one member."""
    digest = sha256_of(archive)
    if digest != expected_sha256:
        raise DatasetError(f"archive SHA-256 {digest} != expected {expected_sha256}")
    with zipfile.ZipFile(io.BytesIO(archive)) as handle:
        return handle.read(member).decode("utf-8")


def fetch_archive(section: ProteinsDataSection, repo_root: Path) -> bytes:
    """Archive bytes from the cache (``cache_dir`` relative to the repo root), downloading it once if missing."""
    cache = Path(section.cache_dir)
    if not cache.is_absolute():
        cache = repo_root / cache
    path = cache / Path(section.source_url).name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(section.source_url, timeout=300) as response:  # noqa: S310 (https only)
            data = response.read()
        if sha256_of(data) != section.archive_sha256:
            raise DatasetError(f"downloaded archive SHA-256 {sha256_of(data)} != {section.archive_sha256}")
        path.write_bytes(data)
    return path.read_bytes()


def load_proteins(section: ProteinsDataSection, repo_root: Path) -> list[ProteinGraph]:
    """All graphs of the source file (unfiltered), checked against the expected count."""
    text = read_archive_member(fetch_archive(section, repo_root), section.archive_member, section.archive_sha256)
    graphs = parse_gin_text(text)
    if len(graphs) != section.expected_total_graphs:
        raise DatasetError(f"{len(graphs)} graphs, expected {section.expected_total_graphs}")
    return graphs


def filter_by_size(graphs: list[ProteinGraph], max_nodes_exclusive: int) -> tuple[list[ProteinGraph], list[int]]:
    """Keep graphs with node_count < max_nodes_exclusive (upstream rule). Returns (kept, excluded indices)."""
    kept = [g for g in graphs if g.node_count < max_nodes_exclusive]
    excluded = [g.index for g in graphs if g.node_count >= max_nodes_exclusive]
    return kept, excluded


def prepare_proteins(config: ProteinsConfig, repo_root: Path) -> tuple[list[ProteinGraph], list[int], GraphSplit]:
    """Load, filter and split. The split indexes positions in the KEPT list (0 .. kept - 1)."""
    graphs = load_proteins(config.data, repo_root)
    kept, excluded = filter_by_size(graphs, config.data.max_nodes_exclusive)
    if len(kept) != config.data.expected_kept_graphs:
        raise DatasetError(f"{len(kept)} graphs kept, expected {config.data.expected_kept_graphs}")
    return kept, excluded, split_graphs(len(kept), config.split)


# --------------------------------------------------------------------------- summary / saving


def graph_structure(graph: ProteinGraph) -> tuple[int, int]:
    """(connected components, isolated nodes)."""
    nxg = nx.Graph()
    nxg.add_nodes_from(range(graph.node_count))
    nxg.add_edges_from(graph.edges.tolist())
    isolated = sum(1 for _, d in nxg.degree() if d == 0)
    return nx.number_connected_components(nxg), isolated


def _stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "min": float(values.min()), "median": float(np.median(values)),
            "max": float(values.max())}


def proteins_summary(all_graphs: list[ProteinGraph], kept: list[ProteinGraph], split: GraphSplit,
                     damage_fraction: float = 0.3) -> dict:
    """Descriptive numbers for the book and for the planning checks (filter bias, small graphs)."""
    kept_index = {g.index for g in kept}
    removed = [g for g in all_graphs if g.index not in kept_index]
    structure = np.array([graph_structure(g) for g in kept])
    edges = np.array([len(g.edges) for g in kept])
    tags = np.concatenate([g.node_tags for g in kept])
    tag_values, tag_counts = np.unique(tags, return_counts=True)

    def labels(gs: list[ProteinGraph]) -> dict:
        values, counts = np.unique([g.graph_label for g in gs], return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(values, counts)}

    parts = {}
    for name in ("train", "validation", "test"):
        members = [kept[i] for i in getattr(split, name)]
        parts[name] = {"graphs": len(members), "nodes": _stats([g.node_count for g in members]),
                       "graph_labels": labels(members)}
    return {
        "unfiltered": {"graphs": len(all_graphs), "nodes": _stats([g.node_count for g in all_graphs]),
                       "undirected_edges": _stats([len(g.edges) for g in all_graphs]),
                       "graph_labels": labels(all_graphs)},
        "excluded_by_size": {"graphs": len(removed), "graph_labels": labels(removed) if removed else {},
                             "nodes": _stats([g.node_count for g in removed]) if removed else {}},
        "kept": {"graphs": len(kept), "nodes": _stats([g.node_count for g in kept]),
                 "undirected_edges": _stats(edges), "graph_labels": labels(kept),
                 "node_tags": {str(int(v)): int(c) for v, c in zip(tag_values, tag_counts)},
                 "disconnected_graphs": int((structure[:, 0] > 1).sum()),
                 "max_components": int(structure[:, 0].max()),
                 "graphs_with_isolated_nodes": int((structure[:, 1] > 0).sum()),
                 # Decision 16 item 3: a graph is excluded from damage if round(fraction * edges) < 1
                 "graphs_without_a_removable_edge": int((np.round(damage_fraction * edges) < 1).sum())},
        "split": parts,
    }


def save_proteins(path: str | Path, kept: list[ProteinGraph], excluded: list[int], split: GraphSplit) -> None:
    counts = np.array([len(g.edges) for g in kept], dtype=np.int64)
    np.savez_compressed(
        path,
        source_index=np.array([g.index for g in kept], dtype=np.int64),
        node_counts=np.array([g.node_count for g in kept], dtype=np.int64),
        edge_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        edges=np.concatenate([g.edges for g in kept]).astype(np.int64),
        node_tags=np.concatenate([g.node_tags for g in kept]).astype(np.int64),
        graph_labels=np.array([g.graph_label for g in kept], dtype=np.int64),
        excluded_source_index=np.array(excluded, dtype=np.int64),
        train=split.train, validation=split.validation, test=split.test,
    )


def load_saved_proteins(path: str | Path) -> tuple[list[ProteinGraph], list[int], GraphSplit]:
    with np.load(path) as data:
        node_counts = data["node_counts"]
        offsets = data["edge_offsets"]
        node_offsets = np.concatenate([[0], np.cumsum(node_counts)])
        kept = [
            ProteinGraph(index=int(data["source_index"][g]), node_count=int(node_counts[g]),
                         edges=data["edges"][offsets[g]:offsets[g + 1]].copy(),
                         node_tags=data["node_tags"][node_offsets[g]:node_offsets[g + 1]].copy(),
                         graph_label=int(data["graph_labels"][g]))
            for g in range(len(node_counts))
        ]
        excluded = [int(v) for v in data["excluded_source_index"]]
        split = GraphSplit(train=data["train"].copy(), validation=data["validation"].copy(),
                           test=data["test"].copy())
    return kept, excluded, split
