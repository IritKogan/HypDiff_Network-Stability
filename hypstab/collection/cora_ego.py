"""Cora as a collection of ego networks (students 2026-12-09; source: the HypDiff paper's "Ego" dataset).

The HypDiff paper (section 4.1) builds its graph-generation dataset "Ego" from 3-hop ego networks of the PubMed
citation network (|V| <= 20). We build the same kind of collection from Cora, STRUCTURE ONLY: this module reads
the citation edges and never the bag-of-words features (the students excluded the text features).

Ego network of a centre node v = the nodes within `radius` hops of v (edges undirected) and every edge of the
graph among them (induced subgraph). Kept if min_nodes <= n <= max_nodes, floor(damage_fraction * m) >= 1 (at
least one edge can be removed) and the graph is not complete (as PROTEINS: in a complete graph the removed edge
is the only empty pair, so every repair returns it). Ego networks with the SAME node set (different centres)
are kept once.

Leakage-free split over NODES (Claude's proposal, approved 2026-12-09):
1. candidates = all ego networks of the full Cora graph (after the rules above and de-duplication);
2. test graphs = the first `test_graphs` candidates in a seeded random order (test graphs may share nodes with
   each other: that is not leakage, only correlation between test graphs);
3. validation graphs = the next candidates (same order) that share NO node with any test graph;
4. every node of a test or validation graph is deleted from Cora;
5. training graphs = the ego networks of the REMAINING graph (same rules, de-duplicated).
No training graph contains a test / validation node, so no test / validation pair - edge or non-edge - can appear
in training (checked by `leakage_audit`). Price: deleting nodes makes some neighbourhoods smaller, so many training
graphs are "truncated" - real edges of Cora, but not the ego network the same centre has in the full graph.
`EgoGraph.unchanged` marks the training graphs that are identical to their full-graph ego network.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
import tomllib
from typing import Any

import networkx as nx
import numpy as np

from hypstab.collection.realism import realism
from hypstab.config import ConfigError, RunSection, _build, _toml_value, config_to_dict


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class CoraEgoDataSection:
    dataset: str                 # "Cora" (Planetoid)
    root: str
    download: bool
    expected_nodes: int
    expected_edges: int          # undirected, self-loops removed

    def validate(self) -> None:
        if self.dataset != "Cora":
            raise ConfigError(f"data.dataset must be 'Cora', got {self.dataset!r}")
        if self.expected_nodes < 2 or self.expected_edges < 1:
            raise ConfigError("data.expected_nodes must be >= 2 and data.expected_edges >= 1")


@dataclass(frozen=True)
class EgoSection:
    radius: int
    min_nodes: int
    max_nodes: int
    damage_fraction: float       # a graph is kept only if floor(damage_fraction * edges) >= 1
    exclude_complete_graphs: bool

    def validate(self) -> None:
        if self.radius < 1:
            raise ConfigError(f"ego.radius must be >= 1, got {self.radius}")
        if not 2 <= self.min_nodes <= self.max_nodes:
            raise ConfigError("ego: need 2 <= min_nodes <= max_nodes")
        if not 0.0 < self.damage_fraction < 1.0:
            raise ConfigError(f"ego.damage_fraction must be in (0, 1), got {self.damage_fraction}")


@dataclass(frozen=True)
class EgoSplitSection:
    seed: int
    test_graphs: int
    validation_graphs: int

    def validate(self) -> None:
        if self.seed < 0 or self.test_graphs < 1 or self.validation_graphs < 1:
            raise ConfigError("split: seed >= 0, test_graphs >= 1 and validation_graphs >= 1 required")


@dataclass(frozen=True)
class CoraEgoConfig:
    run: RunSection
    data: CoraEgoDataSection
    ego: EgoSection
    split: EgoSplitSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()


def cora_ego_config_from_dict(raw: dict[str, Any]) -> CoraEgoConfig:
    config = _build(CoraEgoConfig, raw, prefix="")
    config.validate()
    return config


def load_cora_ego_config(path: str | Path) -> CoraEgoConfig:
    with Path(path).open("rb") as handle:
        return cora_ego_config_from_dict(tomllib.load(handle))


def cora_ego_config_to_toml(config: CoraEgoConfig) -> str:
    lines: list[str] = []
    for section, table in config_to_dict(config).items():
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- source graph (edges only)


def load_cora_edges(section: CoraEgoDataSection) -> tuple[int, np.ndarray]:
    """(node count, (m, 2) undirected edges) of Planetoid Cora. The text features are NOT returned."""
    from hypstab.data.graph import load_planetoid

    graph = load_planetoid(section.dataset, section.root, section.download)
    # Node count from the class labels (one per node), so the feature matrix is not touched at all.
    return check_source(int(len(graph.class_labels)), graph.edges, section)


def load_edges_npz(path: str | Path, section: CoraEgoDataSection) -> tuple[int, np.ndarray]:
    """The same edges from a run's graph.npz (hypstab pipeline output; it holds edges and labels only)."""
    with np.load(path, allow_pickle=False) as data:
        edges = np.asarray(data["edges"], dtype=np.int64)
        node_count = int(data["class_labels"].shape[0])
    return check_source(node_count, edges, section)


def check_source(node_count: int, edges: np.ndarray, section: CoraEgoDataSection) -> tuple[int, np.ndarray]:
    edges = np.asarray(edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2 or (edges[:, 0] >= edges[:, 1]).any():
        raise ValueError("edges must be an (m, 2) array with source < target")
    if node_count != section.expected_nodes or len(edges) != section.expected_edges:
        raise ValueError(f"source graph has {node_count} nodes / {len(edges)} edges, config expects "
                         f"{section.expected_nodes} / {section.expected_edges}")
    return node_count, edges


# --------------------------------------------------------------------------- ego networks


@dataclass(frozen=True)
class EgoGraph:
    centre: int                  # Cora node id of the centre
    nodes: np.ndarray            # (n,) Cora node ids, sorted ascending; local node i = nodes[i]
    edges: np.ndarray            # (m, 2) LOCAL indices, source < target, sorted
    unchanged: bool              # True = identical to the centre's ego network in the FULL Cora graph

    @property
    def node_count(self) -> int:
        return int(len(self.nodes))

    def cora_edges(self) -> np.ndarray:
        """The edges as Cora node-id pairs (source < target)."""
        return np.sort(self.nodes[self.edges], axis=1) if len(self.edges) else np.zeros((0, 2), np.int64)

    def adjacency(self) -> np.ndarray:
        a = np.zeros((self.node_count, self.node_count))
        a[self.edges[:, 0], self.edges[:, 1]] = a[self.edges[:, 1], self.edges[:, 0]] = 1.0
        return a


def build_graph(node_count: int, edges: np.ndarray) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(node_count))
    graph.add_edges_from(map(tuple, np.asarray(edges).tolist()))
    return graph


def ego_node_set(graph: nx.Graph, centre: int, radius: int) -> frozenset[int]:
    return frozenset(nx.single_source_shortest_path_length(graph, centre, cutoff=radius))


def keep_ego(node_count: int, edge_count: int, section: EgoSection) -> bool:
    if not section.min_nodes <= node_count <= section.max_nodes:
        return False
    if int(np.floor(section.damage_fraction * edge_count + 1e-9)) < 1:
        return False
    if section.exclude_complete_graphs and edge_count == node_count * (node_count - 1) // 2:
        return False
    return True


def ego_networks(graph: nx.Graph, section: EgoSection, full_graph: nx.Graph | None = None) -> list[EgoGraph]:
    """Every kept ego network of `graph`, one per distinct node set (lowest centre id kept), in centre order.

    full_graph: the graph `unchanged` is judged against (default: `graph` itself, so every graph is unchanged).
    """
    reference = graph if full_graph is None else full_graph
    seen: set[frozenset[int]] = set()
    out: list[EgoGraph] = []
    for centre in sorted(graph.nodes):
        members = ego_node_set(graph, centre, section.radius)
        if members in seen:
            continue
        sub = graph.subgraph(members)
        if not keep_ego(len(members), sub.number_of_edges(), section):
            continue
        seen.add(members)
        nodes = np.array(sorted(members), dtype=np.int64)
        local = {int(v): i for i, v in enumerate(nodes)}
        pairs = sorted(tuple(sorted((local[u], local[v]))) for u, v in sub.edges)
        edges = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        unchanged = reference is graph or ego_node_set(reference, centre, section.radius) == members
        out.append(EgoGraph(centre=int(centre), nodes=nodes, edges=edges, unchanged=bool(unchanged)))
    return out


# --------------------------------------------------------------------------- split


@dataclass(frozen=True)
class EgoSplit:
    test: list[EgoGraph]
    validation: list[EgoGraph]
    train: list[EgoGraph]
    held_out_nodes: np.ndarray   # Cora ids of every test / validation node (deleted before building train)


class SplitError(ValueError):
    """Raised when the candidates cannot fill the requested test / validation sizes."""


def split_ego_networks(node_count: int, edges: np.ndarray, ego: EgoSection, split: EgoSplitSection) -> EgoSplit:
    full = build_graph(node_count, edges)
    candidates = ego_networks(full, ego)
    order = np.random.default_rng(split.seed).permutation(len(candidates))
    if len(candidates) < split.test_graphs:
        raise SplitError(f"{len(candidates)} candidates < test_graphs = {split.test_graphs}")
    test = [candidates[i] for i in order[:split.test_graphs]]
    test_nodes = set(np.concatenate([g.nodes for g in test]).tolist())
    validation: list[EgoGraph] = []
    for i in order[split.test_graphs:]:
        if len(validation) == split.validation_graphs:
            break
        if test_nodes.isdisjoint(candidates[i].nodes.tolist()):
            validation.append(candidates[i])
    if len(validation) < split.validation_graphs:
        raise SplitError(f"only {len(validation)} validation candidates share no node with the test graphs "
                         f"(requested {split.validation_graphs})")
    held_out = test_nodes | set(np.concatenate([g.nodes for g in validation]).tolist())
    remaining = full.copy()
    remaining.remove_nodes_from(held_out)
    train = ego_networks(remaining, ego, full_graph=full)
    return EgoSplit(test=test, validation=validation, train=train,
                    held_out_nodes=np.array(sorted(held_out), dtype=np.int64))


def leakage_audit(split: EgoSplit) -> dict[str, int]:
    """Counts that must all be 0 (see assert_no_leakage)."""
    def node_set(graphs):
        return set(np.concatenate([g.nodes for g in graphs]).tolist()) if graphs else set()

    def edge_set(graphs):
        return {tuple(e) for g in graphs for e in g.cora_edges().tolist()}

    def pair_set(graphs):  # every node pair inside a graph: edges AND non-edges (possible negatives)
        return {(int(a), int(b)) for g in graphs for i, a in enumerate(g.nodes) for b in g.nodes[i + 1:]}

    train_nodes, test_nodes, val_nodes = node_set(split.train), node_set(split.test), node_set(split.validation)
    train_pairs = pair_set(split.train)
    return {
        "train_test_shared_nodes": len(train_nodes & test_nodes),
        "train_validation_shared_nodes": len(train_nodes & val_nodes),
        "test_validation_shared_nodes": len(test_nodes & val_nodes),
        "test_edges_in_train": len(edge_set(split.test) & edge_set(split.train)),
        "validation_edges_in_train": len(edge_set(split.validation) & edge_set(split.train)),
        "test_pairs_in_train": len(pair_set(split.test) & train_pairs),
        "validation_pairs_in_train": len(pair_set(split.validation) & train_pairs),
        "train_nodes_held_out": len(train_nodes & set(split.held_out_nodes.tolist())),
    }


def assert_no_leakage(split: EgoSplit) -> dict[str, int]:
    audit = leakage_audit(split)
    bad = {k: v for k, v in audit.items() if v}
    if bad:
        raise AssertionError(f"leakage in the ego split: {bad}")
    return audit


# --------------------------------------------------------------------------- structure comparison


def _quantiles(values) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": float(values.mean()), "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "q95": float(q[4])}


def structure_summary(graphs: list[EgoGraph]) -> dict[str, Any]:
    """Size, edges, density, node degree and local clustering (pooled over every node of every graph)."""
    nodes = [g.node_count for g in graphs]
    edges = [len(g.edges) for g in graphs]
    density = [m / (n * (n - 1) / 2) for n, m in zip(nodes, edges)]
    degrees, clustering = [], []
    for g in graphs:
        a = g.adjacency()
        d = a.sum(axis=1)
        tri = np.diag(a @ a @ a) / 2.0
        possible = d * (d - 1) / 2.0
        degrees.extend(d.tolist())
        clustering.extend(np.divide(tri, possible, out=np.zeros_like(tri), where=possible > 0).tolist())
    return {"graphs": len(graphs), "nodes": _quantiles(nodes), "edges": _quantiles(edges),
            "density": _quantiles(density), "degree": _quantiles(degrees), "clustering": _quantiles(clustering)}


def compare_groups(reference: list[EgoGraph], other: list[EgoGraph]) -> dict[str, float]:
    """MMD^2 degree / clustering / spectre (HypDiff's measure, realism.py) between two groups of graphs."""
    return realism([g.adjacency() for g in reference], [g.adjacency() for g in other])


def group_overlap(graphs: list[EgoGraph]) -> dict[str, float]:
    """Overlap INSIDE one group (allowed, not leakage): graphs of a group may share nodes / edges, so they are
    not independent examples. node_slots = sum of graph sizes; distinct_nodes = size of their union."""
    if not graphs:
        return {"graphs": 0}
    node_sets = [set(g.nodes.tolist()) for g in graphs]
    edge_sets = [{tuple(e) for e in g.cora_edges().tolist()} for g in graphs]
    touching, max_jaccard = 0, []
    for i, s in enumerate(node_sets):
        others = [len(s & t) / len(s | t) for j, t in enumerate(node_sets) if j != i]
        best = max(others) if others else 0.0
        touching += best > 0
        max_jaccard.append(best)
    edge_slots = sum(len(e) for e in edge_sets)
    distinct_edges = len(set().union(*edge_sets))
    return {
        "graphs": len(graphs),
        "graphs_sharing_a_node_with_another": int(touching),
        "node_slots": int(sum(len(s) for s in node_sets)),
        "distinct_nodes": int(len(set().union(*node_sets))),
        "edge_slots": int(edge_slots),
        "distinct_edges": int(distinct_edges),
        "median_max_node_jaccard": float(np.median(max_jaccard)),
        "max_node_jaccard": float(np.max(max_jaccard)),
    }


def cross_overlap(graphs: list[EgoGraph], earlier: list[EgoGraph]) -> dict[str, int]:
    """How much a group overlaps an EARLIER group (e.g. the test graphs of a discarded split)."""
    nodes = set(np.concatenate([g.nodes for g in graphs]).tolist()) if graphs else set()
    old_nodes = set(np.concatenate([g.nodes for g in earlier]).tolist()) if earlier else set()
    edges = {tuple(e) for g in graphs for e in g.cora_edges().tolist()}
    old_edges = {tuple(e) for g in earlier for e in g.cora_edges().tolist()}
    old_sets = {frozenset(g.nodes.tolist()) for g in earlier}
    return {
        "graphs": len(graphs),
        "identical_graphs": int(sum(frozenset(g.nodes.tolist()) in old_sets for g in graphs)),
        "graphs_touching_earlier_nodes": int(sum(not old_nodes.isdisjoint(g.nodes.tolist()) for g in graphs)),
        "distinct_nodes": len(nodes),
        "shared_nodes": len(nodes & old_nodes),
        "distinct_edges": len(edges),
        "shared_edges": len(edges & old_edges),
    }


# --------------------------------------------------------------------------- saving


def save_split(path: str | Path, split: EgoSplit) -> None:
    """Node lists and edges per group (Cora ids); no features are stored."""
    arrays: dict[str, np.ndarray] = {"held_out_nodes": split.held_out_nodes}
    for name, graphs in (("test", split.test), ("validation", split.validation), ("train", split.train)):
        arrays[f"{name}_centres"] = np.array([g.centre for g in graphs], dtype=np.int64)
        arrays[f"{name}_unchanged"] = np.array([g.unchanged for g in graphs], dtype=bool)
        arrays[f"{name}_node_offsets"] = np.cumsum([0] + [g.node_count for g in graphs]).astype(np.int64)
        arrays[f"{name}_nodes"] = (np.concatenate([g.nodes for g in graphs]) if graphs
                                   else np.zeros(0, np.int64))
        arrays[f"{name}_edge_offsets"] = np.cumsum([0] + [len(g.edges) for g in graphs]).astype(np.int64)
        arrays[f"{name}_edges"] = (np.concatenate([g.edges for g in graphs]) if graphs
                                   else np.zeros((0, 2), np.int64))
    np.savez_compressed(path, **arrays)


def load_split(path: str | Path) -> EgoSplit:
    with np.load(path, allow_pickle=False) as data:
        groups = {}
        for name in ("test", "validation", "train"):
            no, eo = data[f"{name}_node_offsets"], data[f"{name}_edge_offsets"]
            groups[name] = [
                EgoGraph(centre=int(c), nodes=data[f"{name}_nodes"][no[i]:no[i + 1]].astype(np.int64),
                         edges=data[f"{name}_edges"][eo[i]:eo[i + 1]].astype(np.int64), unchanged=bool(u))
                for i, (c, u) in enumerate(zip(data[f"{name}_centres"], data[f"{name}_unchanged"]))]
        return EgoSplit(test=groups["test"], validation=groups["validation"], train=groups["train"],
                        held_out_nodes=data["held_out_nodes"].astype(np.int64))


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
