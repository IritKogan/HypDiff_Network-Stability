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

from hypstab.collection.config import CollectionDenoiserSection, CollectionDiffusionSection, FeaturesSection
from hypstab.collection.proteins import ProteinsCommunitySection
from hypstab.collection.realism import realism
from hypstab.config import (ConfigError, DecoderSection, EncoderSection, GeometrySection, RunSection, _build,
                            _toml_value, config_to_dict)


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
class CoraEgoEncoderValidationSection:
    """Encoder selection on the VALIDATION graphs. hidden_fraction = the PRIMARY task (early stopping and the
    choice); report_fractions = further shares, scored with the chosen epoch's model (reported only). Every variant
    and replicate is scored on the same hidden edges / non-edges: they are drawn from task_seed, not the encoder
    seed."""
    hidden_fraction: float
    report_fractions: tuple[float, ...]
    task_seed: int

    def validate(self) -> None:
        for value in (self.hidden_fraction,) + self.report_fractions:
            if not 0.0 < value < 1.0:
                raise ConfigError(f"encoder_validation fractions must be in (0, 1), got {value}")
        if self.hidden_fraction in self.report_fractions or len(set(self.report_fractions)) != len(self.report_fractions):
            raise ConfigError("encoder_validation.report_fractions must be distinct and not repeat hidden_fraction")
        if self.task_seed < 0:
            raise ConfigError("encoder_validation.task_seed must be >= 0")


SWEEP_MODES = ("laplacian_degree", "laplacian_degree_centre")


@dataclass(frozen=True)
class CoraEgoEncoderSweepSection:
    feature_modes: tuple[str, ...]
    pe_dims: tuple[int, ...]
    replicates: int
    finalists: int
    bootstrap_samples: int       # graph-level bootstrap of the validation AUCs (uncertainty, reported)
    bootstrap_seed: int

    def validate(self) -> None:
        if self.bootstrap_samples < 100 or self.bootstrap_seed < 0:
            raise ConfigError("encoder_sweep.bootstrap_samples must be >= 100 and bootstrap_seed >= 0")
        if not self.feature_modes or not self.pe_dims:
            raise ConfigError("encoder_sweep.feature_modes and pe_dims must not be empty")
        if len(set(self.feature_modes)) != len(self.feature_modes) or len(set(self.pe_dims)) != len(self.pe_dims):
            raise ConfigError("encoder_sweep.feature_modes / pe_dims must not repeat")
        for mode in self.feature_modes:
            if mode not in SWEEP_MODES:
                raise ConfigError(f"encoder_sweep.feature_modes: {mode!r} not in {SWEEP_MODES}")
        if any(d < 1 for d in self.pe_dims) or self.replicates < 1:
            raise ConfigError("encoder_sweep.pe_dims must be >= 1 and replicates >= 1")
        if not 1 <= self.finalists <= len(self.feature_modes) * len(self.pe_dims):
            raise ConfigError("encoder_sweep.finalists must be between 1 and the number of variants")


@dataclass(frozen=True)
class KCheckSection:
    """Diagnostic check of the number of communities k WITHOUT a denoiser (students 2026-12-09 22:48): on VALIDATION
    ego networks only, damaged by `attack` at `damage_fraction` in `series` independent series; clamp_only per k
    candidate vs the encoder without clamp and the rule baselines on the same damages and the same m. Diagnostic:
    k is NOT chosen from this check alone."""
    damage_fraction: float
    attack: str
    series: int
    perturbation_seed: int
    bootstrap_samples: int
    bootstrap_seed: int

    def validate(self) -> None:
        if not 0.0 < self.damage_fraction < 1.0:
            raise ConfigError("k_check.damage_fraction must be in (0, 1)")
        if self.attack not in ("random", "targeted_weighted"):
            raise ConfigError(f"k_check.attack must be random or targeted_weighted, got {self.attack!r}")
        if self.series < 1 or self.perturbation_seed < 0 or self.bootstrap_seed < 0 or self.bootstrap_samples < 100:
            raise ConfigError("k_check: series >= 1, seeds >= 0, bootstrap_samples >= 100")


@dataclass(frozen=True)
class DenoiserTrainingSection:
    """Stopping rule, checkpoints and size groups for the denoisers (hypstab/collection/cora_ego_denoiser.py)."""
    holdout_fraction: float      # share of TRAIN ego networks held out for the stopping rule (never trained on)
    holdout_draws: int           # fixed (t, noise) draws per hold-out graph
    eval_every: int
    patience: int
    checkpoint_every: int
    size_buckets: int
    seed: int

    def validate(self) -> None:
        if not 0.0 < self.holdout_fraction < 0.5:
            raise ConfigError("denoiser_training.holdout_fraction must be in (0, 0.5)")
        if min(self.holdout_draws, self.eval_every, self.patience, self.checkpoint_every, self.size_buckets) < 1:
            raise ConfigError("denoiser_training: draws, eval_every, patience, checkpoint_every, size_buckets >= 1")
        if self.patience < self.eval_every or self.seed < 0:
            raise ConfigError("denoiser_training.patience must be >= eval_every and seed >= 0")


@dataclass(frozen=True)
class CoraEgoSelectionSection:
    """Validation protocol for the diffusion pilot (students 2026-12-09 23:02); used by the selection stage."""
    search_series: int           # series 0 .. search_series - 1 = the k-check damages (k_check seeds)
    confirmation_series: int     # the NEXT series, fixed now, used only for the chosen setting(s)
    reconstructions: int
    repair_seed: int
    t_star_candidates: tuple[int, ...]
    excess_similarity_max: float
    gumbel_temperatures: tuple[float, ...]
    possible_repairs_cap: int
    mmd_repair_index: int
    bootstrap_samples: int
    bootstrap_seed: int

    def validate(self) -> None:
        if self.search_series < 1 or self.confirmation_series < 1 or self.reconstructions < 2:
            raise ConfigError("selection: search / confirmation series >= 1, reconstructions >= 2")
        if not self.t_star_candidates or len(set(self.t_star_candidates)) != len(self.t_star_candidates):
            raise ConfigError("selection.t_star_candidates must be distinct and non-empty")
        if not 0.0 < self.excess_similarity_max < 1.0:
            raise ConfigError("selection.excess_similarity_max must be in (0, 1)")
        if not self.gumbel_temperatures or any(t <= 0 for t in self.gumbel_temperatures):
            raise ConfigError("selection.gumbel_temperatures must be positive")
        if not 0 <= self.mmd_repair_index < self.reconstructions:
            raise ConfigError("selection.mmd_repair_index must be a repair index")
        if self.possible_repairs_cap < 1 or self.bootstrap_samples < 100 or min(self.repair_seed,
                                                                                 self.bootstrap_seed) < 0:
            raise ConfigError("selection: possible_repairs_cap >= 1, bootstrap_samples >= 100, seeds >= 0")


@dataclass(frozen=True)
class CoraEgoConfig:
    run: RunSection
    data: CoraEgoDataSection
    ego: EgoSection
    split: EgoSplitSection
    geometry: GeometrySection
    features: FeaturesSection
    encoder: EncoderSection
    encoder_validation: CoraEgoEncoderValidationSection
    decoder: DecoderSection
    encoder_sweep: CoraEgoEncoderSweepSection
    community: "ProteinsCommunitySection"
    k_check: KCheckSection
    diffusion: CollectionDiffusionSection
    denoiser: CollectionDenoiserSection
    denoiser_training: DenoiserTrainingSection
    selection: CoraEgoSelectionSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        if self.features.mode not in SWEEP_MODES or self.features.tag_count != 0:
            raise ConfigError("features: mode must be laplacian_degree / laplacian_degree_centre and tag_count 0 "
                              "(Cora: structure only, no node tags, no text)")
        if "gcn" in self.denoiser.architectures:
            raise ConfigError("denoiser.architectures: gcn is not used on graphs of different sizes")
        if any(t >= self.diffusion.timesteps for t in self.selection.t_star_candidates):
            raise ConfigError("selection.t_star_candidates must be < diffusion.timesteps")
        if self.encoder.edge_drop_mode != "none":
            raise ConfigError("encoder.edge_drop_mode must be 'none' (Decision 15: the encoder is not trained for "
                              "the recovery task)")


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


# --------------------------------------------------------------------------- encoder inputs


@dataclass(frozen=True)
class EgoCollectionGraph:
    """An ego network in the form the collection encoder takes (hypstab/collection/encoder.py): local node ids,
    `centre` = the LOCAL index of the ego centre (feature mode laplacian_degree_centre). No text features."""
    index: int                   # position inside its group (seeds the validation task)
    node_count: int
    edges: np.ndarray
    centre: int


def to_collection_graphs(graphs: list[EgoGraph]) -> list[EgoCollectionGraph]:
    out = []
    for position, g in enumerate(graphs):
        centre = int(np.searchsorted(g.nodes, g.centre))
        if centre >= g.node_count or g.nodes[centre] != g.centre:
            raise ValueError(f"centre {g.centre} is not a node of its ego network")
        out.append(EgoCollectionGraph(index=position, node_count=g.node_count, edges=g.edges, centre=centre))
    return out


def variant_config(config: CoraEgoConfig, mode: str, pe_dim: int, replicate: int) -> CoraEgoConfig:
    """One sweep variant: features + encoder seed changed; the validation task seed is NOT changed."""
    from dataclasses import replace

    from hypstab.collection.proteins import replicate_seed

    return replace(config, features=replace(config.features, mode=mode, pe_dim=pe_dim),
                   encoder=replace(config.encoder, seed=replicate_seed(config.encoder.seed, replicate)))


def variant_name(mode: str, pe_dim: int, replicate: int) -> str:
    short = {"laplacian_degree": "lap", "laplacian_degree_centre": "lap_centre"}[mode]
    return f"{short}_pe{pe_dim}_r{replicate}"


PairScores = list[tuple[np.ndarray, np.ndarray]]     # per graph: (scores of hidden edges, scores of non-edges)

REFERENCE_NAMES = ("common_neighbours", "adamic_adar", "spectral", "centre", "centre_disconnected", "degree_sum")


def encoder_pair_scores(model, graphs: list[EgoCollectionGraph], hidden_fraction: float, task_seed: int,
                        config: CoraEgoConfig, device) -> PairScores:
    """Decoder logits of the hidden edges and of the non-edges, per graph; features and adjacency from the visible
    edges only (the same task as early stopping: encoder.validation_task)."""
    import torch

    from hypstab.collection.encoder import build_batch, validation_task

    tasks = [validation_task(g, hidden_fraction, task_seed) for g in graphs]
    batch = build_batch(graphs, [t[0] for t in tasks], config.features.mode, config.encoder.adjacency_norm, device,
                        config.features.pe_dim, config.features.tag_count)
    model.eval()
    out: PairScores = []
    with torch.no_grad():
        embeddings = model.encode(batch.features, batch.adjacency)
        for i, (_, hidden, negatives) in enumerate(tasks):
            scores = [model.edge_logits(embeddings, torch.as_tensor(batch.global_pairs(i, p), device=device))
                      .cpu().numpy().astype(np.float64) for p in (hidden, negatives)]
            out.append((scores[0], scores[1]))
    return out


RULE_NAMES = ("common_neighbours", "adamic_adar", "centre", "centre_disconnected", "degree_sum")


def rule_scores(visible: np.ndarray, node_count: int, centre: int, pairs: np.ndarray) -> dict[str, np.ndarray]:
    """Scores of `pairs` from the VISIBLE edges only (no learning, never model inputs): common neighbours,
    Adamic-Adar, "centre" (1 if the pair touches the ego centre), "centre_disconnected" (1 if the pair = centre + a
    node with no path to the centre) and "degree_sum" (degree(u) + degree(v))."""
    from scipy.sparse.csgraph import connected_components

    n = node_count
    visible = np.asarray(visible, dtype=np.int64).reshape(-1, 2)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    adjacency = np.zeros((n, n))
    adjacency[visible[:, 0], visible[:, 1]] = adjacency[visible[:, 1], visible[:, 0]] = 1.0
    degree = adjacency.sum(axis=1)
    weight = np.where(degree > 1, 1.0 / np.log(np.maximum(degree, 2.0)), 0.0)
    is_centre = (np.arange(n) == centre).astype(float)
    _, component = connected_components(adjacency, directed=False)
    cut_off = (component != component[centre]).astype(float)
    u, v = pairs[:, 0], pairs[:, 1]
    return {"common_neighbours": (adjacency @ adjacency)[u, v],
            "adamic_adar": (adjacency @ (weight[:, None] * adjacency))[u, v],
            "centre": np.maximum(is_centre[u], is_centre[v]),
            "centre_disconnected": np.maximum(is_centre[u] * cut_off[v], cut_off[u] * is_centre[v]),
            "degree_sum": degree[u] + degree[v]}


def reference_pair_scores(graphs: list[EgoCollectionGraph], hidden_fraction: float, task_seed: int,
                          spectral_dim: int = 4) -> dict[str, PairScores]:
    """Simple scores on the SAME pairs as the encoder, from the visible edges only (never model inputs):
    common neighbours, Adamic-Adar, spectral (cosine of eigenvectors 2 .. spectral_dim + 1, zero-padded; as PROTEINS)
    and the rule_scores ("centre" [students 2026-12-09 19:13], "centre_disconnected" [19:23], "degree_sum" [22:23,
    after an EXPLORATORY check by the second chat]). Their many tied scores are handled by the AUC's tie rule (a tie
    counts one half: hypstab.metrics.roc_auc), never by node order."""
    from hypstab.collection.data import padded_laplacian_eigenvectors
    from hypstab.collection.encoder import validation_task

    out: dict[str, PairScores] = {name: [] for name in REFERENCE_NAMES}
    for graph in graphs:
        visible, hidden, negatives = validation_task(graph, hidden_fraction, task_seed)
        n = graph.node_count
        spectral = padded_laplacian_eigenvectors(visible, n, spectral_dim)
        spectral = spectral / (np.linalg.norm(spectral, axis=1, keepdims=True) + 1e-12)
        both = np.concatenate([hidden, negatives])
        rules = rule_scores(visible, n, graph.centre, both)
        rules["spectral"] = (spectral @ spectral.T)[both[:, 0], both[:, 1]]   # matrix form, as the sweep / PROTEINS
                                                                               # (float ties: keep identical)
        for name in REFERENCE_NAMES:
            out[name].append((rules[name][:len(hidden)], rules[name][len(hidden):]))
    return out


def save_pair_scores(path: str | Path, by_fraction: dict[float, PairScores]) -> None:
    arrays = {}
    for fraction, scores in by_fraction.items():
        for kind, k in (("hidden", 0), ("non_edges", 1)):
            arrays[f"{fraction}_{kind}"] = np.concatenate([s[k] for s in scores])
            arrays[f"{fraction}_{kind}_offsets"] = np.cumsum([0] + [len(s[k]) for s in scores]).astype(np.int64)
    np.savez_compressed(path, **arrays)


def load_pair_scores(path: str | Path, fractions) -> dict[float, PairScores]:
    out = {}
    with np.load(path, allow_pickle=False) as data:
        for fraction in fractions:
            parts = []
            for kind in ("hidden", "non_edges"):
                values, offsets = data[f"{fraction}_{kind}"], data[f"{fraction}_{kind}_offsets"]
                parts.append([values[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)])
            out[fraction] = list(zip(parts[0], parts[1]))
    return out


def pooled_auc(scores: PairScores, graphs: np.ndarray | None = None) -> float:
    """AUC of all hidden edges vs all non-edges pooled over graphs (optionally a resample of graph positions)."""
    from hypstab.metrics import roc_auc

    picks = range(len(scores)) if graphs is None else graphs
    return roc_auc(np.concatenate([scores[i][0] for i in picks]), np.concatenate([scores[i][1] for i in picks]))


def within_graph_auc(scores: PairScores, graphs: np.ndarray | None = None) -> float:
    """Mean over graphs of each graph's own AUC (hidden edges vs its non-edges): the repair ranks pairs INSIDE one
    graph, so this is the closer measure; the pooled AUC also compares scores across graphs."""
    from hypstab.metrics import roc_auc

    picks = range(len(scores)) if graphs is None else graphs
    return float(np.mean([roc_auc(scores[i][0], scores[i][1]) for i in picks]))


def bootstrap_aucs(methods: dict[str, PairScores], compare_to: tuple[str, ...], samples: int,
                   seed: int) -> dict[str, Any]:
    """Graph-level bootstrap (all methods on the SAME resamples of validation graphs): per method the pooled AUC with
    a 95% percentile interval, and per method the paired difference to each method in `compare_to`.
    Caveat: validation graphs may share nodes, so they are not fully independent; the interval is optimistic."""
    names = list(methods)
    graph_count = len(next(iter(methods.values())))
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(samples) for name in names}
    within = {name: np.empty(samples) for name in names}
    for b in range(samples):
        picks = rng.integers(0, graph_count, size=graph_count)
        for name in names:
            draws[name][b] = pooled_auc(methods[name], picks)
            within[name][b] = within_graph_auc(methods[name], picks)

    def interval(values):
        lo, hi = np.quantile(values, [0.025, 0.975])
        return [float(lo), float(hi)]

    out: dict[str, Any] = {"samples": samples, "graphs": graph_count, "auc": {}, "difference": {},
                           "within_graph_auc": {}, "within_graph_difference": {}}
    for name in names:
        out["auc"][name] = {"value": pooled_auc(methods[name]), "ci95": interval(draws[name])}
        out["within_graph_auc"][name] = {"value": within_graph_auc(methods[name]), "ci95": interval(within[name])}
        for other in compare_to:
            if other != name and other in methods:
                out["difference"][f"{name} - {other}"] = {
                    "value": out["auc"][name]["value"] - pooled_auc(methods[other]),
                    "ci95": interval(draws[name] - draws[other])}
                out["within_graph_difference"][f"{name} - {other}"] = {
                    "value": out["within_graph_auc"][name]["value"] - within_graph_auc(methods[other]),
                    "ci95": interval(within[name] - within[other])}
    return out


# --------------------------------------------------------------------------- k check (diagnostic)


def k_candidates(section: "ProteinsCommunitySection") -> list[tuple[str, str, int]]:
    """(name, rule, value): per_size s -> k = max(1, floor(n / s + 0.5)) (rounds halves UP, not Python's round);
    fixed v -> k = min(v, n). Formula: hypstab.collection.diffusion.community_count."""
    return ([(f"s{v}", "per_size", v) for v in section.per_size_candidates]
            + [(f"k{v}fixed", "fixed", v) for v in section.fixed_candidates])


def expected_return(scores: np.ndarray, is_removed: np.ndarray, m: int) -> float:
    """Expected number of removed edges among the m best-scored candidates when TIES ARE BROKEN UNIFORMLY AT RANDOM
    (exact, no draw, never node order): whole score groups above the cut count fully; the group that straddles the
    cut contributes (slots left) x (its share of removed edges)."""
    scores = np.asarray(scores, dtype=float)
    is_removed = np.asarray(is_removed, dtype=bool)
    if not 0 <= m <= len(scores):
        raise ValueError("m must be between 0 and the number of candidates")
    hits, left = 0.0, m
    for value in np.unique(scores)[::-1]:
        if left == 0:
            break
        group = scores == value
        size = int(group.sum())
        true = int(is_removed[group].sum())
        take = min(size, left)
        hits += true * take / size
        left -= take
    return hits


def damage_diagnostics(visible: np.ndarray, node_count: int) -> dict[str, int]:
    """How the damaged graph fell apart: connected components, isolated nodes, largest component."""
    from scipy.sparse.csgraph import connected_components

    visible = np.asarray(visible, dtype=np.int64).reshape(-1, 2)
    adjacency = np.zeros((node_count, node_count))
    adjacency[visible[:, 0], visible[:, 1]] = adjacency[visible[:, 1], visible[:, 0]] = 1.0
    count, labels = connected_components(adjacency, directed=False)
    return {"components": int(count), "isolated_nodes": int((adjacency.sum(axis=1) == 0).sum()),
            "largest_component": int(np.bincount(labels).max())}


def community_diagnostics(embeddings, latent, k: int, decimals: int = 6) -> dict[str, int]:
    """distinct_points = distinct encoder points (rounded to `decimals`); used = communities that received a node;
    empty = k - used; degenerate = every node on its centre (graph_latent's DEGENERATE_STD branch: x0 set to 0)."""
    import torch

    points = np.round(embeddings.detach().cpu().double().numpy(), decimals)
    distinct = int(len(np.unique(points, axis=0)))
    used = int(len(torch.unique(latent.labels)))
    degenerate = bool(torch.count_nonzero(latent.x0) == 0)
    return {"k": int(k), "distinct_points": distinct, "used_communities": used, "empty_communities": int(k - used),
            "k_above_distinct_points": int(k > distinct), "degenerate": int(degenerate)}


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
