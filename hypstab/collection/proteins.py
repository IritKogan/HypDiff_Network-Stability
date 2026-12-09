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

from hypstab.collection.config import (
    CollectionDenoiserSection,
    CollectionDiffusionSection,
    PerturbationSection,
    RepairSection,
    EncoderValidationSection,
    FeaturesSection,
    GraphSplitSection,
    _unique_nonempty,
)
from hypstab.collection.data import GraphSplit, split_graphs
from hypstab.config import (
    ConfigError,
    DecoderSection,
    EncoderSection,
    GeometrySection,
    RunSection,
    _build,
    _toml_value,
    config_to_dict,
)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class ProteinsDataSection:
    source_url: str
    archive_sha256: str
    archive_member: str
    cache_dir: str
    max_nodes_exclusive: int
    exclude_complete_graphs: bool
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
class EncoderSweepSection:
    """Decision 16 item 2: encoder-only comparison of node features on the VALIDATION graphs."""
    feature_modes: tuple[str, ...]
    pe_dims: tuple[int, ...]
    replicates: int              # seeds per FINALIST: replicate 0 = encoder.seed, r >= 1 derived (replicate_seed)
    finalists: int               # two stages: every variant once (replicate 0), then replicates 1 .. replicates - 1
                                 # only for the `finalists` best variants of stage 1 (students 2026-12-02)

    def validate(self) -> None:
        variants = len(self.feature_modes) * len(self.pe_dims)
        if not 1 <= self.finalists <= variants:
            raise ConfigError(f"encoder_sweep.finalists must be in [1, {variants}], got {self.finalists}")
        _unique_nonempty("encoder_sweep.feature_modes", self.feature_modes)
        _unique_nonempty("encoder_sweep.pe_dims", self.pe_dims)
        for mode in self.feature_modes:
            if mode not in ("laplacian_degree", "laplacian_degree_tags"):
                raise ConfigError(f"encoder_sweep.feature_modes: {mode!r} is not a Laplacian mode")
        if any(d < 1 for d in self.pe_dims) or self.replicates < 1:
            raise ConfigError("encoder_sweep.pe_dims must be >= 1 and replicates >= 1")


@dataclass(frozen=True)
class ProteinsCommunitySection:
    """Per-graph K-means communities (Decision 16 item 3). Candidate settings, compared on validation:
    k = max(1, floor(n / s + 0.5)) for s in per_size_candidates, and k = min(v, n) for v in fixed_candidates."""
    per_size_candidates: tuple[int, ...]
    fixed_candidates: tuple[int, ...]
    max_iter: int
    frechet_steps: int
    frechet_tol: float
    seed: int

    def validate(self) -> None:
        if not self.per_size_candidates and not self.fixed_candidates:
            raise ConfigError("community: at least one candidate setting is needed")
        for key in ("per_size_candidates", "fixed_candidates"):
            values = getattr(self, key)
            if len(set(values)) != len(values) or any(v < 1 for v in values):
                raise ConfigError(f"community.{key} must be distinct integers >= 1, got {list(values)}")
        for name in ("max_iter", "frechet_steps"):
            if getattr(self, name) < 1:
                raise ConfigError(f"community.{name} must be >= 1")
        if not self.frechet_tol > 0 or self.seed < 0:
            raise ConfigError("community.frechet_tol must be > 0 and community.seed >= 0")


@dataclass(frozen=True)
class ProteinsSelectionSection:
    """Validation selection (Decision 16 items 5-6; students 2026-12-02)."""
    validation_graphs: int           # first n validation graphs (all 103)
    series: int                      # damage series per validation graph
    damage_fraction: float           # the single damage level (30%)
    reconstructions: int             # repairs per damaged graph (K)
    graphs_per_batch: int            # damaged graphs repaired together (memory); same batches for every method
    excess_similarity_max: float     # diversity threshold on the mean EXCESS similarity (0 = random, 1 = identical)
    frequency_bins: tuple[int, ...]  # left edges of the "added in how many repairs" bins
    realism_repairs_per_graph: int   # repairs per damaged graph used for MMD (from the first)

    def validate(self) -> None:
        for name in ("validation_graphs", "series", "reconstructions", "graphs_per_batch",
                     "realism_repairs_per_graph"):
            if getattr(self, name) < 1:
                raise ConfigError(f"selection.{name} must be >= 1, got {getattr(self, name)}")
        if self.realism_repairs_per_graph > self.reconstructions:
            raise ConfigError("selection.realism_repairs_per_graph must be <= selection.reconstructions")
        if not 0 < self.damage_fraction < 1:
            raise ConfigError(f"selection.damage_fraction must be in (0, 1), got {self.damage_fraction}")
        if not 0 < self.excess_similarity_max <= 1:
            raise ConfigError("selection.excess_similarity_max must be in (0, 1]")
        bins = list(self.frequency_bins)
        if not bins or bins[0] != 0 or bins != sorted(set(bins)) or bins[-1] > self.reconstructions:
            raise ConfigError("selection.frequency_bins must start at 0, increase, and stay <= reconstructions")


@dataclass(frozen=True)
class ProteinsConfirmationSection:
    """Confirmation run of the uncertainty check (students 2026-12-03): NEW damage series on the same validation
    graphs, a few comparisons fixed in advance (scripts/proteins_confirm.py, hypstab/collection/confirmation.py)."""
    first_series: int                # first series id (stage A / the counts run used series 0 .. selection.series-1)
    series: int                      # new series per validation graph: ids first_series .. first_series + series - 1
    reference: str                   # the single predictor ("good forecaster"): its continuous score defines strata
    networks: tuple[str, ...]        # trained-network settings; networks[0] = PRIMARY comparison
    noise_twins: tuple[str, ...]     # matching noise-only settings (same community / t* / guidance / clip), same order
    strata: int                      # strata of the reference score (main analysis)
    sensitivity_strata: int          # finer strata, reported as a sensitivity analysis only
    bootstrap: int                   # bootstrap resamples of validation GRAPHS (all series of a graph together)
    bootstrap_seed: int
    confidence: float                # two-sided percentile interval

    def validate(self) -> None:
        if self.first_series < 0:
            raise ConfigError(f"confirmation.first_series must be >= 0, got {self.first_series}")
        for name in ("series", "strata", "sensitivity_strata", "bootstrap"):
            if getattr(self, name) < 1:
                raise ConfigError(f"confirmation.{name} must be >= 1, got {getattr(self, name)}")
        if not self.networks or len(self.networks) != len(self.noise_twins):
            raise ConfigError("confirmation.networks and confirmation.noise_twins must be non-empty and equally long")
        names = [self.reference, *self.networks, *self.noise_twins]
        if len(set(names)) != len(names):
            raise ConfigError("confirmation: reference, networks and noise_twins must be distinct settings")
        if not 0 < self.confidence < 1 or self.bootstrap_seed < 0:
            raise ConfigError("confirmation.confidence must be in (0, 1) and bootstrap_seed >= 0")

    @property
    def series_ids(self) -> tuple[int, ...]:
        return tuple(range(self.first_series, self.first_series + self.series))

    @property
    def settings(self) -> tuple[str, ...]:
        return (self.reference, *self.networks, *self.noise_twins)


@dataclass(frozen=True)
class ProteinsDiverseBaselineSection:
    """Diverse baseline WITHOUT diffusion + duplicate / calibration analysis (students 2026-12-03, after the
    confirmation run; scripts/proteins_diverse_baseline.py). K repairs per damaged graph from the reference's scores:
    add temperature x Gumbel noise to every candidate's score and keep the top m (0 = the reference itself; large =
    a random repair). The temperature is tuned on ``tuning_graphs`` validation graphs to match a network's mean excess
    similarity; the comparison uses the OTHER validation graphs only. Test graphs are never read."""
    tuning_graphs: int               # validation graphs used to tune the temperature (the rest = evaluation)
    split_seed: int
    temperatures: tuple[float, ...]  # candidate temperatures, in score (logit) units
    noise_seed: int                  # Gumbel noise per (graph, series): the same for every temperature
    calibration_bins: tuple[int, ...]  # left edges, in repairs out of K, of the calibration table

    def validate(self) -> None:
        if self.tuning_graphs < 1 or self.split_seed < 0 or self.noise_seed < 0:
            raise ConfigError("diverse_baseline.tuning_graphs must be >= 1 and the seeds >= 0")
        temps = list(self.temperatures)
        if not temps or temps != sorted(set(temps)) or temps[0] < 0:
            raise ConfigError("diverse_baseline.temperatures must be distinct, increasing and >= 0")
        bins = list(self.calibration_bins)
        if not bins or bins[0] != 0 or bins != sorted(set(bins)):
            raise ConfigError("diverse_baseline.calibration_bins must start at 0 and increase")


TEST_RUN_ATTACKS = ("random", "targeted_weighted")   # targeted_deterministic dropped (Decision 6, 2026-11-26)


@dataclass(frozen=True)
class ProteinsTestRunSection:
    """The first TEST run (Decision 16 item 7, settings fixed 2026-12-03 after validation, before any test graph is
    read; scripts/proteins_test_run.py). Every method repairs the SAME damaged test graphs: nested cumulative levels
    per series, the same noise seed per (series, batch) for every method and level (paired)."""
    reference: str                   # deterministic encoder predictor (clamp)
    primary: str                     # the diffusion setting reported as THE result
    consistency: tuple[str, ...]     # further diffusion settings, reported as consistency checks
    noise_twins: tuple[str, ...]     # noise-only twins of (primary, *consistency), same order
    damage_fractions: tuple[float, ...]   # nested cumulative levels
    series: int                      # damage series per test graph
    series_per_file: int             # series saved together (resume granularity)
    seed: int                        # repair noise seed
    baseline_temperature: float      # encoder + randomness baseline (diverse_baseline), tuned on validation
    baseline_seed: int
    random_seed: int                 # uniformly random repairs (sampled, not only the formula)
    realism_series: int              # MMD on the first repair of the first realism_series series of every graph
    smoke_graphs: int                # --smoke: this many VALIDATION graphs (never test graphs)
    smoke_series: int
    disk_safety_factor: float        # free space needed = projected size (measured in --smoke) x this factor
    attack: str                      # damage attack of this run ("random" = the first run, 1d588f7, where it was
                                     # hard-coded; "targeted_weighted" = its own stream, own output folder)

    def validate(self) -> None:
        if self.attack not in TEST_RUN_ATTACKS:
            raise ConfigError(f"test_run.attack must be one of {TEST_RUN_ATTACKS}, got {self.attack!r}")
        if len(self.noise_twins) != 1 + len(self.consistency):
            raise ConfigError("test_run.noise_twins must have one twin for primary and for each consistency setting")
        names = [self.reference, self.primary, *self.consistency, *self.noise_twins]
        if len(set(names)) != len(names):
            raise ConfigError("test_run: settings must be distinct")
        fr = list(self.damage_fractions)
        if not fr or fr != sorted(set(fr)) or not all(0 < f < 1 for f in fr):
            raise ConfigError("test_run.damage_fractions must be increasing and in (0, 1)")
        for name in ("series", "series_per_file", "realism_series", "smoke_graphs", "smoke_series"):
            if getattr(self, name) < 1:
                raise ConfigError(f"test_run.{name} must be >= 1, got {getattr(self, name)}")
        if self.realism_series > self.series:
            raise ConfigError("test_run.realism_series must be <= test_run.series")
        if self.baseline_temperature < 0 or self.disk_safety_factor < 1:
            raise ConfigError("test_run.baseline_temperature must be >= 0 and disk_safety_factor >= 1")

    @property
    def settings(self) -> tuple[str, ...]:
        return (self.reference, self.primary, *self.consistency, *self.noise_twins)

    @property
    def networks(self) -> tuple[str, ...]:
        return (self.primary, *self.consistency)


@dataclass(frozen=True)
class ProteinsGuidancePilotSection:
    """Guidance pilot on VALIDATION graphs (students 2026-12-07; scripts/proteins_guidance_pilot.py). The network and
    its noise-only twin at every guidance strength (strength 0 re-run on the same machine), on the confirmation run's
    damaged graphs (same series, batches and noise seeds). Development work AFTER the first test results were seen."""
    reference: str                   # deterministic predictor (clamp); also the source of the baseline
    network: str                     # the guidance-0 name of the diffusion setting; strengths replace its guidance
    twin: str                        # the guidance-0 name of its noise-only twin
    strengths: tuple[float, ...]     # must start with 0 (the unguided reference)
    first_series: int
    series: int
    baseline_temperature: float
    baseline_seed: int
    timing_graphs: int               # --time: validation graphs (the first batch is warm-up, not timed)

    def validate(self) -> None:
        st = list(self.strengths)
        if not st or st[0] != 0.0 or st != sorted(set(st)):
            raise ConfigError("guidance_pilot.strengths must start with 0 and increase")
        if self.first_series < 0 or self.series < 1 or self.timing_graphs < 2:
            raise ConfigError("guidance_pilot: first_series >= 0, series >= 1, timing_graphs >= 2")
        if self.baseline_temperature < 0 or self.baseline_seed < 0:
            raise ConfigError("guidance_pilot: baseline_temperature and baseline_seed must be >= 0")

    @property
    def series_ids(self) -> tuple[int, ...]:
        return tuple(range(self.first_series, self.first_series + self.series))


@dataclass(frozen=True)
class DenoiserBatchingSection:
    """Computation only (the loss and the one-step-per-epoch rule are unchanged): graphs sorted by size and cut
    into size_buckets groups, each padded only to its own largest graph (diffusion.train_generative_denoiser)."""
    size_buckets: int

    def validate(self) -> None:
        if self.size_buckets < 1:
            raise ConfigError(f"denoiser_batching.size_buckets must be >= 1, got {self.size_buckets}")


def community_settings(section: ProteinsCommunitySection) -> list[tuple[str, int]]:
    return ([("per_size", s) for s in section.per_size_candidates]
            + [("fixed", v) for v in section.fixed_candidates])


def community_setting_name(rule: str, value: int) -> str:
    return f"s{value}" if rule == "per_size" else f"k{value}"


def community_setting_tag(rule: str, value: int) -> int:
    """Number that replaces k in the denoiser seeds (different for every setting)."""
    return value if rule == "per_size" else 1000 + value


def denoiser_file_name(architecture: str, layers: int, rule: str, value: int) -> str:
    return f"{architecture}_L{layers}_{community_setting_name(rule, value)}"


@dataclass(frozen=True)
class ProteinsConfig:
    run: RunSection
    geometry: GeometrySection
    data: ProteinsDataSection
    split: GraphSplitSection
    features: FeaturesSection
    encoder: EncoderSection
    encoder_validation: EncoderValidationSection
    decoder: DecoderSection
    encoder_sweep: EncoderSweepSection
    community: ProteinsCommunitySection
    diffusion: CollectionDiffusionSection
    denoiser: CollectionDenoiserSection
    denoiser_batching: DenoiserBatchingSection
    perturbation: PerturbationSection
    repair: RepairSection
    selection: ProteinsSelectionSection
    confirmation: ProteinsConfirmationSection
    diverse_baseline: ProteinsDiverseBaselineSection
    test_run: ProteinsTestRunSection
    guidance_pilot: ProteinsGuidancePilotSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        total = self.split.train_graphs + self.split.validation_graphs + self.split.test_graphs
        if total != self.data.expected_kept_graphs:
            raise ConfigError(f"split graph counts sum to {total}, data.expected_kept_graphs = "
                              f"{self.data.expected_kept_graphs}")
        if self.encoder.edge_drop_mode != "none":
            raise ConfigError("encoder.edge_drop_mode must be 'none' (Decision 15 / 16 item 8)")
        if "laplacian_degree_tags" in self.encoder_sweep.feature_modes and self.features.tag_count < 1:
            raise ConfigError("encoder_sweep uses node tags: features.tag_count must be >= 1")
        if self.selection.validation_graphs > self.split.validation_graphs:
            raise ConfigError("selection.validation_graphs exceeds split.validation_graphs")
        if self.selection.damage_fraction not in self.perturbation.damage_fractions:
            raise ConfigError("selection.damage_fraction must be one of perturbation.damage_fractions")
        if self.confirmation.first_series < self.selection.series:
            raise ConfigError("confirmation.first_series must be >= selection.series (new series, never the ones "
                              "used for selection)")
        if any(t >= self.diffusion.timesteps for t in self.repair.t_star_candidates):
            raise ConfigError("repair.t_star_candidates must be < diffusion.timesteps")
        if "gcn" in self.denoiser.architectures:
            raise ConfigError("denoiser.architectures: gcn is not used on PROTEINS (Decision 16 item 4)")
        from hypstab.diffusion.schedule import DiffusionSchedule

        DiffusionSchedule(self.diffusion.timesteps, self.diffusion.radial_delta, self.geometry.curvature)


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


def is_complete(graph: ProteinGraph) -> bool:
    """Every pair is an edge: no non-edge exists, so a removed edge is the ONLY empty pair and every repair returns
    it (p_e = 1 whatever the model does) - nothing to measure (Decision 16 item 1, students 2026-12-02)."""
    n = graph.node_count
    return len(graph.edges) == n * (n - 1) // 2


@dataclass(frozen=True)
class FilterResult:
    kept: list[ProteinGraph]
    excluded_by_size: list[int]        # source indices
    excluded_complete: list[int]       # source indices

    @property
    def excluded(self) -> list[int]:
        return sorted(self.excluded_by_size + self.excluded_complete)


def filter_graphs(graphs: list[ProteinGraph], section: ProteinsDataSection) -> FilterResult:
    """Size filter (upstream), then (optionally) drop complete graphs. Both lists are recorded."""
    by_size_kept, by_size = filter_by_size(graphs, section.max_nodes_exclusive)
    if section.exclude_complete_graphs:
        kept = [g for g in by_size_kept if not is_complete(g)]
        complete = [g.index for g in by_size_kept if is_complete(g)]
    else:
        kept, complete = by_size_kept, []
    return FilterResult(kept, by_size, complete)


def random_repair_reference(node_count: int, visible_edge_count: int, removed_count: int) -> float:
    """Expected share of removed edges a RANDOM repair returns (Decision 16, students 2026-12-02): the repair adds m
    = removed_count of the C = n (n - 1) / 2 - visible candidate pairs (removed edges + true non-edges), chosen
    uniformly -> each removed edge comes back with probability m / C. The chance level of p_e in that damaged graph;
    small dense graphs have a high chance level, so p_e is always reported next to it."""
    candidates = node_count * (node_count - 1) // 2 - visible_edge_count
    if removed_count < 0 or candidates < removed_count or candidates <= 0:
        raise ValueError("need 0 <= removed <= candidate pairs and at least one candidate pair")
    return removed_count / candidates


def prepare_proteins(config: ProteinsConfig, repo_root: Path
                     ) -> tuple[list[ProteinGraph], FilterResult, GraphSplit, list[ProteinGraph]]:
    """Load, filter and split -> (kept, filter result, split, all graphs). The split indexes positions in the KEPT
    list (0 .. kept - 1)."""
    graphs = load_proteins(config.data, repo_root)
    result = filter_graphs(graphs, config.data)
    if len(result.kept) != config.data.expected_kept_graphs:
        raise DatasetError(f"{len(result.kept)} graphs kept, expected {config.data.expected_kept_graphs}")
    return result.kept, result, split_graphs(len(result.kept), config.split), graphs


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
                     damage_fraction: float = 0.3, excluded_complete: list[int] | None = None) -> dict:
    """Descriptive numbers for the book and for the planning checks (filter bias, small graphs)."""
    complete_index = set(excluded_complete or [])
    kept_index = {g.index for g in kept}
    removed = [g for g in all_graphs if g.index not in kept_index and g.index not in complete_index]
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
        "excluded_complete": {"graphs": len(complete_index), "source_indices": sorted(complete_index),
                              "graph_labels": labels([g for g in all_graphs if g.index in complete_index])
                              if complete_index else {}},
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


def save_proteins(path: str | Path, kept: list[ProteinGraph], excluded: list[int], split: GraphSplit,
                  excluded_complete: list[int] | None = None) -> None:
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
        excluded_complete_source_index=np.array(excluded_complete or [], dtype=np.int64),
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


# --------------------------------------------------------------------------- encoder sweep helpers (module 3)


def replicate_seed(base_seed: int, replicate: int) -> int:
    """Replicate 0 = the config seed; r >= 1 = SeedSequence([base_seed, 50, r])."""
    if replicate == 0:
        return int(base_seed)
    return int(np.random.SeedSequence([base_seed, 50, replicate]).generate_state(1, dtype=np.uint32)[0] % 2**31)


def variant_config(config: ProteinsConfig, mode: str, pe_dim: int, replicate: int) -> ProteinsConfig:
    """The config of one sweep variant (features + encoder seed); everything else unchanged."""
    from dataclasses import replace

    return replace(config, features=replace(config.features, mode=mode, pe_dim=pe_dim),
                   encoder=replace(config.encoder, seed=replicate_seed(config.encoder.seed, replicate)))


def choose_finalists(stage_one: list[dict], count: int) -> list[tuple[str, int]]:
    """The ``count`` best (feature_mode, pe_dim) by the stage-1 validation AUC (replicate 0); ties -> config order."""
    order = sorted(range(len(stage_one)), key=lambda i: (-stage_one[i]["best_val_auc"], i))
    return [(stage_one[i]["feature_mode"], stage_one[i]["pe_dim"]) for i in order[:count]]


def variant_name(mode: str, pe_dim: int, replicate: int) -> str:
    short = {"laplacian_degree": "lap", "laplacian_degree_tags": "lap_tags"}[mode]
    return f"{short}_pe{pe_dim}_r{replicate}"


def proteins_reference_aucs(validation_graphs: list[ProteinGraph], hidden_fraction: float, encoder_seed: int,
                            spectral_dim: int = 4) -> dict:
    """AUCs of simple scores on the SAME validation task as the encoder (hidden edges vs non-edges), pooled:
    common neighbours, Adamic-Adar, spectral (cosine of eigenvectors 2 .. spectral_dim + 1, zero-padded for small
    graphs; no learning). References for the encoder, never model inputs. (No "true blocks" ceiling: PROTEINS has
    no known answer.)"""
    from hypstab.collection.data import padded_laplacian_eigenvectors
    from hypstab.collection.encoder import validation_task
    from hypstab.metrics import roc_auc

    names = ("common_neighbours", "adamic_adar", "spectral")
    scores: dict[str, tuple[list, list]] = {name: ([], []) for name in names}
    for graph in validation_graphs:
        visible, hidden, negatives = validation_task(graph, hidden_fraction, encoder_seed)
        n = graph.node_count
        adjacency = np.zeros((n, n))
        adjacency[visible[:, 0], visible[:, 1]] = adjacency[visible[:, 1], visible[:, 0]] = 1.0
        degree = adjacency.sum(axis=1)
        weight = np.where(degree > 1, 1.0 / np.log(np.maximum(degree, 2.0)), 0.0)
        matrices = {"common_neighbours": adjacency @ adjacency,
                    "adamic_adar": adjacency @ (weight[:, None] * adjacency)}
        spectral = padded_laplacian_eigenvectors(visible, n, spectral_dim)
        spectral = spectral / (np.linalg.norm(spectral, axis=1, keepdims=True) + 1e-12)
        matrices["spectral"] = spectral @ spectral.T
        for name in names:
            scores[name][0].append(matrices[name][hidden[:, 0], hidden[:, 1]])
            scores[name][1].append(matrices[name][negatives[:, 0], negatives[:, 1]])
    return {name: roc_auc(np.concatenate(pos), np.concatenate(neg)) for name, (pos, neg) in scores.items()}
