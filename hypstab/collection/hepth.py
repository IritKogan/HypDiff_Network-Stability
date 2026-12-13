"""HepTh citation pilot (students 2026-12-11; FEASIBILITY ONLY, no training here).

Data: SNAP cit-HepTh (directed citations "i cites j" among arXiv hep-th papers). Only the EDGES are read; no text.
Time: the submission MONTH encoded in the arXiv identifier YYMMNNN (the SNAP dates file was checked and is not used:
its 1990s numbering does not match the graph and it stops in March 2002; see docs/results/hepth_feasibility_*).
Papers of the same month always share a time group; the serial number is only a technical tie-break where a rule
needs one (never "published later").

Protocol pieces implemented here (decided with the students and a second chat, 2026-12-11):
- chronological split by month: the first month at which the cumulative share of papers reaches split.train_share
  closes the training period, the same for train + validation shares; a month is never split between groups.
- time WINDOWS of window.months inside one group. A window graph is built from TIME alone:
  * pool = every paper submitted before the window start (all history) + the window's papers;
  * TARGET edges = citations made by window papers to papers submitted no later than the window end;
  * BACKGROUND edges = citations among papers submitted before the window start (visible history, never damaged);
  * UNCERTAIN pairs = any other citation among pool papers (e.g. an old paper citing a window paper): never
    visible, never a candidate. Undirected status of a pair: target > background > uncertain, so hiding a target
    never leaves its other direction visible. Owner of a target = the citing window paper; if both directions are
    targets, the higher node index (technical rule).
- damage on the WHOLE window graph, target edges only: levels nested per series; attack "random" over all targets,
  "medium_degree" over the band of degree products (k_i * k_j in the window graph before damage, ranks band_low ..
  band_high, ties broken by a recorded random key).
- neighbourhood of a centre = every node within neighbourhood.radius hops in the VISIBLE (damaged) graph. Built after
  the damage from visible edges only, so a paper cited only through a hidden edge cannot enter it through that edge.
- candidates of a centre = pairs (centre, v), v in its neighbourhood, not visibly linked to it (visible graph only).
  Labels: the centre's OWN removed citations = positives; other true links (a removed citation owned by another
  window paper, an uncertain pair) = NEUTRAL (neither negative nor hit); the rest = negatives. m = the number of the
  centre's removed citations (known to the experiment); pairs added = min(m, candidates); removed citations outside
  the candidates count as not recovered.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import gzip
from pathlib import Path
import tomllib
from typing import Any

import numpy as np

from hypstab.collection.config import FeaturesSection
from hypstab.config import (ConfigError, DecoderSection, EncoderSection, GeometrySection, RunSection, _build,
                            _toml_value, config_to_dict)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class HepthDataSection:
    edges_path: str
    expected_papers: int
    expected_rows: int

    def validate(self) -> None:
        if self.expected_papers < 1 or self.expected_rows < 1:
            raise ConfigError("data.expected_papers / expected_rows must be >= 1")


@dataclass(frozen=True)
class HepthSplitSection:
    train_share: float
    validation_share: float

    def validate(self) -> None:
        if not (0 < self.train_share < 1 and 0 < self.validation_share < 1
                and self.train_share + self.validation_share < 1):
            raise ConfigError("split: train_share, validation_share in (0, 1) with sum < 1")


@dataclass(frozen=True)
class WindowSection:
    months: int

    def validate(self) -> None:
        if self.months < 1:
            raise ConfigError("window.months must be >= 1")


ATTACKS = ("random", "medium_degree")
BAND_STREAM = 99                 # damage stream id of the per-window band tie-break (not an attack index)


@dataclass(frozen=True)
class HepthDamageSection:
    levels: tuple[float, ...]
    attacks: tuple[str, ...]
    band_low: float
    band_high: float
    series: int
    seed: int

    def validate(self) -> None:
        if not self.levels or list(self.levels) != sorted(set(self.levels)) or not all(0 < x < 1 for x in self.levels):
            raise ConfigError("damage.levels must be increasing, distinct, in (0, 1)")
        if not self.attacks or any(a not in ATTACKS for a in self.attacks):
            raise ConfigError(f"damage.attacks must be from {ATTACKS}")
        if not 0 <= self.band_low < self.band_high <= 1:
            raise ConfigError("damage: 0 <= band_low < band_high <= 1")
        if self.band_high - self.band_low < max(self.levels):
            raise ConfigError("damage: the band must hold at least the largest damage level")
        if self.series < 1 or self.seed < 0:
            raise ConfigError("damage.series >= 1 and damage.seed >= 0")


@dataclass(frozen=True)
class NeighbourhoodSection:
    radius: int

    def validate(self) -> None:
        if self.radius < 1:
            raise ConfigError("neighbourhood.radius must be >= 1")


@dataclass(frozen=True)
class EigensolverSection:
    tol: float
    dense_max_nodes: int
    residual_max: float
    block_guard: int
    max_iter: int
    seed: int
    dense_fallback_max_nodes: int

    def validate(self) -> None:
        if self.dense_fallback_max_nodes < 0:
            raise ConfigError("eigensolver.dense_fallback_max_nodes must be >= 0")
        if self.tol < 0 or self.dense_max_nodes < 0 or not self.residual_max > 0:
            raise ConfigError("eigensolver: tol >= 0, dense_max_nodes >= 0, residual_max > 0")
        if self.block_guard < 0 or self.max_iter < 1 or self.seed < 0:
            raise ConfigError("eigensolver: block_guard >= 0, max_iter >= 1, seed >= 0")

    def kwargs(self) -> dict:
        """Keyword arguments of collection.data.node_features for the sparse mode."""
        return dict(eig_tol=self.tol, dense_max_nodes=self.dense_max_nodes, residual_max=self.residual_max,
                    block_guard=self.block_guard, eig_max_iter=self.max_iter, eig_seed=self.seed,
                    dense_fallback_max_nodes=self.dense_fallback_max_nodes)


COMMUNITY_RULES = ("fixed", "per_size_capped")
HEPTH_FEATURE_MODES = ("laplacian_degree_centre_sparse",        # first encoder run (2026-12-12)
                       "laplacian_degree_centre_cn_sparse")     # + common neighbours with the centre (2026-12-13)


@dataclass(frozen=True)
class CommunitiesSection:
    rules: tuple[str, ...]          # rules compared in the pilot
    fixed_k: int                    # "fixed": k = min(fixed_k, n)  (upstream HypDiff graph collections: 3)
    per_size: int                   # "per_size_capped": k = min(cap, max(1, floor(n / per_size + 0.5)))
    cap: int
    chunk_size: int                 # points per block in the chunked distance computation
    max_iter: int
    seed: int

    def validate(self) -> None:
        if not self.rules or any(r not in COMMUNITY_RULES for r in self.rules) or len(set(self.rules)) != len(self.rules):
            raise ConfigError(f"communities.rules must be distinct values from {COMMUNITY_RULES}")
        if min(self.fixed_k, self.per_size, self.cap, self.chunk_size, self.max_iter) < 1 or self.seed < 0:
            raise ConfigError("communities: fixed_k, per_size, cap, chunk_size, max_iter >= 1, seed >= 0")


def community_count(node_count: int, rule: str, section: CommunitiesSection) -> int:
    """Number of K-means communities of a neighbourhood with ``node_count`` nodes (never more than the nodes)."""
    if node_count < 1:
        raise ValueError("a neighbourhood has at least one node")
    if rule == "fixed":
        return min(section.fixed_k, node_count)
    if rule == "per_size_capped":
        return min(section.cap, node_count, max(1, int(np.floor(node_count / section.per_size + 0.5))))
    raise ValueError(f"unknown community rule {rule!r}")


@dataclass(frozen=True)
class EncoderTrainingSection:
    train_first_year: int                   # training windows starting before this year are left out (reported)
    train_series_per_combination: int       # damages per training window = attacks x levels x this (balanced)
    max_centres_per_damage: int
    val_series: int
    holdout_val_series: int                 # further validation series, NEVER used for early stopping: checked after
    val_max_centres_per_damage: int
    report_levels: tuple[float, ...]
    primary_level: float
    batch_max_nodes: int
    example_seed: int
    tie_seed: int

    def validate(self) -> None:
        if self.holdout_val_series < 0:
            raise ConfigError("encoder_training.holdout_val_series must be >= 0")
        if min(self.train_series_per_combination, self.max_centres_per_damage, self.val_series,
               self.val_max_centres_per_damage, self.batch_max_nodes) < 1 or self.example_seed < 0 or self.tie_seed < 0:
            raise ConfigError("encoder_training: counts >= 1, seeds >= 0")
        if self.primary_level not in self.report_levels:
            raise ConfigError("encoder_training.primary_level must be one of report_levels")
        if not 1990 <= self.train_first_year <= 2003:
            raise ConfigError("encoder_training.train_first_year must be a year of the data (1990 .. 2003)")


@dataclass(frozen=True)
class BenchmarkSection:
    group: str
    attack: str
    level: float
    series_index: int
    target_sizes: tuple[int, ...]
    include_largest: bool
    compare_old_max_nodes: int
    batch_sizes: tuple[int, ...]
    kmeans_memory_limit_gb: float
    encoder_init_seed: int

    def validate(self) -> None:
        if self.group not in ("train", "validation"):
            raise ConfigError("benchmark.group must be train or validation (never test)")
        if self.attack not in ATTACKS:
            raise ConfigError(f"benchmark.attack must be from {ATTACKS}")
        if not 0 < self.level < 1 or self.series_index < 0:
            raise ConfigError("benchmark.level in (0, 1), series_index >= 0")
        if not self.target_sizes or min(self.target_sizes) < 2 or not self.batch_sizes or min(self.batch_sizes) < 1:
            raise ConfigError("benchmark.target_sizes >= 2 and batch_sizes >= 1, non-empty")
        if list(self.batch_sizes) != sorted(self.batch_sizes) or self.batch_sizes[0] != 1:
            raise ConfigError("benchmark.batch_sizes must start with 1 and increase (one graph first)")
        if self.compare_old_max_nodes < 0:
            raise ConfigError("benchmark.compare_old_max_nodes must be >= 0")
        if not self.kmeans_memory_limit_gb > 0:
            raise ConfigError("benchmark.kmeans_memory_limit_gb must be > 0")


@dataclass(frozen=True)
class HepthConfig:
    run: RunSection
    data: HepthDataSection
    split: HepthSplitSection
    window: WindowSection
    damage: HepthDamageSection
    neighbourhood: NeighbourhoodSection
    features: FeaturesSection
    eigensolver: EigensolverSection
    communities: CommunitiesSection
    geometry: GeometrySection
    encoder: EncoderSection
    decoder: DecoderSection
    encoder_training: EncoderTrainingSection
    benchmark: BenchmarkSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        if self.features.mode not in HEPTH_FEATURE_MODES or self.features.tag_count != 0:
            raise ConfigError(f"features: mode one of {HEPTH_FEATURE_MODES}, tag_count 0 (structure only, no text)")
        if self.benchmark.level not in self.damage.levels or self.benchmark.attack not in self.damage.attacks:
            raise ConfigError("benchmark.level / attack must be among damage.levels / attacks")
        if any(level not in self.damage.levels for level in self.encoder_training.report_levels):
            raise ConfigError("encoder_training.report_levels must be among damage.levels")
        if self.encoder.edge_drop_mode != "none":
            raise ConfigError("encoder.edge_drop_mode must be none: the HepTh examples ARE the damage")
        if self.benchmark.series_index >= self.damage.series:
            raise ConfigError("benchmark.series_index must be < damage.series")


def hepth_config_from_dict(raw: dict[str, Any]) -> HepthConfig:
    config = _build(HepthConfig, raw, prefix="")
    config.validate()
    return config


def load_hepth_config(path: str | Path) -> HepthConfig:
    with Path(path).open("rb") as handle:
        return hepth_config_from_dict(tomllib.load(handle))


def hepth_config_to_toml(config: HepthConfig) -> str:
    lines: list[str] = []
    for section, table in config_to_dict(config).items():
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- data and time


def arxiv_month(paper_ids: np.ndarray) -> np.ndarray:
    """Month index (year * 12 + month - 1) from old-style arXiv ids YYMMNNN given as integers (leading zeros of
    2000+ ids are dropped in the SNAP file: 1001 = 0001001 = January 2000). Years 90-99 -> 1990s, 00-89 -> 2000s.
    Any id that is not a valid YYMMNNN raises ValueError (nothing is dropped silently)."""
    ids = np.asarray(paper_ids, dtype=np.int64)
    if (ids < 1).any() or (ids > 9_999_999).any():
        raise ValueError("arXiv ids must be 1 .. 9999999 (YYMMNNN)")
    yy, mm, serial = ids // 100_000, (ids // 1000) % 100, ids % 1000
    if ((mm < 1) | (mm > 12) | (serial < 1)).any():
        bad = ids[(mm < 1) | (mm > 12) | (serial < 1)][:5]
        raise ValueError(f"invalid YYMMNNN ids, e.g. {bad.tolist()}")
    year = np.where(yy >= 90, 1900 + yy, 2000 + yy)
    return year * 12 + mm - 1


@dataclass(frozen=True)
class Citations:
    papers: np.ndarray       # (N,) arXiv ids, sorted; node index = position
    month: np.ndarray        # (N,) month index per node
    src: np.ndarray          # citing node index (directed)
    dst: np.ndarray          # cited node index
    stats: dict


def read_snap_edges(path: str | Path) -> np.ndarray:
    rows = []
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            a, b = line.split()
            rows.append((int(a), int(b)))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def build_citations(rows: np.ndarray, expected_papers: int | None = None,
                    expected_rows: int | None = None) -> Citations:
    """Directed citations as node indices; self-citations dropped and duplicate rows merged (both counted)."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1, 2)
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} citation rows, got {len(rows)}")
    papers = np.unique(rows)
    if expected_papers is not None and len(papers) != expected_papers:
        raise ValueError(f"expected {expected_papers} papers, got {len(papers)}")
    self_loops = int((rows[:, 0] == rows[:, 1]).sum())
    rows = rows[rows[:, 0] != rows[:, 1]]
    unique = np.unique(rows, axis=0)
    src, dst = np.searchsorted(papers, unique[:, 0]), np.searchsorted(papers, unique[:, 1])
    keys = undirected_keys(src, dst, len(papers))
    stats = {"rows": int(len(rows) + self_loops), "self_loops_dropped": self_loops,
             "duplicate_rows_merged": int(len(rows) - len(unique)), "directed_citations": int(len(unique)),
             "undirected_pairs": int(len(np.unique(keys))),
             "pairs_citing_both_ways": int(len(unique) - len(np.unique(keys)))}
    return Citations(papers, arxiv_month(papers), src.astype(np.int64), dst.astype(np.int64), stats)


def load_hepth(section: HepthDataSection) -> Citations:
    return build_citations(read_snap_edges(section.edges_path), section.expected_papers, section.expected_rows)


def in_sorted(values: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    """Membership of ``values`` in an ascending array (binary search; np.isin re-sorts the large array each call)."""
    values = np.asarray(values)
    if len(sorted_keys) == 0:
        return np.zeros(values.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_keys, values), len(sorted_keys) - 1)
    return sorted_keys[pos] == values


def undirected_keys(a: np.ndarray, b: np.ndarray, node_count: int) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    return np.minimum(a, b) * node_count + np.maximum(a, b)


@dataclass(frozen=True)
class TimeSplit:
    train_end: int           # last month of the training period
    validation_end: int      # last month of the validation period (test = later months)
    first_month: int
    last_month: int

    def group_of(self, month: np.ndarray) -> np.ndarray:
        m = np.asarray(month)
        return np.where(m <= self.train_end, "train", np.where(m <= self.validation_end, "validation", "test"))

    def bounds(self, group: str) -> tuple[int, int]:
        if group == "train":
            return self.first_month, self.train_end
        if group == "validation":
            return self.train_end + 1, self.validation_end
        raise ValueError("only train / validation windows are built by this module (test is never read here)")


def chronological_split(month: np.ndarray, section: HepthSplitSection) -> TimeSplit:
    """Cut points by month (a month is never split): the first month where the cumulative share of papers reaches
    the target closes the group, so the earlier group gets the whole cut month."""
    months, counts = np.unique(np.asarray(month), return_counts=True)
    share = np.cumsum(counts) / counts.sum()
    first = months[np.argmax(share >= section.train_share)]
    second = months[np.argmax(share >= section.train_share + section.validation_share)]
    if not first < second < months[-1]:
        raise ValueError("split leaves an empty validation or test period")
    return TimeSplit(int(first), int(second), int(months[0]), int(months[-1]))


# --------------------------------------------------------------------------- windows


@dataclass(frozen=True)
class WindowGraph:
    start: int
    end: int
    node_count: int              # N of the whole citation graph (keys are u * N + v)
    papers: np.ndarray           # node indices of the window's papers
    target_keys: np.ndarray      # undirected keys, sorted
    target_owner: np.ndarray     # citing window paper of each target key
    background_keys: np.ndarray  # sorted, disjoint from targets
    uncertain_keys: np.ndarray   # sorted, disjoint from both
    counts: dict

    def target_pairs(self) -> np.ndarray:
        return np.stack([self.target_keys // self.node_count, self.target_keys % self.node_count], axis=1)


def window_starts(split: TimeSplit, group: str, months: int) -> list[int]:
    lo, hi = split.bounds(group)
    return list(range(lo, hi + 1, months))


def build_window(cit: Citations, start: int, end: int) -> WindowGraph:
    n = len(cit.papers)
    ms, md = cit.month[cit.src], cit.month[cit.dst]
    target = (ms >= start) & (ms <= end) & (md <= end)
    background = (ms < start) & (md < start)
    in_pool = (ms <= end) & (md <= end)
    uncertain = in_pool & ~target & ~background
    t_keys = undirected_keys(cit.src[target], cit.dst[target], n)
    t_src = cit.src[target]
    order = np.lexsort((t_src, t_keys))
    t_keys, t_src = t_keys[order], t_src[order]
    last = np.r_[t_keys[1:] != t_keys[:-1], True]           # per key, the highest citing index (technical rule)
    keys, owner = t_keys[last], t_src[last]
    b = np.setdiff1d(np.unique(undirected_keys(cit.src[background], cit.dst[background], n)), keys)
    u_all = np.unique(undirected_keys(cit.src[uncertain], cit.dst[uncertain], n))
    u = np.setdiff1d(np.setdiff1d(u_all, keys), b)
    counts = {"target_edges": int(len(keys)), "background_edges": int(len(b)), "uncertain_pairs": int(len(u)),
              "mutual_both_targets": int(len(t_keys) - len(keys)),
              "target_with_uncertain_direction": int(len(np.intersect1d(keys, u_all))),
              "citations_to_later_than_window": int(((ms >= start) & (ms <= end) & (md > end)).sum())}
    papers = np.where((cit.month >= start) & (cit.month <= end))[0]
    return WindowGraph(start, end, n, papers, keys, owner, b, u, counts)


def degree_products(window: WindowGraph) -> np.ndarray:
    """k_i * k_j of every target edge in the window graph BEFORE damage (targets + background)."""
    n = window.node_count
    keys = np.concatenate([window.target_keys, window.background_keys])
    degree = np.bincount(np.concatenate([keys // n, keys % n]), minlength=n)
    pairs = window.target_pairs()
    return degree[pairs[:, 0]] * degree[pairs[:, 1]]


def damage_order(window: WindowGraph, attack: str, damage: HepthDamageSection, window_index: int,
                 series: int) -> tuple[np.ndarray, dict]:
    """Removal order (indices into target_keys) of one series; level L removes the first floor(L * targets).

    medium_degree: only targets whose degree-product rank (ties broken by a random key drawn ONCE per window from
    SeedSequence([seed, window, BAND_STREAM]), returned in the record) lies in [band_low, band_high) of all targets;
    the band is therefore the same in every series. The band must hold the largest level."""
    if attack not in ATTACKS:
        raise ValueError(attack)
    total = len(window.target_keys)
    # the band (and its tie-break) is fixed ONCE per window: its own stream, independent of the series
    # (second chat 2026-12-11: the first version drew the tie key from the series stream, so a tied edge at the band
    # edge could be in the band in one series and out of it in another)
    tie_key = np.random.default_rng([damage.seed, window_index, BAND_STREAM]).random(total)
    rng = np.random.default_rng([damage.seed, window_index, ATTACKS.index(attack), series])
    if attack == "random":
        pool = np.arange(total)
    else:
        rank = np.empty(total, dtype=np.int64)
        rank[np.lexsort((tie_key, degree_products(window)))] = np.arange(total)
        lo, hi = int(np.floor(damage.band_low * total)), int(np.ceil(damage.band_high * total))
        pool = np.where((rank >= lo) & (rank < hi))[0]
    need = int(np.floor(max(damage.levels) * total))
    if len(pool) < need:
        raise ValueError(f"window {window_index}: band holds {len(pool)} targets, the largest level needs {need}")
    return rng.permutation(pool), {"pool_size": int(len(pool)), "tie_key": tie_key}


def removed_mask(window: WindowGraph, order: np.ndarray, level: float) -> np.ndarray:
    mask = np.zeros(len(window.target_keys), dtype=bool)
    mask[order[:int(np.floor(level * len(window.target_keys)))]] = True
    return mask


# --------------------------------------------------------------------------- visible graph, neighbourhoods


def visible_adjacency(window: WindowGraph, removed: np.ndarray):
    """CSR adjacency (N x N, symmetric, 0/1) of the visible graph: background + targets not removed."""
    from scipy.sparse import coo_matrix

    n = window.node_count
    keys = np.concatenate([window.target_keys[~removed], window.background_keys])
    a, b = keys // n, keys % n
    return coo_matrix((np.ones(2 * len(keys)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()


def neighbourhood(adjacency, centre: int, radius: int) -> np.ndarray:
    """Sorted node indices within ``radius`` hops of ``centre`` in the given (visible) adjacency."""
    seen = {int(centre)}
    frontier = [int(centre)]
    for _ in range(radius):
        nxt: list[int] = []
        for u in frontier:
            for v in adjacency.indices[adjacency.indptr[u]:adjacency.indptr[u + 1]].tolist():
                if v not in seen:
                    seen.add(v)
                    nxt.append(v)
        frontier = nxt
    return np.array(sorted(seen), dtype=np.int64)


def local_edges(adjacency, nodes: np.ndarray) -> np.ndarray:
    """(e, 2) edges u < v among ``nodes`` (local indices = positions in ``nodes``)."""
    from scipy.sparse import triu

    sub = triu(adjacency[nodes][:, nodes], k=1).tocoo()
    return np.stack([sub.row, sub.col], axis=1).astype(np.int64)


def centre_candidates(edges: np.ndarray, node_count: int, centre: int,
                      excluded: np.ndarray | None = None) -> np.ndarray:
    """(c, 2) local pairs (min, max) of the centre with every node it is not visibly linked to; ``excluded`` =
    boolean per local node (uncertain pairs). Equals filtering collection.repair.candidate_pairs to the centre's
    pairs (tested), without building all n^2 / 2 pairs."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    linked = np.r_[edges[edges[:, 0] == centre, 1], edges[edges[:, 1] == centre, 0], centre]
    keep = np.ones(node_count, dtype=bool)
    keep[linked] = False
    if excluded is not None:
        keep &= ~np.asarray(excluded, dtype=bool)
    v = np.where(keep)[0]
    return np.stack([np.minimum(centre, v), np.maximum(centre, v)], axis=1).astype(np.int64)


@dataclass(frozen=True)
class CentreExample:
    centre: int                  # global node index
    nodes: np.ndarray            # global node indices of the neighbourhood (sorted)
    edges: np.ndarray            # local visible edges
    centre_local: int
    candidates: np.ndarray       # local pairs, built from the VISIBLE graph only
    label: np.ndarray            # per candidate: 1 = the centre's own removed citation, 0 = negative, -1 = NEUTRAL
    m: int                       # all removed citations owned by the centre (inside or not)
    k: int                       # pairs to add = min(m, candidates)

    @property
    def removed_local(self) -> np.ndarray:
        return self.candidates[self.label == 1]


def centre_example(window: WindowGraph, removed: np.ndarray, adjacency, centre: int, radius: int) -> CentreExample:
    """Neighbourhood + candidates from the visible graph only; LABELS from the truth (evaluation / training only):
    1 = the centre's own removed citation; -1 = NEUTRAL = a true link that is not the centre's target (a removed
    citation owned by ANOTHER window paper, or an uncertain pair): never a negative, never a hit, and never removed
    from the candidates (removing it would shape the candidates with hidden information); 0 = negative."""
    n = window.node_count
    nodes = neighbourhood(adjacency, centre, radius)
    edges = local_edges(adjacency, nodes)
    c = int(np.searchsorted(nodes, centre))
    candidates = centre_candidates(edges, len(nodes), c)
    keys = undirected_keys(nodes[candidates[:, 0]], nodes[candidates[:, 1]], n)
    own = window.target_keys[removed & (window.target_owner == centre)]
    other_hidden = window.target_keys[removed & (window.target_owner != centre)]
    label = np.zeros(len(candidates), dtype=np.int8)
    label[in_sorted(keys, other_hidden) | in_sorted(keys, window.uncertain_keys)] = -1
    label[in_sorted(keys, own)] = 1
    return CentreExample(int(centre), nodes, edges, c, candidates, label, int(len(own)),
                         int(min(len(own), len(candidates))))


def check_example(window: WindowGraph, removed: np.ndarray, example: CentreExample) -> None:
    """Leakage / label checks of one example (raise AssertionError): no removed target among its visible edges; every
    visible edge is a background edge or a non-removed target; no candidate is a visible edge; positives are exactly
    the centre's removed citations inside the neighbourhood; no true link is labelled negative."""
    n = window.node_count
    g = example.nodes
    vis = undirected_keys(g[example.edges[:, 0]], g[example.edges[:, 1]], n)
    hidden = window.target_keys[removed]
    assert not in_sorted(vis, hidden).any(), "a removed edge is visible"
    assert (in_sorted(vis, window.target_keys) | in_sorted(vis, window.background_keys)).all(), \
        "a visible edge is neither background nor a kept target"
    cand = undirected_keys(g[example.candidates[:, 0]], g[example.candidates[:, 1]], n)
    assert not np.isin(cand, vis).any(), "a candidate is a visible edge"
    own = window.target_keys[removed & (window.target_owner == example.centre)]
    assert set(cand[example.label == 1].tolist()) == set(np.intersect1d(cand, own).tolist()), "wrong positives"
    negatives = cand[example.label == 0]
    assert not (in_sorted(negatives, hidden) | in_sorted(negatives, window.uncertain_keys)).any(), \
        "a true link is labelled negative"


def expected_hits(scores: np.ndarray, positive: np.ndarray, k: int) -> float:
    """Expected number of positives among the top k under uniform random tie-breaking (exact)."""
    if k <= 0 or len(scores) == 0:
        return 0.0
    s = np.asarray(scores, dtype=float)
    p = np.asarray(positive, dtype=float)
    threshold = np.sort(s)[::-1][k - 1]
    above, tie = s > threshold, s == threshold
    return float(p[above].sum() + (k - above.sum()) * p[tie].sum() / tie.sum())
