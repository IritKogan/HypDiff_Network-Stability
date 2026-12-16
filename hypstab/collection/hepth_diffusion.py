"""HepTh pilot: CONDITIONAL latent diffusion on top of the frozen recovery encoder (students + second chat 2026-12-14).

One example = one centre in one damaged window (hepth_encoder.Example: the same examples, damages, candidates, labels
and k as the encoder pilot). The encoder (an encoder run's encoder.pt, e.g. the common-neighbour encoder) is FROZEN.

LATENTS of one example, for one community rule (HypDiff construction, latents from the DAMAGED graph only):
    h_c = encoder(features, visible edges)                               condition points (ball)
    h_t = encoder(features, visible edges + the centre's removed citations INSIDE the neighbourhood)
                                                                         target points; SAME features (computed from
                                                                         the visible graph once), training only
    K-means on h_c only: k = min(rule k, number of DISTINCT points of h_c); centres mu, labels
    v_c = logmap_mu(h_c), v_t = logmap_mu(h_t)                           tangent at the node's community centre
    mean, std = ONE scalar mean / std of v_c over all nodes and coordinates (as HypDiff; condition only)
    c0 = (v_c - mean) / std  (condition),  x0 = (v_t - mean) / std  (target)
    signs = sgn(logmap0(mu))[labels]                                     folded angular noise direction
If std <= DEGENERATE_STD (every condition point on its centre) std is set to 1 (no division blow-up), recorded.

TRAINING (one denoiser per community rule): x_t = a_t x0 + s_t |e| signs (paper Eq. 5-6, T / delta from the config,
one t per example), prediction f(x_t, c0, t | visible edges) of x0, MSE over all real nodes and coordinates (x0 loss,
paper Eq. 8). Examples WITHOUT candidates are skipped in training (counted); they stay in the evaluation (k = 0, all
their removed citations count as not recovered). The denoiser sees only the visible graph; the removed citations
appear only in the target x0 of TRAINING windows (validation targets are used only for the early-stopping loss and
the labelled oracle diagnostic). Early stopping on the validation x0 loss at the primary level (fixed t and noise).

SAMPLING (repair): start from the CONDITION, x_{t*} = a_{t*} c0 + s_{t*} |e| signs (noise seeded per example; the same
noise for every method / clip setting -> paired), deterministic DDIM steps t*, ..., 0 (as collection/repair.py), clip
x0_hat to [-1, 1] if chosen, decode the final x0_hat: points = expmap_mu(x0_hat * std + mean); score = Fermi-Dirac
logit of the frozen decoder on the centre's candidates; add k = min(m, candidates) pairs (hepth_encoder.evaluate).
Noise-only twin: the same chain with x0_hat = x_t / a_t (no network).

DIRECT MODEL (model.kind = "direct"; students + second chat 2026-12-15): the comparable model WITHOUT diffusion. The
same network, initial weights, batch order, loss, target x0, examples, candidates, decoder and early stopping, but the
noisy input is all zeros and the time input is the constant model.direct_t / T, in training and in repair. One forward
pass: x0_hat = f(0, c0, direct_t | visible edges). The target (hidden edges) is used only in the loss and in labelled
error measures (latent_errors), never as an input.

RANKING LOSS (model.loss = "candidate_ranking", direct model only; students + second chat 2026-12-15, no HypDiff
source): replaces the x0 MSE. For one example with Fermi-Dirac logits s on its candidates, P = candidates that are
removed citations (label 1), N = true non-edges (label 0); neutral pairs (label -1) are ignored:
    loss(example) = 1/|P| * sum_{p in P} [ log( exp(s_p) + sum_{n in N} exp(s_n) ) - s_p ]
Every positive competes with the negatives of the SAME centre only; another positive is never its competitor. The batch
loss is the mean over examples, so a neighbourhood with many pairs does not weigh more. Examples without a covered
positive or without a negative are left out of the loss (counted), never out of the evaluation. Best epoch = lowest
validation ranking loss at the primary level (x0 MSE and recovery are reported only). By hand: s_P = {1, 0}, s_N = {0}
-> (log(e + 1) - 1 + log 2) / 2 = 0.50320. Compared with the x0-MSE direct model, the epoch criterion and the set of
training examples in the loss differ too, so a difference is not due to the loss alone.

COMBINED LOSS (model.loss = "ranking_plus_mse", direct model only; second chat 2026-12-15 - an EXPERIMENT HYPOTHESIS, not
a proven need): batch loss = ranking loss (exactly as above) + model.mse_weight * x0 MSE (mean over the same examples'
nodes and coordinates, as the x0_mse model). Same examples as the ranking loss, in training AND in validation: best
epoch = lowest val_combined_loss = val_rank_loss + mse_weight * val_mse_rankable, both over the rankable validation
examples at the primary level. Both parts and the total are recorded every epoch; val_loss_all stays the x0 MSE over ALL
of those validation examples, reported only. Choosing the weight: select_mse_weight_over_seeds (validation only).

COMMUNITY CACHE: a partition is stored under a key = SHA-256 of everything it depends on (encoder file hash, feature
and eigensolver settings, community settings incl. max_iter / seed / chunk size, the example's identity AND the bytes
of its nodes, visible edges and features) -> another example, another damage, another encoder or other K-means
settings can never read it. A partition that did not converge or has an empty community is stored FLAGGED and is
used only when its cache key is listed in communities.accepted_failures (an explicit acceptance of THAT example,
after checking it); otherwise the run stops AT ONCE (right after computing it, progress saved) with the example's
details (community_failure.json) and can be resumed after the check. A new problematic example stops it again.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, fields
from pathlib import Path
import tomllib
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from hypstab.collection import hepth as H
from hypstab.collection import hepth_encoder as HE
from hypstab.collection.diffusion import DEGENERATE_STD
from hypstab.config import ConfigError, _build, _toml_value, config_to_dict
from hypstab.diffusion.denoiser import GraphConv
from hypstab.diffusion.schedule import DiffusionSchedule
from hypstab.geometry import get_geometry
from hypstab.models.hgcn import normalized_adjacency
from hypstab.models.kmeans import hyperbolic_kmeans

T_STREAM = 31
NOISE_STREAM = 32
VAL_STREAM = 33
SAMPLE_STREAM = 34
COMMUNITY_STREAM = 35


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class PilotCommunitiesSection:
    rules: tuple[str, ...]
    fixed_k: int
    per_size: int
    cap: int
    chunk_size: int
    max_iter: int
    frechet_steps: int
    frechet_tol: float
    seed: int
    accepted_failures: tuple[str, ...]   # cache keys of CHECKED problematic partitions that may be used; any other
                                         # non-converged / empty-community partition stops the run

    def validate(self) -> None:
        if not self.rules or any(r not in H.COMMUNITY_RULES for r in self.rules) or len(set(self.rules)) != len(self.rules):
            raise ConfigError(f"communities.rules must be distinct values from {H.COMMUNITY_RULES}")
        if min(self.fixed_k, self.per_size, self.cap, self.chunk_size, self.max_iter, self.frechet_steps) < 1:
            raise ConfigError("communities: fixed_k, per_size, cap, chunk_size, max_iter, frechet_steps >= 1")
        if self.seed < 0 or not self.frechet_tol > 0:
            raise ConfigError("communities: seed >= 0, frechet_tol > 0")

    def settings(self) -> dict:
        """What a partition depends on (cache key); accepted_failures changes no partition and is left out."""
        return {k: v for k, v in config_to_dict(self).items() if k not in ("rules", "accepted_failures")}


@dataclass(frozen=True)
class PilotDiffusionSection:
    timesteps: int
    radial_delta: float
    angular_noise: str

    def validate(self) -> None:
        if self.timesteps < 2 or self.radial_delta < 0 or self.angular_noise not in ("folded", "gaussian"):
            raise ConfigError("diffusion: timesteps >= 2, radial_delta >= 0, angular_noise folded / gaussian")


MODEL_KINDS = ("diffusion", "direct")
LOSSES = ("x0_mse", "candidate_ranking", "ranking_plus_mse")


@dataclass(frozen=True)
class PilotModelSection:
    kind: str                   # "diffusion" | "direct" (no noise, one forward pass)
    direct_t: int               # direct only: the constant diffusion step given to the network
    loss: str                   # "x0_mse" | "candidate_ranking" | "ranking_plus_mse" (the last two: direct only)
    mse_weight: float           # ranking_plus_mse only (> 0); 0 for the others

    @property
    def ranking(self) -> bool:
        """The loss has a ranking part."""
        return self.loss != "x0_mse"

    @property
    def combined(self) -> bool:
        return self.loss == "ranking_plus_mse"

    @property
    def method(self) -> str:
        """Method-name prefix in the results."""
        return {"x0_mse": self.kind, "candidate_ranking": "direct_rank", "ranking_plus_mse": "direct_combined"}[self.loss]

    def validate(self) -> None:
        if self.loss not in LOSSES:
            raise ConfigError(f"model.loss must be one of {LOSSES}")
        if self.ranking and self.kind != "direct":
            raise ConfigError("model.loss with a ranking part needs model.kind = direct")
        if not np.isfinite(self.mse_weight) or (self.mse_weight <= 0 if self.combined else self.mse_weight != 0):
            raise ConfigError("model.mse_weight must be > 0 for ranking_plus_mse and 0 for the other losses")
        if self.kind not in MODEL_KINDS:
            raise ConfigError(f"model.kind must be one of {MODEL_KINDS}")
        if self.direct_t < 0:
            raise ConfigError("model.direct_t >= 0")


@dataclass(frozen=True)
class PilotComparisonSection:
    bootstrap_samples: int      # paired bootstrap over whole windows (and, for comparison, over damages)
    bootstrap_seed: int
    interval: float             # e.g. 0.95
    max_recovery_drop: float    # select_mse_weight: largest accepted drop of the realised recovery (0.01 = one point)
    mse_weight_candidates: tuple[float, ...]   # select_mse_weight: every one of them must have a finished run

    def validate(self) -> None:
        if self.bootstrap_samples < 1 or self.bootstrap_seed < 0 or not 0 < self.interval < 1 \
                or not 0 <= self.max_recovery_drop < 1:
            raise ConfigError("comparison: bootstrap_samples >= 1, bootstrap_seed >= 0, 0 < interval < 1, "
                              "0 <= max_recovery_drop < 1")
        w = self.mse_weight_candidates
        if not w or len(set(w)) != len(w) or not all(np.isfinite(x) and x > 0 for x in w):
            raise ConfigError("comparison.mse_weight_candidates: distinct, finite, > 0")


@dataclass(frozen=True)
class PilotDenoiserSection:
    width: int
    layers: int
    output: str                 # "residual": x0_hat = c0 + f(...);  "direct": x0_hat = f(...)
    learning_rate: float
    max_epochs: int
    patience: int
    batch_max_nodes: int
    grad_clip_norm: float
    seed: int

    def validate(self) -> None:
        if self.output not in ("residual", "direct"):
            raise ConfigError("denoiser.output must be residual or direct")
        if min(self.width, self.layers, self.max_epochs, self.patience, self.batch_max_nodes) < 1:
            raise ConfigError("denoiser: width, layers, max_epochs, patience, batch_max_nodes >= 1")
        if not self.learning_rate > 0 or self.grad_clip_norm < 0 or self.seed < 0:
            raise ConfigError("denoiser: learning_rate > 0, grad_clip_norm >= 0, seed >= 0")


@dataclass(frozen=True)
class PilotExamplesSection:
    train_max_centres_per_damage: int     # <= encoder_training.max_centres_per_damage (pilot size)
    val_max_centres_per_damage: int
    evaluate_train: bool                  # direct only: also evaluate on the TRAINING examples (diagnostic)

    def validate(self) -> None:
        if min(self.train_max_centres_per_damage, self.val_max_centres_per_damage) < 1:
            raise ConfigError("examples: centres per damage >= 1")


@dataclass(frozen=True)
class PilotSamplingSection:
    t_stars: tuple[int, ...]
    clip_options: tuple[bool, ...]
    noise_seed: int
    selection_level: float          # the setting with the best mean-over-attacks validation recovery at this level

    def validate(self) -> None:
        if not self.t_stars or min(self.t_stars) < 0 or len(set(self.t_stars)) != len(self.t_stars):
            raise ConfigError("sampling.t_stars: distinct, >= 0")
        if not self.clip_options or len(set(self.clip_options)) != len(self.clip_options):
            raise ConfigError("sampling.clip_options: distinct booleans")
        if self.noise_seed < 0:
            raise ConfigError("sampling.noise_seed >= 0")


@dataclass(frozen=True)
class OracleCheckSection:
    """oracle_target check BEFORE any community / denoiser work (second chat 2026-12-14)."""
    groups: tuple[str, ...]             # train / validation / holdout (never test)
    level: float
    centres_per_damage: int
    size_bins: tuple[int, ...]          # neighbourhood-size bin edges (nodes), increasing

    def validate(self) -> None:
        if not self.groups or any(g not in ("train", "validation", "holdout") for g in self.groups):
            raise ConfigError("oracle_check.groups: from train / validation / holdout")
        if self.centres_per_damage < 1 or not 0 < self.level < 1:
            raise ConfigError("oracle_check: centres_per_damage >= 1, level in (0, 1)")
        if list(self.size_bins) != sorted(set(self.size_bins)) or not self.size_bins or self.size_bins[0] < 2:
            raise ConfigError("oracle_check.size_bins: increasing, distinct, >= 2")


@dataclass(frozen=True)
class DiffusionPilotConfig:
    model: PilotModelSection
    communities: PilotCommunitiesSection
    diffusion: PilotDiffusionSection
    denoiser: PilotDenoiserSection
    examples: PilotExamplesSection
    sampling: PilotSamplingSection
    comparison: PilotComparisonSection
    oracle_check: OracleCheckSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        if max(self.sampling.t_stars) >= self.diffusion.timesteps:
            raise ConfigError("sampling.t_stars must be < diffusion.timesteps")
        schedule_of(self).check_t_star(max(self.sampling.t_stars))
        if self.examples.evaluate_train and self.model.kind != "direct":
            raise ConfigError("examples.evaluate_train needs model.kind = direct")
        if self.model.direct_t >= self.diffusion.timesteps:
            raise ConfigError("model.direct_t must be < diffusion.timesteps")

    def check_against(self, base: H.HepthConfig) -> None:
        """Consistency with the encoder run's config (data, damages, examples come from there)."""
        if self.sampling.selection_level not in base.encoder_training.report_levels:
            raise ConfigError("sampling.selection_level must be one of encoder_training.report_levels")
        if self.examples.train_max_centres_per_damage > base.encoder_training.max_centres_per_damage or \
                self.examples.val_max_centres_per_damage > base.encoder_training.val_max_centres_per_damage:
            raise ConfigError("examples: centres per damage cannot exceed the encoder run's")
        if self.oracle_check.level not in base.damage.levels:
            raise ConfigError("oracle_check.level must be one of damage.levels")


def pilot_config_from_dict(raw: dict[str, Any]) -> DiffusionPilotConfig:
    config = _build(DiffusionPilotConfig, raw, prefix="")
    config.validate()
    return config


def load_pilot_config(path: str | Path) -> DiffusionPilotConfig:
    return pilot_config_from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))


def pilot_config_to_toml(config: DiffusionPilotConfig) -> str:
    lines: list[str] = []
    for section, table in config_to_dict(config).items():
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


def schedule_of(config: DiffusionPilotConfig, curvature: float = 1.0) -> DiffusionSchedule:
    return DiffusionSchedule(config.diffusion.timesteps, config.diffusion.radial_delta, curvature)


# --------------------------------------------------------------------------- encoding


def edges_of(e: HE.Example, with_removed: bool) -> np.ndarray:
    """Local edges of the example: visible ones, plus (target only) the centre's removed citations inside it."""
    edges = e.ex.edges.astype(np.int64)
    if with_removed:
        edges = np.concatenate([edges, e.ex.candidates[e.ex.label == 1].astype(np.int64)])
    return edges


@torch.no_grad()
def encode_examples(model, examples: list[HE.Example], idx: list[int], base: H.HepthConfig, device,
                    with_removed: bool = False) -> tuple[Tensor, np.ndarray]:
    """Block-diagonal encoding of several examples (frozen encoder, no sign augmentation)."""
    sizes = [len(examples[i].ex.nodes) for i in idx]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    edges = np.concatenate([edges_of(examples[i], with_removed) + offsets[j] for j, i in enumerate(idx)])
    adj = normalized_adjacency(int(offsets[-1]), edges, device, base.encoder.adjacency_norm)
    feats = torch.cat([examples[i].features for i in idx]).to(device)
    return model.encode(feats, adj), offsets


def visible_block_adjacency(examples: list[HE.Example], idx: list[int], offsets: np.ndarray, device) -> Tensor:
    """D^-1/2 (A + I) D^-1/2 of the VISIBLE edges of the batch (the denoiser's graph)."""
    edges = np.concatenate([edges_of(examples[i], False) + offsets[j] for j, i in enumerate(idx)])
    return normalized_adjacency(int(offsets[-1]), edges, device, "symmetric")


# --------------------------------------------------------------------------- communities


@dataclass
class Partition:
    labels: np.ndarray          # (n,) int64
    centres: np.ndarray         # (k, dim) float64, inside the ball
    k_rule: int
    distinct_points: int
    k: int
    seed: int
    iterations: int
    converged: bool
    sizes: np.ndarray           # (k,) nodes per community
    seconds: float

    @property
    def empty(self) -> int:
        return int((self.sizes == 0).sum())

    @property
    def ok(self) -> bool:
        return self.converged and self.empty == 0


def distinct_points(points: Tensor) -> int:
    return int(torch.unique(points.detach().to(torch.float64).cpu(), dim=0).shape[0])


def community_k(node_count: int, distinct: int, rule: str, section: PilotCommunitiesSection) -> int:
    """k = min(rule k, distinct points): never more centres than distinct points (identical points exist in
    neighbourhoods of every size; community_check 2026-12-14: 8,723 nodes -> 8,659 distinct points)."""
    return max(1, min(H.community_count(node_count, rule, section), distinct))


def community_seed(section: PilotCommunitiesSection, rule: str, e: HE.Example) -> int:
    return int(np.random.SeedSequence([section.seed, COMMUNITY_STREAM, H.COMMUNITY_RULES.index(rule), e.window,
                                       H.ATTACKS.index(e.attack), e.series, int(round(e.level * 1000)),
                                       int(e.ex.centre)]).generate_state(1)[0])


def partition(points: Tensor, rule: str, section: PilotCommunitiesSection, seed: int, curvature: float) -> Partition:
    started = time.time()
    x = points.detach().to(torch.float64).cpu()
    n, distinct = x.shape[0], distinct_points(x)
    k_rule = H.community_count(n, rule, section)
    k = community_k(n, distinct, rule, section)
    result = hyperbolic_kmeans(x, k, curvature, seed, section.max_iter, section.frechet_steps, section.frechet_tol,
                               chunk_size=section.chunk_size)
    labels = result.labels.numpy().astype(np.int64)
    return Partition(labels, result.centers.numpy().astype(np.float64), k_rule, distinct, k, seed, result.iterations,
                     bool(result.converged), np.bincount(labels, minlength=k), time.time() - started)


def array_sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def cache_key(e: HE.Example, rule: str, section: PilotCommunitiesSection, base: H.HepthConfig, encoder_sha: str) -> str:
    """Everything a partition depends on. The example's own arrays are part of the key, so a partition can only be
    read back for exactly this neighbourhood, damage and features."""
    ident = {"encoder_sha256": encoder_sha, "rule": rule, "communities": section.settings(),
             "features": config_to_dict(base.features), "eigensolver": config_to_dict(base.eigensolver),
             "geometry": config_to_dict(base.geometry), "damage": config_to_dict(base.damage),
             "radius": base.neighbourhood.radius, "window": e.window, "attack": e.attack, "series": e.series,
             "level": e.level, "centre": int(e.ex.centre),
             "arrays": array_sha(e.ex.nodes, e.ex.edges.astype(np.int64), e.features.numpy())}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


class CommunityCache:
    """Partitions by cache key, saved atomically to one file per rule (dict key -> plain arrays)."""

    def __init__(self, path: Path | None):
        self.path = None if path is None else Path(path)
        self.entries: dict[str, dict] = {}
        if self.path is not None and self.path.exists():
            self.entries = torch.load(self.path, map_location="cpu", weights_only=False)

    def get(self, key: str) -> Partition | None:
        entry = self.entries.get(key)
        return None if entry is None else Partition(**entry)

    def put(self, key: str, p: Partition) -> None:
        self.entries[key] = {f.name: getattr(p, f.name) for f in fields(p)}

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        torch.save(self.entries, tmp)
        tmp.replace(self.path)


class CommunityFailure(RuntimeError):
    def __init__(self, details: dict):
        super().__init__(f"K-means: {details['problem']} ({details})")
        self.details = details


def describe(e: HE.Example) -> dict:
    return {"window": e.window, "attack": e.attack, "series": e.series, "level": e.level, "centre": int(e.ex.centre),
            "nodes": int(len(e.ex.nodes)), "candidates": int(len(e.ex.candidates))}


def community_record(rule: str, e: HE.Example, p: Partition, key: str) -> dict:
    return {"rule": rule, **describe(e), "k_rule": p.k_rule, "distinct_points": p.distinct_points, "k": p.k,
            "seed": p.seed, "iterations": p.iterations, "converged": p.converged, "empty_communities": p.empty,
            "smallest_community": int(p.sizes.min()), "largest_community": int(p.sizes.max()),
            "seconds": p.seconds, "cache_key": key}


def check_partition(rule: str, e: HE.Example, p: Partition, key: str, sec: PilotCommunitiesSection) -> bool:
    """True if usable (a good partition, or a problematic one whose key is explicitly accepted); otherwise raises
    CommunityFailure with the example's details."""
    if p.ok or key in sec.accepted_failures:
        return True
    problem = "did not converge" if not p.converged else "empty community"
    raise CommunityFailure({"problem": problem, "rule": rule, **describe(e), "k": p.k, "k_rule": p.k_rule,
                            "distinct_points": p.distinct_points, "seed": p.seed, "iterations": p.iterations,
                            "max_iter": sec.max_iter, "sizes": p.sizes.tolist(), "cache_key": key})


def ensure_partitions(model, examples: list[HE.Example], rule: str, cfg: DiffusionPilotConfig, base: H.HepthConfig,
                      encoder_sha: str, cache: CommunityCache, device, log=print, save_every: int = 200,
                      records: list | None = None) -> list[Partition]:
    """The partition of every example (cached ones are read back). A partition that did not converge or has an
    empty community stops the run AT ONCE with CommunityFailure (cached ones are checked before anything is
    computed; a new one right after it is computed, with the cache saved first, so a resume does not recompute it),
    unless its cache key is listed in communities.accepted_failures."""
    sec = cfg.communities
    keys = [cache_key(e, rule, sec, base, encoder_sha) for e in examples]
    for i, k in enumerate(keys):                                  # cached problems first: nothing computed in vain
        p = cache.get(k)
        if p is not None:
            check_partition(rule, examples[i], p, k, sec)
    todo = [i for i, k in enumerate(keys) if cache.get(k) is None]
    started, new = time.time(), 0
    for idx in HE.batches(examples, np.array(todo, dtype=np.int64), base.encoder_training.batch_max_nodes):
        points, offsets = encode_examples(model, examples, idx, base, device)
        for j, i in enumerate(idx):
            p = partition(points[offsets[j]:offsets[j + 1]], rule, sec, community_seed(sec, rule, examples[i]),
                          base.geometry.curvature)
            cache.put(keys[i], p)
            new += 1
            if not (p.ok or keys[i] in sec.accepted_failures):
                cache.save()                                      # progress kept, then stop at once
                check_partition(rule, examples[i], p, keys[i], sec)
            if new % save_every == 0:
                cache.save()
                log(f"[communities {rule}] {new}/{len(todo)} new partitions, {time.time() - started:.0f} s")
    cache.save()
    log(f"[communities {rule}] {len(examples) - len(todo)} partitions loaded from the cache, {len(todo)} computed, "
        f"{time.time() - started:.0f} s")
    out = []
    for i, k in enumerate(keys):
        p = cache.get(k)
        check_partition(rule, examples[i], p, k, sec)
        if records is not None:
            records.append({**community_record(rule, examples[i], p, k), "accepted_failure": not p.ok})
        out.append(p)
    return out


# --------------------------------------------------------------------------- latents


@dataclass
class BatchLatents:
    c0: Tensor              # (N, dim) condition
    x0: Tensor | None       # (N, dim) target (None when not asked)
    signs: Tensor           # (N, dim)
    node_centres: Tensor    # (N, dim)
    mean: Tensor            # (N, 1)
    std: Tensor             # (N, 1)
    offsets: np.ndarray
    degenerate: list[bool]


def batch_latents(model, examples, idx, parts: list[Partition], base: H.HepthConfig, device,
                  with_target: bool) -> BatchLatents:
    geo = get_geometry(base.geometry.manifold)
    c = base.geometry.curvature
    h_c, offsets = encode_examples(model, examples, idx, base, device)
    h_t = encode_examples(model, examples, idx, base, device, with_removed=True)[0] if with_target else None
    c0s, x0s, signs, centres, means, stds, degenerate = [], [], [], [], [], [], []
    for j, i in enumerate(idx):
        sl = slice(offsets[j], offsets[j + 1])
        p = parts[i]
        mu = torch.as_tensor(p.centres, dtype=h_c.dtype, device=device)
        lab = torch.as_tensor(p.labels, device=device)
        node_mu = mu[lab]
        v_c = geo.logmap(node_mu, h_c[sl], c)
        mean, std = v_c.mean(), v_c.std() if v_c.numel() > 1 else torch.zeros((), device=device)
        deg = bool(not torch.isfinite(std) or std <= DEGENERATE_STD)
        if deg:
            std = torch.ones_like(mean)
        c0s.append((v_c - mean) / std)
        if with_target:
            x0s.append((geo.logmap(node_mu, h_t[sl], c) - mean) / std)
        signs.append(torch.sign(geo.logmap0(mu, c))[lab])
        centres.append(node_mu)
        means.append(mean.expand(sl.stop - sl.start, 1))
        stds.append(std.expand(sl.stop - sl.start, 1))
        degenerate.append(deg)
    out = BatchLatents(torch.cat(c0s), torch.cat(x0s) if with_target else None, torch.cat(signs), torch.cat(centres),
                       torch.cat(means), torch.cat(stds), offsets, degenerate)
    for name in ("c0", "x0"):
        t = getattr(out, name)
        if t is not None and not torch.isfinite(t).all():
            raise ValueError(f"non-finite {name} latents")
    return out


def to_ball(x0: Tensor, lat: BatchLatents, base: H.HepthConfig) -> Tensor:
    geo = get_geometry(base.geometry.manifold)
    return geo.expmap(lat.node_centres, x0 * lat.std + lat.mean, base.geometry.curvature)


# --------------------------------------------------------------------------- denoiser


class ConditionalGCNDenoiser(nn.Module):
    """f(x_t, c0, t | visible graph) -> x0. Input [x_t, c0] per node + a time embedding; residual pre-norm graph
    convolutions over the VISIBLE edges (as collection.diffusion.GCNDenoiser); output "residual" = c0 + f (zero-init
    output layer, so the untrained model returns the condition) or "direct" = f."""

    def __init__(self, dim: int, width: int, layers: int, output: str):
        super().__init__()
        self.output_mode = output
        self.input = nn.Linear(2 * dim, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.convs = nn.ModuleList(GraphConv(width, width) for _ in range(layers))
        self.output = nn.Linear(width, dim)
        if output == "residual":
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(self, x_t: Tensor, c0: Tensor, t_node: Tensor, adjacency: Tensor) -> Tensor:
        h = self.input(torch.cat([x_t, c0], dim=-1)) + self.time(t_node.reshape(-1, 1).to(x_t.dtype))
        for norm, conv in zip(self.norms, self.convs):
            h = h + F.gelu(conv(norm(h), adjacency))
        out = self.output(h)
        return c0 + out if self.output_mode == "residual" else out


def build_denoiser(dim: int, cfg: DiffusionPilotConfig) -> ConditionalGCNDenoiser:
    d = cfg.denoiser
    return ConditionalGCNDenoiser(dim, d.width, d.layers, d.output)


def per_node(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.repeat(values, np.diff(offsets))


def folded(shape, signs: Tensor, generator: torch.Generator, mode: str) -> Tensor:
    e = torch.randn(shape, generator=generator, dtype=torch.float32).to(signs.device, signs.dtype)
    return (e.abs() if mode == "folded" else e) * signs


def noisy(lat: BatchLatents, t: np.ndarray, schedule: DiffusionSchedule, generator, mode) -> tuple[Tensor, Tensor]:
    """x_t of the target and the per-node t / T."""
    t_node = torch.as_tensor(per_node(t, lat.offsets), device=lat.x0.device)
    a, s = schedule.coefficients(t_node, lat.x0.dtype)
    x_t = a * lat.x0 + s * folded(lat.x0.shape, lat.signs, generator, mode)
    return x_t, t_node.to(lat.x0.dtype) / schedule.timesteps


def direct_input(lat: BatchLatents, cfg: DiffusionPilotConfig) -> tuple[Tensor, Tensor]:
    """The direct model's constant inputs: zeros in place of x_t and the per-node direct_t / T. Reads neither the
    target nor any random number."""
    n = lat.c0.shape[0]
    return torch.zeros_like(lat.c0), torch.full((n,), cfg.model.direct_t / cfg.diffusion.timesteps,
                                                device=lat.c0.device, dtype=lat.c0.dtype)


def network_input(lat: BatchLatents, count: int, cfg, schedule, t_rng, generator) -> tuple[Tensor, Tensor]:
    """(x_t, t / T) of a training / validation batch of ``count`` examples for the configured model kind."""
    if cfg.model.kind == "direct":
        return direct_input(lat, cfg)
    t = t_rng.integers(0, schedule.timesteps, size=count)
    return noisy(lat, t, schedule, generator, cfg.diffusion.angular_noise)


def diffusion_loss(denoiser, model, examples, idx, parts, cfg, base, schedule, t_rng, generator, device) -> Tensor:
    lat = batch_latents(model, examples, idx, parts, base, device, with_target=True)
    x_t, t_norm = network_input(lat, len(idx), cfg, schedule, t_rng, generator)
    adj = visible_block_adjacency(examples, idx, lat.offsets, device)
    return F.mse_loss(denoiser(x_t, lat.c0, t_norm, adj), lat.x0)


def rankable(e: HE.Example) -> bool:
    """Has a covered removed citation AND a true non-edge among its candidates."""
    return bool((e.ex.label == 1).any() and (e.ex.label == 0).any())


def ranking_exclusions(examples: list[HE.Example]) -> dict[str, int]:
    """Examples by why they are in or out of the ranking loss (exclusive classes, checked in this order)."""
    out = {"used": 0, "without_candidates": 0, "without_covered_positive": 0, "without_negative": 0}
    for e in examples:
        label = e.ex.label
        out["without_candidates" if not len(label) else "without_covered_positive" if not (label == 1).any()
            else "without_negative" if not (label == 0).any() else "used"] += 1
    return out


def example_ranking_loss(logits: Tensor, label: np.ndarray) -> Tensor:
    """The formula of the module docstring for one example (needs >= 1 positive and >= 1 negative)."""
    label = torch.as_tensor(np.asarray(label), device=logits.device)
    pos, neg = logits[label == 1], logits[label == 0]
    if not len(pos) or not len(neg):
        raise ValueError("ranking loss needs a positive and a negative candidate")
    return F.softplus(torch.logsumexp(neg, dim=0) - pos).mean()           # log(e^p + S) - p = softplus(log S - p)


def batch_logits(points: Tensor, model, examples, idx, offsets: np.ndarray) -> list[Tensor]:
    """Fermi-Dirac logits of every example's candidates (differentiable in the points)."""
    sizes = [len(examples[i].ex.candidates) for i in idx]
    pairs = np.concatenate([examples[i].ex.candidates.astype(np.int64) + offsets[j] for j, i in enumerate(idx)])
    return list(torch.split(model.edge_logits(points, torch.as_tensor(pairs, device=points.device)), sizes))


def ranking_loss(denoiser, model, examples, idx, parts, cfg, base, device) -> Tensor:
    """Mean over the batch's examples of example_ranking_loss; the target encoding is not computed."""
    lat = batch_latents(model, examples, idx, parts, base, device, with_target=False)
    x_in, t_norm = direct_input(lat, cfg)
    pred = denoiser(x_in, lat.c0, t_norm, visible_block_adjacency(examples, idx, lat.offsets, device))
    logits = batch_logits(to_ball(pred, lat, base), model, examples, idx, lat.offsets)
    return torch.stack([example_ranking_loss(s, examples[i].ex.label) for s, i in zip(logits, idx)]).mean()


def combined_loss(denoiser, model, examples, idx, parts, cfg, base, device) -> tuple[Tensor, float, float]:
    """(ranking + mse_weight * x0 MSE, ranking part, unweighted MSE part) of one batch, from ONE forward pass."""
    lat = batch_latents(model, examples, idx, parts, base, device, with_target=True)
    x_in, t_norm = direct_input(lat, cfg)
    pred = denoiser(x_in, lat.c0, t_norm, visible_block_adjacency(examples, idx, lat.offsets, device))
    logits = batch_logits(to_ball(pred, lat, base), model, examples, idx, lat.offsets)
    rank = torch.stack([example_ranking_loss(s, examples[i].ex.label) for s, i in zip(logits, idx)]).mean()
    mse = F.mse_loss(pred, lat.x0)
    return rank + cfg.model.mse_weight * mse, float(rank.detach()), float(mse.detach())


@torch.no_grad()
def ranking_metrics(denoiser, model, examples, parts, cfg, base: H.HepthConfig, device) -> dict[str, float]:
    """val_rank_loss = mean over the rankable examples (the early-stopping criterion), val_rank_condition = the same for
    returning the condition (the encoder), and the recovery over ALL examples, reported only."""
    denoiser.eval()
    scores, _ = direct_scores(denoiser, model, examples, parts, cfg, base, device)
    condition = HE.model_scores(model, examples, base, device, cfg.denoiser.batch_max_nodes)
    use = [i for i, e in enumerate(examples) if rankable(e)]
    if not use:
        raise ValueError("no validation example can enter the ranking loss")
    mean = lambda ss: float(np.mean([float(example_ranking_loss(torch.as_tensor(ss[i]), examples[i].ex.label))  # noqa: E731
                                     for i in use]))
    rows = HE.evaluate(examples, scores, base.encoder_training.tie_seed, "x")
    removed = max(sum(r["m"] for r in rows), 1)
    return {"val_rank_loss": mean(scores), "val_rank_condition": mean(condition),
            "val_recovery_realised": sum(r["realised_hits"] for r in rows) / removed,
            "val_recovery_expected": sum(r["expected_hits"] for r in rows) / removed}


NODE_SETS = ("all", "centre", "candidates")


def node_sets(examples, idx, offsets: np.ndarray) -> dict[str, np.ndarray]:
    """Batch row indices of every node, of each example's CENTRE and of its CANDIDATE nodes (the other end of every
    candidate pair)."""
    centre, cand = [], []
    for j, i in enumerate(idx):
        ex = examples[i].ex
        centre.append(offsets[j] + ex.centre_local)
        c = ex.candidates.astype(np.int64)
        if len(c):
            cand.append(offsets[j] + np.unique(np.where(c[:, 0] == ex.centre_local, c[:, 1], c[:, 0])))
    return {"all": np.arange(int(offsets[-1])), "centre": np.asarray(centre, dtype=np.int64),
            "candidates": np.concatenate(cand) if cand else np.zeros(0, dtype=np.int64)}


@torch.no_grad()
def validation_metrics(denoiser, model, examples, parts, cfg, base, schedule, device) -> dict[str, float]:
    """On the validation examples with FIXED t and noise (the same every epoch), per node set (all nodes, centres,
    candidate nodes), every value = sum of squares / number of coordinates of that set (the SAME weighting):
      val_loss_<set>           x0 MSE of the network: (f(x_t, c0, t) - x0)^2
      val_identity_<set>       x0 MSE of returning the condition: (c0 - x0)^2 (no network; reference line)
      val_correction_<set>     mean square of what the network adds to the condition: (f - c0)^2
    val_loss_all is the early-stopping criterion."""
    denoiser.eval()
    t_rng = np.random.default_rng([cfg.denoiser.seed, VAL_STREAM])
    generator = torch.Generator().manual_seed(int(np.random.SeedSequence([cfg.denoiser.seed, VAL_STREAM])
                                                  .generate_state(1)[0]))
    sums = {f"{k}_{s}": 0.0 for k in ("val_loss", "val_identity", "val_correction") for s in NODE_SETS}
    counts = dict.fromkeys(NODE_SETS, 0)
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = batch_latents(model, examples, idx, parts, base, device, with_target=True)
        x_t, t_norm = network_input(lat, len(idx), cfg, schedule, t_rng, generator)
        adj = visible_block_adjacency(examples, idx, lat.offsets, device)
        pred = denoiser(x_t, lat.c0, t_norm, adj)
        per = {"val_loss": (pred - lat.x0) ** 2, "val_identity": (lat.c0 - lat.x0) ** 2,
               "val_correction": (pred - lat.c0) ** 2}
        for name, rows in node_sets(examples, idx, lat.offsets).items():
            r = torch.as_tensor(rows, dtype=torch.long, device=pred.device)
            for k, v in per.items():
                sums[f"{k}_{name}"] += float(v[r].sum())
            counts[name] += len(rows) * pred.shape[1]
    return {k: v / counts[k.rsplit("_", 1)[1]] if counts[k.rsplit("_", 1)[1]] else float("nan")
            for k, v in sums.items()}


def validation_loss(denoiser, model, examples, parts, cfg, base, schedule, device) -> float:
    """x0 MSE over all nodes (the early-stopping criterion)."""
    return validation_metrics(denoiser, model, examples, parts, cfg, base, schedule, device)["val_loss_all"]


def _save_atomic(obj, path: Path) -> None:
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_denoiser(model, train_ex, train_parts, val_ex, val_parts, rule: str, cfg: DiffusionPilotConfig,
                   base: H.HepthConfig, device, log=print, checkpoint_path=None, resume: bool = False):
    """One denoiser for one community rule. Examples without candidates are skipped (counted). Early stopping on
    the validation x0 loss (lower is better). Checkpoint after every epoch; ``resume`` continues from it."""
    d = cfg.denoiser
    schedule = schedule_of(cfg, base.geometry.curvature)
    code = H.COMMUNITY_RULES.index(rule)
    torch.manual_seed(int(np.random.SeedSequence([d.seed, code]).generate_state(1)[0]))
    t_rng = np.random.default_rng([d.seed, T_STREAM, code])
    order_rng = np.random.default_rng([d.seed, HE.ORDER_STREAM, code])
    generator = torch.Generator().manual_seed(int(np.random.SeedSequence([d.seed, NOISE_STREAM, code])
                                                  .generate_state(1)[0]))
    ranking, combined = cfg.model.ranking, cfg.model.combined
    usable = np.array([i for i, e in enumerate(train_ex) if (rankable(e) if ranking else len(e.ex.candidates))],
                      dtype=np.int64)
    if not len(usable):
        raise ValueError("no training example can enter the loss")
    denoiser = build_denoiser(base.encoder.dim, cfg).to(device)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=d.learning_rate)
    history, best, best_epoch, best_state, first = [], np.inf, -1, None, 0
    if resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        denoiser.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch, best_state = state["history"], state["best"], state["best_epoch"], state["best_state"]
        t_rng.bit_generator.state, order_rng.bit_generator.state = state["t_rng"], state["order_rng"]
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        first = state["epoch"] + 1
        log(f"[denoiser {rule}] resumed after epoch {state['epoch']}")
    val_loss0 = None
    for epoch in range(first, d.max_epochs):
        if best_epoch >= 0 and epoch - best_epoch > d.patience:
            break
        denoiser.train()
        started, losses, train_parts_of_loss = time.time(), [], []
        for idx in HE.batches(train_ex, order_rng.permutation(usable), d.batch_max_nodes):
            optimizer.zero_grad()
            if combined:
                loss, *both = combined_loss(denoiser, model, train_ex, idx, train_parts, cfg, base, device)
                train_parts_of_loss.append(both)
            elif ranking:
                loss = ranking_loss(denoiser, model, train_ex, idx, train_parts, cfg, base, device)
            else:
                loss = diffusion_loss(denoiser, model, train_ex, idx, train_parts, cfg, base, schedule, t_rng,
                                      generator, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite denoiser loss at epoch {epoch}")
            loss.backward()
            if ranking and not all(torch.isfinite(p.grad).all() for p in denoiser.parameters() if p.grad is not None):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            if d.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), d.grad_clip_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = validation_metrics(denoiser, model, val_ex, val_parts, cfg, base, schedule, device)
        if ranking:
            metrics.update(ranking_metrics(denoiser, model, val_ex, val_parts, cfg, base, device))
        if combined:
            rank_part, mse_part = np.mean(train_parts_of_loss, axis=0)
            same = [i for i, e in enumerate(val_ex) if rankable(e)]            # the examples of val_rank_loss
            on_same = validation_metrics(denoiser, model, [val_ex[i] for i in same], [val_parts[i] for i in same], cfg,
                                         base, schedule, device)
            mse, identity, weight = on_same["val_loss_all"], on_same["val_identity_all"], cfg.model.mse_weight
            metrics.update(train_rank_loss=float(rank_part), train_mse=float(mse_part), val_mse_rankable=mse,
                           val_identity_rankable=identity, val_combined_loss=metrics["val_rank_loss"] + weight * mse,
                           val_combined_condition=metrics["val_rank_condition"] + weight * identity)
        val = metrics["val_combined_loss" if combined else "val_rank_loss" if ranking else "val_loss_all"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val, **metrics,
                        "seconds": time.time() - started})
        if combined:
            log(f"[denoiser {rule}] epoch {epoch} combined loss (w = {cfg.model.mse_weight:g}) train "
                f"{history[-1]['train_loss']:.5f} = rank {metrics['train_rank_loss']:.5f} + w * MSE "
                f"{metrics['train_mse']:.5f} | val {val:.5f} = rank {metrics['val_rank_loss']:.5f} + w * MSE "
                f"{metrics['val_mse_rankable']:.5f} (condition {metrics['val_combined_condition']:.5f}) | val recovery "
                f"realised {metrics['val_recovery_realised']:.4f}")
        elif ranking:
            log(f"[denoiser {rule}] epoch {epoch} ranking loss train {history[-1]['train_loss']:.5f} | val {val:.5f} "
                f"(condition {metrics['val_rank_condition']:.5f}) | val recovery realised "
                f"{metrics['val_recovery_realised']:.4f}")
        log(f"[denoiser {rule}] epoch {epoch} train {history[-1]['train_loss']:.5f} | val all "
            f"{metrics['val_loss_all']:.5f} "
            f"(condition {metrics['val_identity_all']:.5f}) centre {metrics['val_loss_centre']:.5f} "
            f"({metrics['val_identity_centre']:.5f}) candidates {metrics['val_loss_candidates']:.5f} "
            f"({metrics['val_identity_candidates']:.5f}) | correction {metrics['val_correction_all']:.2e} "
            f"({history[-1]['seconds']:.0f} s)")
        if val < best:
            best, best_epoch, best_state = val, epoch, copy.deepcopy(denoiser.state_dict())
        if checkpoint_path is not None:
            _save_atomic({"epoch": epoch, "model": denoiser.state_dict(), "optimizer": optimizer.state_dict(),
                          "history": history, "best": best, "best_epoch": best_epoch, "best_state": best_state,
                          "t_rng": t_rng.bit_generator.state, "order_rng": order_rng.bit_generator.state,
                          "generator": generator.get_state(), "torch_rng": torch.get_rng_state()}, checkpoint_path)
        if epoch - best_epoch >= d.patience:
            break
    denoiser.load_state_dict(best_state)
    denoiser.eval()
    return denoiser, {"rule": rule, "history": history, "best_epoch": best_epoch, "best_val_loss": best,
                      "loss": cfg.model.loss, "mse_weight": cfg.model.mse_weight,
                      "ranking_examples": {"train": ranking_exclusions(train_ex),
                                           "validation_primary_level": ranking_exclusions(val_ex)} if ranking else None,
                      "epoch_selected_by": "lowest val_combined_loss = val_rank_loss + mse_weight * val_mse_rankable, "
                                           "both over the rankable validation examples at the primary level (NOT the "
                                           "recovery rate)" if combined else
                                           "lowest val_rank_loss = mean ranking loss over the rankable validation "
                                           "examples at the primary level (NOT the recovery rate, NOT the x0 MSE)"
                                           if ranking else "lowest val_loss_all = x0 MSE over all nodes of the validation examples at "
                                           "the primary level (NOT the recovery rate)",
                      "train_examples_used": int(len(usable)),
                      "train_examples_without_candidates_skipped": int(sum(not len(e.ex.candidates) for e in train_ex)),
                      "train_examples_without_covered_positive": int(sum((e.ex.label == 1).sum() == 0
                                                                         for e in train_ex)),
                      "early_stopped": best_epoch + d.patience < d.max_epochs - 1}


# --------------------------------------------------------------------------- sampling and scores


def sample_seed(cfg: DiffusionPilotConfig, e: HE.Example) -> int:
    """Start noise of one example: the same for every method, rule, t* and clip setting (paired)."""
    return int(np.random.SeedSequence([cfg.sampling.noise_seed, SAMPLE_STREAM, e.window, H.ATTACKS.index(e.attack),
                                       e.series, int(round(e.level * 1000)), int(e.ex.centre)]).generate_state(1)[0])


def _decode(x0_hat: Tensor, raw: Tensor, lat: BatchLatents, examples, idx, model, base, out: list, info: list) -> None:
    """Fill ``out`` (candidate logits) and ``info`` (size of the correction) for one batch; ``raw`` = x0_hat before
    clipping."""
    device = x0_hat.device
    points = to_ball(x0_hat, lat, base)
    for j, i in enumerate(idx):
        pairs = torch.as_tensor(examples[i].ex.candidates.astype(np.int64) + lat.offsets[j], device=device)
        out[i] = model.edge_logits(points, pairs).cpu().numpy().astype(np.float64) if len(pairs) \
            else np.zeros(0)
        sl = slice(lat.offsets[j], lat.offsets[j + 1])
        corr = (x0_hat[sl] - lat.c0[sl]) ** 2
        ex = examples[i].ex
        sets = node_sets(examples, [i], np.array([0, sl.stop - sl.start]))
        info[i] = {"max_abs_x0_hat_final": float(raw[sl].abs().max()),
                   "clipped_share_final": float((raw[sl].abs() > 1).float().mean()),
                   "degenerate_std": lat.degenerate[j],
                   **{f"correction_ms_{name}": float(corr[torch.as_tensor(rows, dtype=torch.long,
                                                                          device=corr.device)].mean())
                      if len(rows) else float("nan") for name, rows in sets.items()}}


@torch.no_grad()
def direct_scores(denoiser, model, examples, parts, cfg: DiffusionPilotConfig, base: H.HepthConfig,
                  device) -> tuple[list[np.ndarray], list[dict]]:
    """The direct model's candidate logits and per-example correction sizes (as sample_scores): one forward pass from
    the condition; the target is not computed."""
    out: list[np.ndarray | None] = [None] * len(examples)
    info: list[dict | None] = [None] * len(examples)
    denoiser.eval()
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = batch_latents(model, examples, idx, parts, base, device, with_target=False)
        x_in, t_norm = direct_input(lat, cfg)
        x0_hat = denoiser(x_in, lat.c0, t_norm, visible_block_adjacency(examples, idx, lat.offsets, device))
        _decode(x0_hat, x0_hat, lat, examples, idx, model, base, out, info)
    return out, info


@torch.no_grad()
def latent_errors(denoiser, model, examples, parts, cfg: DiffusionPilotConfig, base: H.HepthConfig, device) -> dict:
    """DIAGNOSTIC of the direct model (uses the hidden edges, never an input). Per "attack|level" and node set:
    model = x0 MSE of the network, condition = x0 MSE of returning the condition (= the encoder), correction = mean
    square of what the network added; every value = sum of squares / number of coordinates."""
    sums: dict[str, dict[str, float]] = {}
    denoiser.eval()
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = batch_latents(model, examples, idx, parts, base, device, with_target=True)
        x_in, t_norm = direct_input(lat, cfg)
        pred = denoiser(x_in, lat.c0, t_norm, visible_block_adjacency(examples, idx, lat.offsets, device))
        per = {"model": (pred - lat.x0) ** 2, "condition": (lat.c0 - lat.x0) ** 2, "correction": (pred - lat.c0) ** 2}
        for j, i in enumerate(idx):
            e = examples[i]
            acc = sums.setdefault(f"{e.attack}|{e.level}", {})
            sl = slice(lat.offsets[j], lat.offsets[j + 1])
            for name, rows in node_sets(examples, [i], np.array([0, sl.stop - sl.start])).items():
                r = torch.as_tensor(rows, dtype=torch.long, device=pred.device)
                for kind, v in per.items():
                    acc[f"{kind}_{name}"] = acc.get(f"{kind}_{name}", 0.0) + float(v[sl][r].sum())
                acc[f"n_{name}"] = acc.get(f"n_{name}", 0) + len(rows) * pred.shape[1]
    return {key: {f"{kind}_{name}": acc[f"{kind}_{name}"] / acc[f"n_{name}"] if acc[f"n_{name}"] else float("nan")
                  for kind in ("model", "condition", "correction") for name in NODE_SETS}
            for key, acc in sums.items()}


@torch.no_grad()
def sample_scores(denoiser, model, examples, parts, cfg: DiffusionPilotConfig, base: H.HepthConfig, t_star: int,
                  clip: bool, device, log=print, label: str = "") -> tuple[list[np.ndarray], list[dict]]:
    """Fermi-Dirac logits of every example's candidates after the reverse chain from the condition at t_star
    (denoiser None = the noise-only twin: x0_hat = x_t / a_t). Also per example: max |x0_hat|, the share of
    clipped coordinates and correction_ms_<set> = mean (x0_hat_final - c0)^2 over all nodes / the centre / the
    candidate nodes (what the chain changed in the condition)."""
    schedule = schedule_of(cfg, base.geometry.curvature)
    schedule.check_t_star(t_star)
    out: list[np.ndarray | None] = [None] * len(examples)
    info: list[dict | None] = [None] * len(examples)
    groups = HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes)
    started = time.time()
    for b, idx in enumerate(groups):
        lat = batch_latents(model, examples, idx, parts, base, device, with_target=False)
        noise = torch.cat([folded((len(examples[i].ex.nodes), lat.c0.shape[1]),
                                  lat.signs[lat.offsets[j]:lat.offsets[j + 1]],
                                  torch.Generator().manual_seed(sample_seed(cfg, examples[i])),
                                  cfg.diffusion.angular_noise) for j, i in enumerate(idx)])
        n = lat.c0.shape[0]
        adj = visible_block_adjacency(examples, idx, lat.offsets, device) if denoiser is not None else None
        t = torch.full((n,), t_star, device=device, dtype=torch.long)
        a, s = schedule.coefficients(t, lat.c0.dtype)
        x_t = a * lat.c0 + s * noise
        x0_hat = x_t
        for step in range(t_star, -1, -1):
            t = torch.full((n,), step, device=device, dtype=torch.long)
            a, s = schedule.coefficients(t, x_t.dtype)
            x0_hat = denoiser(x_t, lat.c0, t.to(x_t.dtype) / schedule.timesteps, adj) if denoiser is not None \
                else x_t / a
            raw = x0_hat
            if clip:
                x0_hat = x0_hat.clamp(-1.0, 1.0)
            if step > 0:
                a_prev, s_prev = schedule.coefficients(t - 1, x_t.dtype)
                x_t = a_prev * x0_hat + s_prev * (x_t - a * x0_hat) / s
        _decode(x0_hat, raw, lat, examples, idx, model, base, out, info)
        if (b + 1) % 20 == 0 or b + 1 == len(groups):
            log(f"[sample {label}] batch {b + 1}/{len(groups)}, {time.time() - started:.0f} s")
    return out, info


@torch.no_grad()
def oracle_scores(model, examples, base: H.HepthConfig, device, max_nodes: int) -> list[np.ndarray]:
    """DIAGNOSTIC that USES THE HIDDEN EDGES: logits of the encoding of the target graph (visible + the centre's
    removed citations). What decoding the diffusion's training target would give: an upper reference, never a
    method."""
    out: list[np.ndarray | None] = [None] * len(examples)
    for idx in HE.batches(examples, np.arange(len(examples)), max_nodes):
        points, offsets = encode_examples(model, examples, idx, base, device, with_removed=True)
        for j, i in enumerate(idx):
            pairs = torch.as_tensor(examples[i].ex.candidates.astype(np.int64) + offsets[j], device=device)
            out[i] = model.edge_logits(points, pairs).cpu().numpy().astype(np.float64) if len(pairs) \
                else np.zeros(0)
    return out


ZERO_TOL = 1e-7      # |value| at or below which a float32 latent coordinate counts as 0 [NO SOURCE]


def noise_variance_factor(mode: str) -> float:
    """Variance of one noise coordinate per unit s_t^2 where its sign is non-zero: |e| (folded) has variance
    1 - 2/pi (its mean sqrt(2/pi) s_t sign is the SAME at the start of sampling and in training, so it cancels in
    the offset); a Gaussian e has variance 1."""
    return 1.0 - 2.0 / np.pi if mode == "folded" else 1.0


@torch.no_grad()
def start_gap(model, examples, parts, rule: str, cfg: DiffusionPilotConfig, base: H.HepthConfig, device) -> list[dict]:
    """Diagnostic of where sampling starts vs where training puts x_{t*} (uses the hidden edges).

    Sampling starts from a_{t*} c0 + s_{t*} n, training from a_{t*} x0 + s_{t*} n, with the SAME noise law
    n = |e| * signs (folded) or e * signs. The two differ only by the offset a_{t*} (c0 - x0). Per node set - the
    CENTRE, the CANDIDATE nodes (other end of every candidate pair) and ALL nodes (second chat 2026-12-14) - reported:
      zero_noise_share_<set>         share of coordinates whose sign is 0 (sgn(logmap0(centre)) = 0): they get NO
                                     noise at any t, so any offset there is never covered by noise
      offset_zero_noise_<set>_t<t*>  mean a^2 (c0 - x0)^2 over those coordinates; also its MAX
                                     (offset_zero_noise_max_<set>_t<t*>) and the share of them with a non-zero
                                     offset (zero_noise_offset_nonzero_share_<set>, |c0 - x0| > ZERO_TOL)
      zero_noise_tangent_zero_share_<set>  share of the zero-noise coordinates where BOTH tangent vectors
                                     (condition and target, before standardisation) are 0 (|v| <= ZERO_TOL); note
                                     a tangent 0 becomes -mean / std after standardisation, not 0
      offset_ratio_<set>_t<t*>       mean a^2 (c0 - x0)^2 / (s^2 v) over the coordinates WITH noise, v = per-unit
                                     noise variance (1 - 2/pi folded, 1 Gaussian)
    A small ratio is necessary, not sufficient, for the start to look like training data: it compares squared
    offsets with the noise variance coordinate by coordinate, not the two distributions (second chat 2026-12-14).
    Also d = mean (c0 - x0)^2 per set, max |c0| and the share of condition coordinates beyond 1 (what clip cuts)."""
    schedule = schedule_of(cfg, base.geometry.curvature)
    v = noise_variance_factor(cfg.diffusion.angular_noise)
    rows = []
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = batch_latents(model, examples, idx, parts, base, device, with_target=True)
        for j, i in enumerate(idx):
            sl = slice(lat.offsets[j], lat.offsets[j + 1])
            ex = examples[i].ex
            sq = (lat.c0[sl] - lat.x0[sl]) ** 2                               # (n, dim)
            v_c = lat.c0[sl] * lat.std[sl] + lat.mean[sl]                       # tangent vectors again
            v_t = lat.x0[sl] * lat.std[sl] + lat.mean[sl]
            both_zero = (v_c.abs() <= ZERO_TOL) & (v_t.abs() <= ZERO_TOL)
            moved = sq.sqrt() > ZERO_TOL
            noisy_coord = lat.signs[sl] != 0
            cand = ex.candidates.astype(np.int64)
            other = np.unique(np.where(cand[:, 0] == ex.centre_local, cand[:, 1], cand[:, 0])) if len(cand) \
                else np.zeros(0, dtype=np.int64)
            sets = {"centre": torch.as_tensor([ex.centre_local], dtype=torch.long),
                    "candidates": torch.as_tensor(other, dtype=torch.long),
                    "all": torch.arange(sq.shape[0])}
            row = {"rule": rule, **describe(examples[i]), "covered": int((ex.label == 1).sum()),
                   "max_abs_c0": float(lat.c0[sl].abs().max()),
                   "share_abs_c0_above_1": float((lat.c0[sl].abs() > 1).float().mean()),
                   "degenerate_std": lat.degenerate[j], "noise": cfg.diffusion.angular_noise}
            for name, nodes in sets.items():
                d, has = sq[nodes], noisy_coord[nodes]
                nan = float("nan")
                none = ~has
                row[f"zero_noise_offset_nonzero_share_{name}"] = float(moved[nodes][none].float().mean()) \
                    if bool(none.any()) else nan
                row[f"zero_noise_tangent_zero_share_{name}"] = float(both_zero[nodes][none].float().mean()) \
                    if bool(none.any()) else nan
                off_max = float(d[none].max()) if bool(none.any()) else nan
                row[f"mean_sq_condition_minus_target_{name}"] = float(d.mean()) if d.numel() else nan
                row[f"zero_noise_share_{name}"] = float((~has).float().mean()) if d.numel() else nan
                on = float(d[has].mean()) if bool(has.any()) else nan
                off = float(d[~has].mean()) if bool((~has).any()) else nan
                for ts in cfg.sampling.t_stars:
                    a2, s2 = schedule.signal[ts] ** 2, schedule.noise[ts] ** 2
                    row[f"offset_ratio_{name}_t{ts}"] = a2 * on / (s2 * v) if s2 > 0 else float("inf")
                    row[f"offset_zero_noise_{name}_t{ts}"] = a2 * off
                    row[f"offset_zero_noise_max_{name}_t{ts}"] = a2 * off_max
            rows.append(row)
    return rows


def setting_name(kind: str, rule: str, t_star: int, clip: bool) -> str:
    return f"{kind}|{rule}|t{t_star}|clip{int(clip)}"


def select_setting(rows: list[dict], kinds_prefix: str, level: float) -> tuple[str, dict]:
    """The diffusion setting with the best validation recovery at ``level``, averaged over attacks, using the
    EXPECTED hits under uniform tie-breaking (stable for selection); the REALISED repair's recovery (the protocol's
    one repair with a recorded tie seed) is reported beside it. Ties: the first in sorted order. Returns (name,
    {method: {"expected": .., "realised": ..}})."""
    scores = {}
    for method in sorted({r["method"] for r in rows if r["method"].startswith(kinds_prefix)}):
        exp, real = [], []
        for attack in sorted({r["attack"] for r in rows}):
            sel = [r for r in rows if r["method"] == method and r["attack"] == attack and r["level"] == level]
            m = max(sum(r["m"] for r in sel), 1)
            exp.append(sum(r["expected_hits"] for r in sel) / m)
            real.append(sum(r["realised_hits"] for r in sel) / m)
        scores[method] = {"expected": float(np.mean(exp)), "realised": float(np.mean(real))}
    names = sorted(scores)
    best = max(names, key=lambda k: (scores[k]["expected"], -names.index(k)))
    return best, scores


def size_bin(nodes: int, edges: tuple[int, ...]) -> str:
    """Label of the neighbourhood-size bin: "<e0", "e0-e1", ..., ">=eK"."""
    if nodes < edges[0]:
        return f"<{edges[0]}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= nodes < hi:
            return f"{lo}-{hi - 1}"
    return f">={edges[-1]}"


def oracle_summary(rows: list[dict], examples_by_group: dict, size_edges: tuple[int, ...]) -> list[dict]:
    """Recovery (expected and realised, pooled: hits / ALL removed citations) per group x method x attack, per
    window and per neighbourhood-size bin; rows carry "group" and "nodes"."""
    out = []
    keys = sorted({(r["group"], r["method"], r["attack"]) for r in rows})
    for group, method, attack in keys:
        sel = [r for r in rows if (r["group"], r["method"], r["attack"]) == (group, method, attack)]
        splits = [("all", "all", sel)]
        splits += [("window", w, [r for r in sel if r["window"] == w]) for w in sorted({r["window"] for r in sel})]
        bins = sorted({size_bin(r["nodes"], size_edges) for r in sel},
                      key=lambda b: [size_bin(n, size_edges) for n in [1] + list(size_edges)].index(b))
        splits += [("size", b, [r for r in sel if size_bin(r["nodes"], size_edges) == b]) for b in bins]
        for kind, value, part in splits:
            m = sum(r["m"] for r in part)
            out.append({"group": group, "method": method, "attack": attack, "split": kind, "value": value,
                        "examples": len(part), "removed": m, "covered": sum(r["covered"] for r in part),
                        "recovery_expected": sum(r["expected_hits"] for r in part) / max(m, 1),
                        "recovery_realised": sum(r["realised_hits"] for r in part) / max(m, 1)})
    return out


def agreement(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Two methods on the SAME examples: share with the same number of realised correct edges AND share with exactly
    the same added edges (the realised repairs; second chat 2026-12-14: same count != same edges)."""
    assert len(rows_a) == len(rows_b)
    same_count = same_edges = 0
    for a, b in zip(rows_a, rows_b):
        assert (a["window"], a["attack"], a["series"], a["level"], a["centre"]) == \
            (b["window"], b["attack"], b["series"], b["level"], b["centre"])
        same_count += a["realised_hits"] == b["realised_hits"]
        ka, kb = np.sort(np.asarray(a["added_keys"]).ravel()), np.sort(np.asarray(b["added_keys"]).ravel())
        same_edges += ka.shape == kb.shape and bool(np.array_equal(ka, kb))
    n = max(len(rows_a), 1)
    return {"examples": len(rows_a), "same_correct_count": same_count / n, "same_added_edges": same_edges / n}


def _aligned(rows: list[dict], method_a: str, method_b: str) -> list[tuple[dict, dict]]:
    key = lambda r: (r["window"], r["attack"], r["level"], r["series"], r["centre"])          # noqa: E731
    a = {key(r): r for r in rows if r["method"] == method_a}
    b = {key(r): r for r in rows if r["method"] == method_b}
    if not a or set(a) != set(b):
        raise ValueError(f"{method_a} and {method_b} were not evaluated on the same examples")
    return [(a[k], b[k]) for k in sorted(a)]


def repair_similarity(rows: list[dict], method_a: str, method_b: str) -> dict:
    """Per "attack|level": how alike the REALISED repairs of two methods are. Examples where nothing can be added
    (k = 0) are identical by construction: left out and counted."""
    groups: dict[str, list] = {}
    for a, b in _aligned(rows, method_a, method_b):
        groups.setdefault(f"{a['attack']}|{a['level']}", []).append((a, b))
    out = {}
    for name, pairs in groups.items():
        used = [(set(a["added_keys"]), set(b["added_keys"])) for a, b in pairs if a["k"] > 0]
        out[name] = {"examples": len(used), "examples_k0_left_out": len(pairs) - len(used),
                     "same_added_edges": float(np.mean([a == b for a, b in used])) if used else float("nan"),
                     "mean_jaccard": float(np.mean([len(a & b) / len(a | b) for a, b in used])) if used
                     else float("nan")}
    return out


HIT_KINDS = {"expected": "expected_hits", "realised": "realised_hits"}
BOOTSTRAP_UNITS = ("window", "damage")


def paired_bootstrap(rows: list[dict], method_a: str, method_b: str, section: PilotComparisonSection) -> dict:
    """Per "attack|level" and hit kind (expected = mean over ties, realised = the repair actually made): recovery
    (hits / removed citations) of a minus b, the difference in every window, and a percentile interval per unit, both
    methods always on the same resample (second chat 2026-12-15):
      window   whole windows with all their damages - the interval to read; damages of a window share their graph
      damage   (window, series) as if independent - too narrow, reported for comparison only
    The pilot has only a few windows (six in the validation period), so the window interval is itself rough."""
    groups: dict[str, dict] = {}
    for a, b in _aligned(rows, method_a, method_b):
        d = groups.setdefault(f"{a['attack']}|{a['level']}", {}).setdefault((a["window"], a["series"]), np.zeros(3))
        d += [a["expected_hits"] - b["expected_hits"], a["realised_hits"] - b["realised_hits"], a["m"]]
    tail = 50 * (1 - section.interval)
    out = {}
    for name, damages in groups.items():
        windows: dict[int, np.ndarray] = {}
        for (w, _), d in sorted(damages.items()):
            windows[w] = windows.get(w, np.zeros(3)) + d
        units = {"window": np.array(list(windows.values())), "damage": np.array([damages[k] for k in sorted(damages)])}
        block = {}
        for col, kind in enumerate(HIT_KINDS):
            total = units["window"].sum(axis=0)
            per_window = {int(w): float(d[col] / max(d[2], 1)) for w, d in windows.items()}
            block[kind] = {"difference": float(total[col] / max(total[2], 1)), "per_window": per_window,
                           "windows_a_higher": sum(v > 0 for v in per_window.values()), "windows": len(per_window)}
            for unit, v in units.items():
                rng = np.random.default_rng(section.bootstrap_seed)
                pick = v[rng.integers(0, len(v), size=(section.bootstrap_samples, len(v)))].sum(axis=1)
                low, high = np.percentile(pick[:, col] / np.maximum(pick[:, 2], 1), [tail, 100 - tail])
                block[kind][unit] = {"low": float(low), "high": float(high), "units": len(v)}
        out[name] = block
    return out


EDGE_STATUS = {1: "recovered", 0: "negative", -1: "neutral"}


def added_edges_table(rows: list[dict], examples: list[HE.Example]) -> list[dict]:
    """One line per edge added in a realised repair, with its evaluation label as ``status``: "recovered" = one of the
    centre's removed citations; "negative" = a true non-edge; "neutral" = undecidable by our definition (another
    owner's hidden citation or an uncertain pair), NOT a wrong edge. ``rows`` = one method's rows, in the order of
    ``examples``."""
    out = []
    for r, e in zip(rows, examples, strict=True):
        c = e.ex.candidates
        keys = H.undirected_keys(e.ex.nodes[c[:, 0]], e.ex.nodes[c[:, 1]], e.node_count)
        label = dict(zip(keys.tolist(), e.ex.label.tolist()))
        for key in r["added_keys"]:
            u, v = divmod(int(key), e.node_count)
            out.append({"method": r["method"], "window": r["window"], "attack": r["attack"], "level": r["level"],
                        "series": r["series"], "centre": r["centre"], "u": u, "v": v,
                        "status": EDGE_STATUS[int(label[int(key)])]})
    return out


def untrained_check(model, examples, parts, cfg: DiffusionPilotConfig, base: H.HepthConfig, device,
                    tie_seed: int) -> dict:
    """The UNTRAINED direct model returns the condition, so it should repair as the encoder does. Scores are compared
    numerically (tangent map and back: close, not bit-equal) and the realised repairs edge by edge."""
    scores, _ = direct_scores(build_denoiser(base.encoder.dim, cfg).to(device), model, examples, parts, cfg, base,
                              device)
    encoder = HE.model_scores(model, examples, base, device, cfg.denoiser.batch_max_nodes)
    rows = HE.evaluate(examples, scores, tie_seed, "untrained") + HE.evaluate(examples, encoder, tie_seed, "encoder")
    return {"max_abs_score_difference": max((float(np.abs(a - b).max()) for a, b in zip(scores, encoder) if len(a)),
                                            default=0.0),
            "repairs": repair_similarity(rows, "untrained", "encoder")}


def example_fingerprints(examples: list[HE.Example], group: str) -> list[dict]:
    """Per example: SHA-256 of WHICH citations were removed, of the candidate pairs with their labels and k, and of the
    visible damaged neighbourhood (global node ids) - to prove that two runs used the same damages and candidates."""
    out = []
    for e in examples:
        c, n = e.ex.candidates.astype(np.int64), e.ex.nodes.astype(np.int64)
        keys = H.undirected_keys(n[c[:, 0]], n[c[:, 1]], e.node_count)
        visible = H.undirected_keys(n[e.ex.edges[:, 0]], n[e.ex.edges[:, 1]], e.node_count)
        order = np.argsort(keys)
        out.append({"group": group, "window": e.window, "attack": e.attack, "level": e.level, "series": e.series,
                    "centre": int(e.ex.centre), "removed_sha256": array_sha(np.sort(e.removed_keys.astype(np.int64))),
                    "candidates_sha256": array_sha(keys[order], e.ex.label[order].astype(np.int64),
                                                   np.array([e.ex.k, e.ex.m], dtype=np.int64)),
                    "visible_sha256": array_sha(np.sort(n), np.sort(visible))})
    return out


def select_mse_weight(reference: list[dict], candidates: dict[float, list[dict]], level: float, max_drop: float,
                      required_weights: tuple[float, ...], partial: bool = False) -> dict:
    """The rule fixed before the runs (second chat 2026-12-15), on VALIDATION rows only: among the weights whose realised
    recovery at ``level`` is at most ``max_drop`` below the pure ranking model's for EVERY attack, the largest weight.
    None when no weight passes (reported, never forced). Rows = one method's evaluation rows per run; every run must
    cover the same examples. Incomplete input is refused with what is missing: every attack of hepth.ATTACKS needs rows at
    ``level`` with removed citations and valid counts in every run, and the weights must be exactly ``required_weights``.
    ``partial`` = a small check with fewer weights: the table is made, but never a selection."""
    key = lambda r: (r["window"], r["attack"], r["level"], r["series"], r["centre"], r["m"])          # noqa: E731
    if not candidates:
        raise ValueError("no candidate weight")
    missing, extra = sorted(set(required_weights) - set(candidates)), sorted(set(candidates) - set(required_weights))
    if extra:
        raise ValueError(f"mse_weight {extra} is not among the candidates fixed before the runs {list(required_weights)}")
    if missing and not partial:
        raise ValueError(f"no run for mse_weight {missing}; all of {list(required_weights)} are needed for the choice")

    def recovery(rows, name):
        hits: dict[str, list[int]] = {}
        for r in rows:
            if r["level"] == level:
                if not (np.isfinite(r["m"]) and np.isfinite(r["realised_hits"]) and 0 <= r["realised_hits"] <= r["m"]):
                    raise ValueError(f"{name}: invalid counts (realised_hits {r['realised_hits']}, m {r['m']}) for "
                                     f"{r['attack']}, window {r['window']}, centre {r['centre']}")
                h = hits.setdefault(r["attack"], [0, 0])
                h[0] += r["realised_hits"]
                h[1] += r["m"]
        for attack in H.ATTACKS:
            if attack not in hits:
                raise ValueError(f"{name}: no results for the {attack} attack at level {level}")
            if not hits[attack][1]:
                raise ValueError(f"{name}: no removed citations for the {attack} attack at level {level}")
        if set(hits) != set(H.ATTACKS):
            raise ValueError(f"{name}: unknown attacks {sorted(set(hits) - set(H.ATTACKS))}")
        return {attack: h / m for attack, (h, m) in sorted(hits.items())}

    expected, base = sorted(map(key, reference)), recovery(reference, "ranking model")
    table = {}
    for w in sorted(candidates):
        if sorted(map(key, candidates[w])) != expected:
            raise ValueError(f"mse_weight {w}: evaluated on other examples than the ranking model")
        rate = recovery(candidates[w], f"mse_weight {w:g}")
        drop = {a: base[a] - rate[a] for a in base}
        table[w] = {"recovery": rate, "drop": drop, "passes": all(d <= max_drop + 1e-12 for d in drop.values())}
    passing = [w for w in table if table[w]["passes"]]
    return {"level": level, "max_drop": max_drop, "required_weights": list(required_weights), "ranking_recovery": base,
            "weights": table, "partial_check": partial, "selected": max(passing) if passing and not partial else None}


@dataclass(frozen=True)
class WeightChoiceConfig:
    """configs/hypstab/hepth_mse_weight_choice.toml: the rule of select_mse_weight_over_seeds."""

    level: float
    max_recovery_drop: float
    mse_weights: tuple[float, ...]
    training_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if not 0 < self.level < 1 or not 0 <= self.max_recovery_drop < 1:
            raise ConfigError("0 < level < 1 and 0 <= max_recovery_drop < 1")
        for name, values in (("mse_weights", self.mse_weights), ("training_seeds", self.training_seeds)):
            if not values or len(set(values)) != len(values):
                raise ConfigError(f"{name}: at least one value, all distinct")
        if not all(np.isfinite(w) and w > 0 for w in self.mse_weights):
            raise ConfigError("mse_weights: finite, > 0")


def load_weight_choice_config(path: str | Path) -> WeightChoiceConfig:
    with open(path, "rb") as handle:
        return _build(WeightChoiceConfig, tomllib.load(handle), prefix="")


def select_mse_weight_over_seeds(reference: dict[int, list[dict]], candidates: dict[tuple[float, int], list[dict]],
                                 rule: WeightChoiceConfig, partial: bool = False) -> dict:
    """The rule fixed on 2026-12-16 before any weight result, on VALIDATION rows only. For every training seed, weight and
    attack: drop = realised recovery of the pure ranking model minus that of the combined model WITH THE SAME SEED. A
    weight passes when its drop averaged over the seeds is at most ``rule.max_recovery_drop`` in every attack; the largest
    passing weight is selected, None when none passes. Every (weight, seed) run and every seed's ranking run must be
    there (else refused, naming what is missing); rows are checked as in select_mse_weight. ``partial`` = a table over the
    runs that exist, never a selection."""
    wanted = {(w, s) for w in rule.mse_weights for s in rule.training_seeds}
    extra = sorted(set(candidates) - wanted) + sorted(set(reference) - set(rule.training_seeds))
    if extra:
        raise ValueError(f"runs outside the rule (weight, seed): {extra}")
    missing = [f"ranking model with seed {s}" for s in rule.training_seeds if s not in reference]
    missing += [f"mse_weight {w:g} with seed {s}" for w, s in sorted(wanted - set(candidates))]
    if missing and not partial:
        raise ValueError("no finished run for: " + "; ".join(missing))
    per_seed, weights = {}, {}
    for s in rule.training_seeds:
        runs = {w: candidates[w, s] for w in rule.mse_weights if (w, s) in candidates}
        if s in reference and runs:
            per_seed[s] = select_mse_weight(reference[s], runs, rule.level, rule.max_recovery_drop, rule.mse_weights,
                                            partial=True)
    if not per_seed:
        raise ValueError("no seed has both a ranking run and a combined run")
    identity = lambda rows: sorted((r["window"], r["attack"], r["level"], r["series"], r["centre"], r["m"])  # noqa: E731
                                   for r in rows)
    if len({str(identity(reference[s])) for s in per_seed}) != 1:
        raise ValueError("the seeds were evaluated on different examples")
    for w in rule.mse_weights:
        seeds = {s: t["weights"][w] for s, t in per_seed.items() if w in t["weights"]}
        if not seeds:
            continue
        mean = {a: float(np.mean([v["drop"][a] for v in seeds.values()])) for a in H.ATTACKS}
        weights[w] = {"per_seed": {s: {"recovery": v["recovery"], "drop": v["drop"]} for s, v in seeds.items()},
                      "mean_drop": mean, "passes": all(d <= rule.max_recovery_drop + 1e-12 for d in mean.values())}
    passing = [w for w, v in weights.items() if v["passes"]]
    return {"rule": {"level": rule.level, "max_recovery_drop": rule.max_recovery_drop,
                     "mse_weights": list(rule.mse_weights), "training_seeds": list(rule.training_seeds)},
            "ranking_recovery": {s: t["ranking_recovery"] for s, t in per_seed.items()}, "weights": weights,
            "missing": missing, "partial_check": partial,
            "selected": max(passing) if passing and not partial else None}
