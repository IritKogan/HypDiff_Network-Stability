"""Pilot (students, 2026-12-01): start the reverse chain from NOISE ONLY instead of from the damaged embedding.

Why: the stage A diagnosis showed that the trained denoiser removes the noise and returns to what lies underneath it,
i.e. to the DAMAGED embedding (block-separation AUC complete 0.910, damaged 0.767, damaged after the network
0.758-0.762). Here the damaged positions are dropped; only a FRAME is kept from a graph:

  frame (from one graph: the complete graph in part A, the damaged graph in part B)
    h        = encoder(graph)                     features AND adjacency from the same graph's visible edges
    centres  = K-means(h, k), seed SeedSequence([community.seed, k, graph index])   (diffusion.graph_latent)
    v_i      = logmap_{centre(i)}(h_i);  mean, std = ONE scalar mean / std of all v of this graph
    signs_i  = sgn(logmap0(centre(i)))           (folded angular-noise direction, paper App. C.1)

  start state at t_start (999 = the last step of T = 1000):
    x0_start = (0 - mean) / std  in every coordinate  = every node EXACTLY at its community centre (v = 0)
    x_start  = a_t x0_start + s_t |e| signs,  e ~ N(0, I)  (the paper's q_sample applied to x0_start; noise drawn by
               repair.reverse_chain from the given seed, so "with network" and "without network" get the SAME e)

  then the existing chain t_start -> 0 (repair.reverse_chain, unchanged):
    with network     x0_hat = f(x_t, t)       ("diffusion")
    without network  x0_hat = x_t / a_t       ("guidance_only": the noise is never removed)
    + optional clip and known-edge guidance, deterministic DDIM step; decode with Fermi-Dirac.

Nothing of the current method is changed: this module only builds a different start for the SAME chain.
Training never showed the network this start: in training x_999 = 0.39 x0 + s |e| signs with x0 of std 1 (the real
spread of the nodes around their centres), here x0 has no spread at all (only the scalar -mean / std).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
import tomllib
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from hypstab.collection.config import CollectionConfig
from hypstab.collection.data import CollectionGraph
from hypstab.collection.diffusion import GraphLatent, coefficients, folded_noise, graph_latent, schedule_of
from hypstab.collection.encoder import encode_graphs
from hypstab.collection.realism import added_jaccard_diversity, adjacency_from_keys
from hypstab.collection.repair import (
    RepairSetting,
    StackedLatents,
    candidate_pairs,
    fermi_dirac_scores,
    reverse_chain,
    top_m_keys,
)
from hypstab.data.split import pair_keys
from hypstab.geometry import get_geometry
from hypstab.metrics import roc_auc

ARCHITECTURES = ("mlp", "attention")      # gcn needs an adjacency: not defined for a start without a damaged graph


# --------------------------------------------------------------------------- pilot config (strict)


class PilotConfigError(ValueError):
    pass


@dataclass(frozen=True)
class NoiseStartPilotConfig:
    validation_graphs: int          # first N validation graphs (the same as stage A's selection)
    real_reference_graphs: int      # next N validation graphs: "real vs real" MMD floor (never repaired)
    reconstructions: int            # K repairs / samples per graph
    t_start: int                    # start of the chain (999 = last step)
    architecture: str
    attention_layers: int
    k_values: tuple[int, ...]
    clip_x0: bool
    guidance: tuple[float, ...]     # part B only (part A has no known edges)
    current_t_star: int             # the CURRENT method (start from the damaged embedding), for the comparison
    damage_fraction: float
    series: int

    def validate(self, config: CollectionConfig) -> None:
        if self.validation_graphs < 1 or self.reconstructions < 2 or self.series < 1:
            raise PilotConfigError("validation_graphs >= 1, reconstructions >= 2, series >= 1 required")
        if self.real_reference_graphs < 0:
            raise PilotConfigError("real_reference_graphs must be >= 0")
        if self.validation_graphs + self.real_reference_graphs > config.split.validation_graphs:
            raise PilotConfigError("validation_graphs + real_reference_graphs exceed the validation split")
        if self.architecture not in ARCHITECTURES:
            raise PilotConfigError(f"architecture must be one of {ARCHITECTURES}, got {self.architecture!r}")
        if (self.architecture == "attention") != (self.attention_layers > 0):
            raise PilotConfigError("attention_layers must be > 0 exactly for the attention denoiser")
        if not self.k_values or any(k not in config.community.k_candidates for k in self.k_values):
            raise PilotConfigError(f"k_values must be trained k values {list(config.community.k_candidates)}")
        if not self.guidance or any(not (np.isfinite(g) and g >= 0) for g in self.guidance):
            raise PilotConfigError("guidance must be a non-empty list of finite values >= 0")
        schedule = schedule_of(config)
        for name in ("t_start", "current_t_star"):
            value = getattr(self, name)
            if not 1 <= value < config.diffusion.timesteps:
                raise PilotConfigError(f"{name} must be in [1, {config.diffusion.timesteps - 1}]")
            schedule.check_t_star(value)
        if not 0 < self.damage_fraction < 1:
            raise PilotConfigError("damage_fraction must be in (0, 1)")


def load_pilot_config(path: str | Path, config: CollectionConfig) -> tuple[NoiseStartPilotConfig, str]:
    """(config, raw text). Every key of [pilot] is required; unknown keys are rejected."""
    text = Path(path).read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    if set(raw) != {"pilot"}:
        raise PilotConfigError(f"expected exactly one table [pilot], got {sorted(raw)}")
    table = raw["pilot"]
    names = [f.name for f in fields(NoiseStartPilotConfig)]
    missing, unknown = set(names) - set(table), set(table) - set(names)
    if missing or unknown:
        raise PilotConfigError(f"missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    values: dict[str, Any] = {}
    for f in fields(NoiseStartPilotConfig):
        value = table[f.name]
        if f.name in ("k_values", "guidance"):
            if not isinstance(value, list):
                raise PilotConfigError(f"{f.name} must be a list")
            value = tuple(int(v) if f.name == "k_values" else float(v) for v in value)
        elif f.name == "clip_x0":
            if not isinstance(value, bool):
                raise PilotConfigError("clip_x0 must be true / false")
        elif f.name in ("architecture",):
            if not isinstance(value, str):
                raise PilotConfigError("architecture must be a string")
        elif f.name == "damage_fraction":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise PilotConfigError("damage_fraction must be a number")
            value = float(value)
        elif not isinstance(value, int) or isinstance(value, bool):
            raise PilotConfigError(f"{f.name} must be an integer")
        values[f.name] = value
    pilot = NoiseStartPilotConfig(**values)
    pilot.validate(config)
    return pilot, text


# --------------------------------------------------------------------------- the start state


def centre_x0(stacked: StackedLatents) -> Tensor:
    """x0 of a node placed exactly at its community centre: v = 0 -> x0 = (0 - mean) / std, every coordinate."""
    return (-stacked.mean / stacked.std).expand_as(stacked.x0).clone()


def start_from_centres(stacked: StackedLatents) -> StackedLatents:
    """The same frame (centres, mean, std, signs) with the node positions replaced by the centres."""
    return replace(stacked, x0=centre_x0(stacked))


def start_state(stacked: StackedLatents, t_start: int, noise_seed: int, config: CollectionConfig,
                device: torch.device) -> Tensor:
    """x_{t_start} exactly as repair.reverse_chain builds it (same generator, same first draw)."""
    schedule = schedule_of(config)
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    t = torch.full((stacked.x0.shape[0],), t_start, device=device, dtype=torch.long)
    a, s = coefficients(schedule, t, stacked.x0.dtype)
    return a * stacked.x0 + s * folded_noise(stacked.signs, generator, config.diffusion.angular_noise)


@dataclass
class Frame:
    latents: list[GraphLatent]
    stacked: StackedLatents        # positions = the encoded graph (current method)
    start: StackedLatents          # positions = the community centres (noise start)


@torch.no_grad()
def build_frames(encoder: nn.Module, graphs: list[CollectionGraph], visible: list[np.ndarray], k: int,
                 reconstructions: int, config: CollectionConfig, device: torch.device) -> Frame:
    """Encode every graph from ITS visible edges (features and adjacency), K-means, frame of the chain."""
    embeddings = encode_graphs(encoder, graphs, visible, config, device)
    latents = [graph_latent(e, g.index, k, config) for e, g in zip(embeddings, graphs)]
    stacked = StackedLatents.build(latents, reconstructions)
    return Frame(latents, stacked, start_from_centres(stacked))


def run_chain(frame: Frame, denoiser: nn.Module | None, pilot: NoiseStartPilotConfig, k: int, guidance: float,
              known_edges: list[np.ndarray], noise_seed: int, config: CollectionConfig, device: torch.device,
              from_noise: bool, t_star: int | None = None, clip_x0: bool | None = None) -> Tensor:
    """Final ball points (B*K, n, dim). from_noise: start at the centres (t_start); else the current method."""
    setting = RepairSetting("diffusion" if denoiser is not None else "guidance_only", pilot.architecture,
                            pilot.attention_layers, k,
                            pilot.t_start if t_star is None else t_star, guidance,
                            pilot.clip_x0 if clip_x0 is None else clip_x0)
    stacked = frame.start if from_noise else frame.stacked
    x0_hat = reverse_chain(stacked, denoiser, setting, known_edges, noise_seed, config, device)
    return stacked.to_ball(x0_hat, config)


# --------------------------------------------------------------------------- provenance


def frame_provenance(frame: Frame, graphs: list[CollectionGraph], visible: list[np.ndarray], source: str,
                     pilot: NoiseStartPilotConfig, noise_seed: int, config: CollectionConfig,
                     device: torch.device, k: int, example_node: int = 0) -> dict:
    """Where every part of the start comes from, per graph, plus one worked node of the first graph."""
    schedule = schedule_of(config)
    t = torch.tensor([pilot.t_start], device=device)
    a, s = (float(v) for v in schedule.coefficients(t, torch.float64))
    x_start = start_state(frame.start, pilot.t_start, noise_seed, config, device)
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    e = torch.randn(frame.start.signs.shape, dtype=frame.start.signs.dtype, device=device, generator=generator)
    per_graph = []
    for b, (lat, g, v) in enumerate(zip(frame.latents, graphs, visible)):
        sizes = np.bincount(lat.labels.cpu().numpy(), minlength=k)
        per_graph.append(dict(
            graph_index=int(g.index), source=source, visible_edges=int(len(v)), original_edges=int(len(g.edges)),
            features=f"{config.features.mode} (pe_dim {config.features.pe_dim}) from the {source}'s visible edges",
            kmeans=f"k = {k}, seed SeedSequence([{config.community.seed}, {k}, {g.index}]), on the {source}'s embedding",
            community_sizes=sizes.tolist(), tangent_mean=float(lat.mean), tangent_std=float(lat.std),
            x0_start_value=float(-lat.mean / lat.std)))
    row = 0                                       # graph 0, reconstruction 0
    node = example_node
    lat = frame.latents[0]
    example = dict(
        graph_index=int(graphs[0].index), reconstruction=0, node=node, community=int(lat.labels[node]),
        first_coordinates=3,
        encoded_x0=lat.x0[node, :3].tolist(),
        centre_in_ball=lat.node_centers[node, :3].tolist(),
        sign_of_logmap0_centre=frame.start.signs[row, node, :3].tolist(),
        x0_start=frame.start.x0[row, node, :3].tolist(),
        noise_e=e[row, node, :3].tolist(),
        folded_noise=(e.abs() * frame.start.signs)[row, node, :3].tolist(),
        x_start=x_start[row, node, :3].tolist(),
        check="x_start = a * x0_start + s * |e| * sign")
    return dict(t_start=pilot.t_start, a_t=a, s_t=s, noise_seed=int(noise_seed),
                noise_rule="torch.Generator(seed); e = randn(B*K, n, dim); folded: |e| * signs (repair.reverse_chain)",
                x0_start_rule="every node at its community centre: tangent v = 0 -> x0 = (0 - mean) / std",
                start_spread_rule=("training at t = 999: x = a x0 + s |e| signs with x0 std 1; here x0 = constant, "
                                   "so the start has variance s^2 only (no a^2 part)"),
                graphs=per_graph, worked_example=example)


# --------------------------------------------------------------------------- measures


def block_separation_auc(points: Tensor, blocks: np.ndarray, config: CollectionConfig) -> float:
    """AUC that same-block pairs are closer than other pairs (TRUE blocks: analysis only), one point set."""
    geo = get_geometry(config.geometry.manifold)
    n = points.shape[0]
    u, v = np.triu_indices(n, k=1)
    sq = geo.sqdistance(points[u], points[v], config.geometry.curvature).detach().cpu().numpy()
    same = blocks[u] == blocks[v]
    return roc_auc(-sq[same], -sq[~same])


def generation_measures(points: Tensor, graphs: list[CollectionGraph], reconstructions: int,
                        config: CollectionConfig) -> tuple[dict, list[np.ndarray]]:
    """Part A: per graph, the M = |E| best pairs over ALL pairs of each sample (no damaged graph)."""
    n = graphs[0].node_count
    all_pairs = candidate_pairs(np.zeros((0, 2), dtype=np.int64), n)
    k = reconstructions
    true_hits = within = total = 0
    diversity, aucs, adjacency = [], [], []
    for b, g in enumerate(graphs):
        rows = points[b * k:(b + 1) * k]
        scores = fermi_dirac_scores(rows, all_pairs, config)
        added = top_m_keys(scores, all_pairs, len(g.edges), n)
        true_keys = pair_keys(g.edges, n)
        true_hits += int(np.isin(added, true_keys).sum())
        within += int((g.blocks[added // n] == g.blocks[added % n]).sum())
        total += added.size
        diversity.append(added_jaccard_diversity(added))
        aucs += [block_separation_auc(r, g.blocks, config) for r in rows]
        adjacency += [adjacency_from_keys(row, n) for row in added]
    return dict(edges_per_sample=total / (len(graphs) * k),
                share_of_original_edges=true_hits / total,     # generated edges that are edges of THIS graph
                share_within_block=within / total,
                block_separation_auc=float(np.mean(aucs)),
                diversity_mean_jaccard=float(np.mean(diversity))), adjacency


def repair_measures(graphs: list[CollectionGraph], visible: list[np.ndarray], removed: list[np.ndarray],
                    added: list[np.ndarray]) -> tuple[dict, list[np.ndarray]]:
    """Part B: recovered / wrong edges of K repairs per damaged graph (block labels: analysis only)."""
    n = graphs[0].node_count
    hit_w = hit_b = tot_w = tot_b = wrong = wrong_between = added_between = added_total = 0
    per_repair_recovered, per_repair_wrong, diversity, adjacency = [], [], [], []
    for g, v, r, rows in zip(graphs, visible, removed, added):
        removed_keys = pair_keys(r, n)
        within_removed = g.blocks[r[:, 0]] == g.blocks[r[:, 1]]
        hits = np.stack([np.isin(removed_keys, row) for row in rows])          # (K, m)
        hit_w += int(hits[:, within_removed].sum())
        hit_b += int(hits[:, ~within_removed].sum())
        tot_w += int(within_removed.sum()) * len(rows)
        tot_b += int((~within_removed).sum()) * len(rows)
        is_removed = np.isin(rows, removed_keys)                                # (K, m) added pair was removed
        between = g.blocks[rows // n] != g.blocks[rows % n]
        wrong += int((~is_removed).sum())
        wrong_between += int((~is_removed & between).sum())
        added_between += int(between.sum())
        added_total += rows.size
        per_repair_recovered += is_removed.sum(axis=1).tolist()
        per_repair_wrong += (~is_removed).sum(axis=1).tolist()
        diversity.append(added_jaccard_diversity(rows))
        vis_keys = pair_keys(v, n)
        adjacency += [adjacency_from_keys(np.concatenate([vis_keys, row]), n) for row in rows]
    return dict(return_rate=(hit_w + hit_b) / (tot_w + tot_b),
                return_rate_within=hit_w / max(tot_w, 1), return_rate_between=hit_b / max(tot_b, 1),
                recovered_per_repair=float(np.mean(per_repair_recovered)),
                wrong_per_repair=float(np.mean(per_repair_wrong)),
                wrong_share_between_block=wrong_between / max(wrong, 1),
                added_share_between_block=added_between / max(added_total, 1),
                diversity_mean_jaccard=float(np.mean(diversity))), adjacency


def top_m_from_points(points: Tensor, visible: list[np.ndarray], removed: list[np.ndarray], reconstructions: int,
                      config: CollectionConfig) -> list[np.ndarray]:
    """(K, m) added pair keys per damaged graph: the m best NON-visible pairs (the current top-m rule)."""
    n = points.shape[1]
    out = []
    for b, (v, r) in enumerate(zip(visible, removed)):
        cand = candidate_pairs(v, n)
        scores = fermi_dirac_scores(points[b * reconstructions:(b + 1) * reconstructions], cand, config)
        if not np.isfinite(scores).all():
            raise RuntimeError("non-finite repair scores")
        out.append(top_m_keys(scores, cand, len(r), n))
    return out


# --------------------------------------------------------------------------- pilot 2: per-pair frequencies


@dataclass(frozen=True)
class FrequencyPilotConfig:
    """Pilot 2 (students, 2026-12-01 evening): start x step x guidance x network, per-pair frequencies saved."""
    validation_graphs: int
    reconstructions: int
    architecture: str
    attention_layers: int
    k: int
    clip_x0: bool
    starts: tuple[str, ...]              # "damaged" (current method) | "centres" (community centres + noise)
    t_values: tuple[int, ...]            # the same steps for every start (fair comparison)
    guidance: tuple[float, ...]
    diagnostic_complete_frame: bool      # also repair with the frame of the COMPLETE graph (analysis only)
    diagnostic_t: int
    diagnostic_guidance: tuple[float, ...]
    frequency_bins: tuple[int, ...]      # left edges of the count bins (counts out of reconstructions)
    damage_fraction: float
    series: int

    def validate(self, config: CollectionConfig) -> None:
        if self.validation_graphs < 1 or self.reconstructions < 2 or self.series < 1:
            raise PilotConfigError("validation_graphs >= 1, reconstructions >= 2, series >= 1 required")
        if self.validation_graphs > config.split.validation_graphs:
            raise PilotConfigError("validation_graphs exceeds the validation split")
        if self.architecture not in ARCHITECTURES:
            raise PilotConfigError(f"architecture must be one of {ARCHITECTURES}, got {self.architecture!r}")
        if (self.architecture == "attention") != (self.attention_layers > 0):
            raise PilotConfigError("attention_layers must be > 0 exactly for the attention denoiser")
        if self.k not in config.community.k_candidates:
            raise PilotConfigError(f"k must be a trained k {list(config.community.k_candidates)}")
        if not self.starts or set(self.starts) - {"damaged", "centres"} or len(set(self.starts)) != len(self.starts):
            raise PilotConfigError("starts must be distinct values of 'damaged' / 'centres'")
        for name in ("guidance", "diagnostic_guidance"):
            values = getattr(self, name)
            if not values or any(not (np.isfinite(g) and g >= 0) for g in values):
                raise PilotConfigError(f"{name} must be a non-empty list of finite values >= 0")
        schedule = schedule_of(config)
        for t in self.t_values + (self.diagnostic_t,):
            if not 1 <= t < config.diffusion.timesteps:
                raise PilotConfigError(f"steps must be in [1, {config.diffusion.timesteps - 1}], got {t}")
            schedule.check_t_star(t)
        if not self.t_values or len(set(self.t_values)) != len(self.t_values):
            raise PilotConfigError("t_values must be distinct and non-empty")
        bins = self.frequency_bins
        if not bins or bins[0] != 0 or list(bins) != sorted(set(bins)) or bins[-1] > self.reconstructions:
            raise PilotConfigError("frequency_bins must start at 0, increase, and be <= reconstructions")
        if not 0 < self.damage_fraction < 1:
            raise PilotConfigError("damage_fraction must be in (0, 1)")


def _strict_table(path: str | Path, cls) -> tuple[dict, str]:
    text = Path(path).read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    if set(raw) != {"pilot"}:
        raise PilotConfigError(f"expected exactly one table [pilot], got {sorted(raw)}")
    names = {f.name for f in fields(cls)}
    missing, unknown = names - set(raw["pilot"]), set(raw["pilot"]) - names
    if missing or unknown:
        raise PilotConfigError(f"missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    return raw["pilot"], text


def load_frequency_pilot_config(path: str | Path, config: CollectionConfig) -> tuple[FrequencyPilotConfig, str]:
    table, text = _strict_table(path, FrequencyPilotConfig)
    lists = {"starts": str, "t_values": int, "guidance": float, "diagnostic_guidance": float,
             "frequency_bins": int}
    values: dict[str, Any] = {}
    for f in fields(FrequencyPilotConfig):
        value = table[f.name]
        if f.name in lists:
            if not isinstance(value, list) or any(isinstance(v, bool) for v in value):
                raise PilotConfigError(f"{f.name} must be a list")
            kind = lists[f.name]
            if kind is int and any(not isinstance(v, int) for v in value):
                raise PilotConfigError(f"{f.name} must be a list of integers")
            if kind is str and any(not isinstance(v, str) for v in value):
                raise PilotConfigError(f"{f.name} must be a list of strings")
            value = tuple(kind(v) for v in value)
        elif f.name in ("clip_x0", "diagnostic_complete_frame"):
            if not isinstance(value, bool):
                raise PilotConfigError(f"{f.name} must be true / false")
        elif f.name == "architecture":
            if not isinstance(value, str):
                raise PilotConfigError("architecture must be a string")
        elif f.name == "damage_fraction":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise PilotConfigError("damage_fraction must be a number")
            value = float(value)
        elif not isinstance(value, int) or isinstance(value, bool):
            raise PilotConfigError(f"{f.name} must be an integer")
        values[f.name] = value
    pilot = FrequencyPilotConfig(**values)
    pilot.validate(config)
    return pilot, text


def pair_counts(added: np.ndarray, candidate_keys: np.ndarray) -> np.ndarray:
    """For every candidate pair (sorted keys): in how many of the K repairs it was added."""
    position = np.searchsorted(candidate_keys, added.ravel())
    if not np.array_equal(candidate_keys[position], added.ravel()):
        raise ValueError("an added pair is not a candidate pair")
    return np.bincount(position, minlength=len(candidate_keys)).astype(np.int64)


def frequency_measures(graphs: list[CollectionGraph], visible: list[np.ndarray], removed: list[np.ndarray],
                       counts: list[np.ndarray], bins: tuple[int, ...]) -> dict:
    """Does a pair that is added in MANY repairs tend to be an original (removed) edge?

    Over the candidate pairs of each damaged graph (all non-visible pairs = removed edges + true non-edges):
    - frequency_auc: P(count of a removed edge > count of a non-edge) (+ half the ties), per graph, then the mean;
    - per count bin (left edges ``bins``): number of pairs and the share of removed edges among them, pooled;
    - reference_block_auc: the same AUC for the score "same TRUE block" (analysis only; what a method that knows
      only the blocks can reach).
    """
    n = graphs[0].node_count
    aucs, block_aucs = [], []
    edges = list(bins) + [np.inf]
    in_bin = np.zeros(len(bins), dtype=np.int64)
    removed_in_bin = np.zeros(len(bins), dtype=np.int64)
    for g, v, r, c in zip(graphs, visible, removed, counts):
        cand = candidate_pairs(v, n)
        is_removed = np.isin(cand[:, 0] * n + cand[:, 1], pair_keys(r, n))
        aucs.append(roc_auc(c[is_removed], c[~is_removed]))
        same = (g.blocks[cand[:, 0]] == g.blocks[cand[:, 1]]).astype(float)
        block_aucs.append(roc_auc(same[is_removed], same[~is_removed]))
        which = np.searchsorted(edges, c, side="right") - 1
        in_bin += np.bincount(which, minlength=len(bins))
        removed_in_bin += np.bincount(which[is_removed], minlength=len(bins))
    labels = [f"{lo}-{int(hi) - 1}" if np.isfinite(hi) else f"{lo}+" for lo, hi in zip(edges, edges[1:])]
    return dict(frequency_auc=float(np.mean(aucs)), reference_block_auc=float(np.mean(block_aucs)),
                frequency_bins={lab: dict(pairs=int(p), share_original=(float(o) / p if p else None))
                                for lab, p, o in zip(labels, in_bin, removed_in_bin)})
