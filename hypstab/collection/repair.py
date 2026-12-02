"""Stages 6-8 (Decision 15): damage a graph, generate K repaired graphs, count which removed edges came back.

Damage (stage 6): the pool is ALL edges of a test / validation graph (never seen in training). Series come from
hypstab/experiment/damage.make_damage_series (same nested cumulative rule and attacks as the single-graph code) with
the seed SeedSequence([perturbation.seed, graph index]) -> different, reproducible series per graph.

Repair (stage 7), for one damaged graph (visible edges O, m = number of removed edges), K reconstructions at once:
  1. encode the damaged graph (features from O), K-means with k communities (CPU), latent x0_d (diffusion.py);
  2. x_{t*} = a_{t*} x0_d + s_{t*} |e| signs                        (paper q_sample; noise seeded per graph / series /
                                                                     level, the SAME for every method -> paired);
  3. for t = t*, ..., 0 (ALL steps):  x0_hat = f(x_t, t)  [clip to [-1, 1] if chosen]
         guidance: x0_hat <- x0_hat - g * grad( mean over KNOWN edges of -log sigmoid(logit) )   (never non-edges)
         if t > 0:  x_{t-1} = a_{t-1} x0_hat + s_{t-1} (x_t - a_t x0_hat) / s_t          (deterministic DDIM step =
                                                                     the exact-inverse chain of hypstab "iterative")
  4. decode the final x0_hat with Fermi-Dirac and add the m best NON-visible pairs (ties: lower pair key first).
Methods on the same damaged graphs: "diffusion" (a trained denoiser), "guidance_only" (no network: x0_hat = x_t /
a_t, so the noise is never removed - noise + known-edge guidance only), "no_diffusion" (decode the encoding),
"clamp_only" (decode clip(x0_d) - the clip step alone), "common_neighbours", "adamic_adar" (scores from O). The last
four are deterministic: their K repairs are identical (reported as such).

Counting (stage 8): a removed edge "came back" in a repair if it is among the m added pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from hypstab.collection.config import CollectionConfig
from hypstab.collection.data import CollectionGraph
from hypstab.collection.diffusion import (
    GraphLatent,
    block_adjacency,
    build_denoiser,
    coefficients,
    community_count,
    folded_noise,
    graph_latent,
    pad_stack,
    schedule_of,
)
from hypstab.collection.encoder import encode_graphs
from hypstab.data.split import pair_keys
from hypstab.experiment.damage import DamageSeries, make_damage_series
from hypstab.geometry import get_geometry

METHODS = ("diffusion", "guidance_only", "no_diffusion", "clamp_only", "common_neighbours", "adamic_adar")
DETERMINISTIC = ("no_diffusion", "clamp_only", "common_neighbours", "adamic_adar")
REPAIR_NOISE_STREAM = 21


# --------------------------------------------------------------------------- stage 6: damage


def graph_damage_seed(perturbation_seed: int, graph_index: int) -> int:
    return int(np.random.SeedSequence([perturbation_seed, graph_index]).generate_state(1, dtype=np.uint32)[0])


def damage_series_for_graph(graph: CollectionGraph, damage_fractions, attacks, series: int,
                            perturbation_seed: int) -> dict[str, list[DamageSeries]]:
    """Nested cumulative series over ALL edges of one graph (pool = the graph's edges)."""
    return make_damage_series(graph.edges, graph.edges, graph.node_count, damage_fractions, attacks, series,
                              graph_damage_seed(perturbation_seed, graph.index))


def split_damage(graph: CollectionGraph, series: DamageSeries, level: int) -> tuple[np.ndarray, np.ndarray]:
    """(visible edges, removed edges) of one series at one level."""
    removed_index = series.removed_pool_indices(level)
    mask = np.ones(len(graph.edges), dtype=bool)
    mask[removed_index] = False
    return graph.edges[mask], graph.edges[removed_index]


# --------------------------------------------------------------------------- settings / loading


@dataclass(frozen=True)
class RepairSetting:
    method: str
    architecture: str = ""
    attention_layers: int = 0
    k: int = 0
    t_star: int = 0
    guidance: float = 0.0
    clip_x0: bool = False
    community_rule: str = ""     # "" = the same k for every graph (SBM); "per_size" / "fixed" = k from each graph's
                                 # size with value ``k`` (PROTEINS, Decision 16 item 3; diffusion.community_count)

    def k_for(self, node_count: int) -> int:
        return community_count(node_count, self.community_rule, self.k) if self.community_rule else self.k

    @property
    def community(self) -> str:
        if not self.community_rule:
            return f"k{self.k}"
        return f"s{self.k}" if self.community_rule == "per_size" else f"k{self.k}fixed"

    @property
    def name(self) -> str:
        if self.community_rule:
            c = self.community
            if self.method == "diffusion":
                return (f"diffusion_{self.architecture}_L{self.attention_layers}_{c}_t{self.t_star}"
                        f"_g{self.guidance:g}_clip{int(self.clip_x0)}")
            if self.method == "guidance_only":
                return f"guidance_only_{c}_t{self.t_star}_g{self.guidance:g}_clip{int(self.clip_x0)}"
            if self.method == "clamp_only":
                return f"clamp_only_{c}"
            return self.method
        if self.method == "diffusion":
            return (f"diffusion_{self.architecture}_L{self.attention_layers}_k{self.k}_t{self.t_star}"
                    f"_g{self.guidance:g}_clip{int(self.clip_x0)}")
        if self.method == "guidance_only":
            return f"guidance_only_k{self.k}_t{self.t_star}_g{self.guidance:g}_clip{int(self.clip_x0)}"
        if self.method == "clamp_only":
            return f"clamp_only_k{self.k}"
        return self.method


def denoiser_name(setting: RepairSetting) -> str:
    return f"{setting.architecture}_L{setting.attention_layers}_k{setting.k}"


def load_denoiser(denoiser_dir: str | Path, setting: RepairSetting, dim: int, config: CollectionConfig,
                  device: torch.device) -> nn.Module:
    model = build_denoiser(setting.architecture, dim, config, setting.attention_layers)
    model.load_state_dict(torch.load(Path(denoiser_dir) / f"{denoiser_name(setting)}.pt", map_location=device))
    return model.to(device).eval()


# --------------------------------------------------------------------------- scoring helpers


def candidate_pairs(visible_edges: np.ndarray, node_count: int) -> np.ndarray:
    """All pairs u < v that are NOT visible edges (removed edges and true non-edges), in pair-key order."""
    u, v = np.triu_indices(node_count, k=1)
    keys = u.astype(np.int64) * node_count + v
    keep = ~np.isin(keys, pair_keys(visible_edges, node_count))
    return np.stack([u[keep], v[keep]], axis=1).astype(np.int64)


def top_m_keys(scores: np.ndarray, candidates: np.ndarray, m: int, node_count: int) -> np.ndarray:
    """(K, m) pair keys of the m highest scores per row; ties -> lower pair key first (canonical)."""
    keys = candidates[:, 0] * node_count + candidates[:, 1]
    out = np.empty((scores.shape[0], m), dtype=np.int64)
    for row, s in enumerate(scores):
        order = np.lexsort((keys, -s))            # primary: score descending; secondary: key ascending
        out[row] = keys[order[:m]]
    return out


def structural_scores(visible_edges: np.ndarray, node_count: int, candidates: np.ndarray, kind: str) -> np.ndarray:
    adjacency = np.zeros((node_count, node_count))
    adjacency[visible_edges[:, 0], visible_edges[:, 1]] = adjacency[visible_edges[:, 1], visible_edges[:, 0]] = 1.0
    if kind == "common_neighbours":
        matrix = adjacency @ adjacency
    elif kind == "adamic_adar":
        degree = adjacency.sum(axis=1)
        weight = np.where(degree > 1, 1.0 / np.log(np.maximum(degree, 2.0)), 0.0)
        matrix = adjacency @ (weight[:, None] * adjacency)
    else:
        raise ValueError(kind)
    return matrix[candidates[:, 0], candidates[:, 1]]


def fermi_dirac_scores(points: Tensor, candidates: np.ndarray, config: CollectionConfig, chunk: int = 10) -> np.ndarray:
    """Fermi-Dirac logits (K, P) of candidate pairs for K point sets (K, n, dim)."""
    geo = get_geometry(config.geometry.manifold)
    c, r, t = config.geometry.curvature, config.decoder.fermi_dirac_r, config.decoder.fermi_dirac_t
    pairs = torch.as_tensor(candidates, device=points.device)
    out = []
    with torch.no_grad():
        for start in range(0, points.shape[0], chunk):
            block = points[start:start + chunk]
            sq = geo.sqdistance(block[:, pairs[:, 0]], block[:, pairs[:, 1]], c)
            out.append((-(sq - r) / t).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- stage 7: the reverse chain


def _to_ball(x0: Tensor, latent: GraphLatent, config: CollectionConfig) -> Tensor:
    geo = get_geometry(config.geometry.manifold)
    return geo.expmap(latent.node_centers, x0 * latent.std + latent.mean, config.geometry.curvature)


@dataclass
class StackedLatents:
    """B damaged graphs x K reconstructions as one batch of B*K rows (graph b = rows b*K .. b*K + K - 1).

    Graphs of different sizes (PROTEINS) are zero-padded to the largest (diffusion.pad_stack): ``mask`` (B*K, n)
    marks the real nodes and ``node_counts`` the size of each graph; with equal sizes (SBM) mask is None and
    nothing changes.
    """
    x0: Tensor            # (B*K, n, dim)
    signs: Tensor         # (B*K, n, dim)
    node_centers: Tensor  # (B*K, n, dim)
    mean: Tensor          # (B*K, 1, 1)
    std: Tensor           # (B*K, 1, 1)
    graphs: int
    reconstructions: int
    mask: Tensor | None = None          # (B*K, n) True = real node; None = no padding
    node_counts: tuple[int, ...] = ()   # real node count of each of the B graphs

    @classmethod
    def build(cls, latents: list[GraphLatent], reconstructions: int) -> "StackedLatents":
        counts = tuple(int(l.x0.shape[0]) for l in latents)
        padded = len(set(counts)) > 1

        def rep(values):
            stacked = pad_stack(values)[0] if padded else torch.stack(values)
            return stacked.repeat_interleave(reconstructions, dim=0)
        mask = pad_stack([l.x0 for l in latents])[1].repeat_interleave(reconstructions, dim=0) if padded else None
        return cls(rep([l.x0 for l in latents]), rep([l.signs for l in latents]),
                   rep([l.node_centers for l in latents]), rep([l.mean.reshape(1, 1) for l in latents]),
                   rep([l.std.reshape(1, 1) for l in latents]), len(latents), reconstructions, mask, counts)

    def start_noise(self, generator: torch.Generator, mode: str) -> Tensor:
        """Folded noise for the start of the chain. Equal sizes: ONE draw for all rows (as before). Padded: one
        draw per graph over its REAL nodes only, in graph order, zeros on fake nodes - so a graph's noise does not
        depend on the size of the other graphs in the batch (tested)."""
        if self.mask is None:
            return folded_noise(self.signs, generator, mode)
        noise = torch.zeros_like(self.signs)
        k = self.reconstructions
        for b, n in enumerate(self.node_counts):
            rows = slice(b * k, (b + 1) * k)
            noise[rows, :n] = folded_noise(self.signs[rows, :n], generator, mode)
        return noise

    def to_ball(self, x0: Tensor, config: CollectionConfig) -> Tensor:
        geo = get_geometry(config.geometry.manifold)
        return geo.expmap(self.node_centers, x0 * self.std + self.mean, config.geometry.curvature)


def guidance_step(x0_hat: Tensor, stacked: StackedLatents, known: list[Tensor], strength: float,
                  config: CollectionConfig) -> Tensor:
    """x0_hat - strength * grad / rms(grad), grad of the sum over each graph's KNOWN edges of -log sigmoid(logit).

    Only edges still present in the damaged graph are pulled together; non-edges are never pushed apart (they
    include the removed edges). The gradient of every reconstruction is divided by its root-mean-square, so
    ``strength`` is the typical move of one coordinate per reverse step, in the units of the standardised
    coordinates (std 1). Fix of 2026-12-01: the first version used the raw gradient of the MEAN over ~210 edges,
    whose step was ~1e-5 per coordinate at strength 1 (no effect at any candidate value 0.1 / 1 / 10).
    """
    if strength == 0:
        return x0_hat
    geo = get_geometry(config.geometry.manifold)
    c, r, t = config.geometry.curvature, config.decoder.fermi_dirac_r, config.decoder.fermi_dirac_t
    k = stacked.reconstructions
    with torch.enable_grad():
        x = x0_hat.detach().requires_grad_(True)
        points = stacked.to_ball(x, config)
        loss = x.new_zeros(())
        for b, edges in enumerate(known):
            if edges.numel() == 0:
                continue
            rows = points[b * k:(b + 1) * k]
            sq = geo.sqdistance(rows[:, edges[:, 0]], rows[:, edges[:, 1]], c)
            loss = loss + (-F.logsigmoid(-(sq - r) / t)).sum()
        if not loss.requires_grad:
            return x0_hat
        grad, = torch.autograd.grad(loss, x)
    if stacked.mask is None:
        rms = grad.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    else:   # mean over REAL nodes only (fake nodes have zero gradient and must not dilute the scale)
        real = stacked.mask.unsqueeze(-1).to(grad.dtype)
        rms = ((grad.pow(2) * real).sum(dim=(1, 2), keepdim=True)
               / (real.sum(dim=(1, 2), keepdim=True) * grad.shape[-1])).sqrt()
    step = torch.where(rms > 0, grad / rms.clamp_min(1e-12), torch.zeros_like(grad))
    return (x0_hat - strength * step).detach()


@torch.no_grad()
def reverse_chain(stacked: StackedLatents, denoiser: nn.Module | None, setting: RepairSetting,
                  visible_edges: list[np.ndarray], noise_seed: int, config: CollectionConfig,
                  device: torch.device) -> Tensor:
    """Final x0_hat (B*K, n, dim) of K reconstructions of each of B damaged graphs."""
    schedule = schedule_of(config)
    rows, n, _ = stacked.x0.shape
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    t = torch.full((rows,), setting.t_star, device=device, dtype=torch.long)
    a, s = coefficients(schedule, t, stacked.x0.dtype)
    x_t = a * stacked.x0 + s * stacked.start_noise(generator, config.diffusion.angular_noise)
    adjacency = None
    if setting.method == "diffusion" and setting.architecture == "gcn":
        adjacency = block_adjacency([e for e in visible_edges for _ in range(stacked.reconstructions)], n, device)
    known = [torch.as_tensor(e, device=device).reshape(-1, 2) for e in visible_edges]
    x0_hat = x_t
    for step in range(setting.t_star, -1, -1):
        t = torch.full((rows,), step, device=device, dtype=torch.long)
        a, s = coefficients(schedule, t, x_t.dtype)
        if setting.method == "diffusion":
            if stacked.mask is None:
                x0_hat = denoiser(x_t, t.to(x_t.dtype) / schedule.timesteps, adjacency)
            else:
                x0_hat = denoiser(x_t, t.to(x_t.dtype) / schedule.timesteps, adjacency, stacked.mask)
        else:                                       # guidance_only: no network, naive inverse of the signal scale
            x0_hat = x_t / a
        if setting.clip_x0:
            x0_hat = x0_hat.clamp(-1.0, 1.0)
        x0_hat = guidance_step(x0_hat, stacked, known, setting.guidance, config)
        if step > 0:
            a_prev, s_prev = coefficients(schedule, t - 1, x_t.dtype)
            x_t = a_prev * x0_hat + s_prev * (x_t - a * x0_hat) / s
    return x0_hat


@dataclass
class RepairResult:
    added: np.ndarray            # (K, m) pair keys of the added edges
    hits: np.ndarray             # (K, m) bool: removed edge j came back in repair k
    seconds: float
    candidate_keys: np.ndarray | None = None   # (P,) keys of all non-visible pairs (removed + non-edges), sorted
    mean_score: np.ndarray | None = None       # (P,) score of each candidate, mean over the K repairs (for the
                                               # DIRECT ranking AUC of deterministic methods, Decision 16 item 6)


def repair_damaged_graphs(encoder: nn.Module, denoiser: nn.Module | None, setting: RepairSetting,
                          graphs: list[CollectionGraph], visible: list[np.ndarray], removed: list[np.ndarray],
                          reconstructions: int, noise_seed: int, config: CollectionConfig,
                          device: torch.device) -> list[RepairResult]:
    """K repairs of each of several damaged graphs (one batch; same noise seed -> paired across methods)."""
    import time

    start = time.time()
    sizes = [g.node_count for g in graphs]          # may differ (PROTEINS): candidates / scores per graph
    if setting.method == "diffusion" and setting.architecture == "gcn" and len(set(sizes)) > 1:
        raise ValueError("the gcn denoiser is not used with graphs of different sizes (Decision 16 item 4)")
    candidates = [candidate_pairs(v, n) for v, n in zip(visible, sizes)]
    scores: list[np.ndarray]
    if setting.method in ("common_neighbours", "adamic_adar"):
        scores = [structural_scores(v, n, c, setting.method)[None] for v, n, c in zip(visible, sizes, candidates)]
    else:
        embeddings = encode_graphs(encoder, graphs, visible, config, device)
        if setting.method == "no_diffusion":
            scores = [fermi_dirac_scores(e.unsqueeze(0), c, config) for e, c in zip(embeddings, candidates)]
        else:
            latents = [graph_latent(e, g.index, setting.k_for(g.node_count), config)
                       for e, g in zip(embeddings, graphs)]
            if setting.method == "clamp_only":
                scores = [fermi_dirac_scores(_to_ball(l.x0.clamp(-1.0, 1.0), l, config).unsqueeze(0), c, config)
                          for l, c in zip(latents, candidates)]
            elif setting.method in ("diffusion", "guidance_only"):
                stacked = StackedLatents.build(latents, reconstructions)
                x0_hat = reverse_chain(stacked, denoiser, setting, visible, noise_seed, config, device)
                points = stacked.to_ball(x0_hat, config)
                k = reconstructions
                scores = [fermi_dirac_scores(points[b * k:(b + 1) * k, :sizes[b]], c, config)
                          for b, c in enumerate(candidates)]
            else:
                raise ValueError(f"unknown method {setting.method!r}")
    seconds = (time.time() - start) / len(graphs)
    results = []
    for g, c, sc, rem in zip(graphs, candidates, scores, removed):
        if not np.isfinite(sc).all():
            raise RuntimeError(f"non-finite repair scores ({setting.name}, graph {g.index})")
        if sc.shape[0] == 1:
            sc = np.repeat(sc, reconstructions, 0)
        added = top_m_keys(sc, c, len(rem), g.node_count)
        removed_keys = pair_keys(rem, g.node_count)
        hits = np.stack([np.isin(removed_keys, row) for row in added])
        results.append(RepairResult(added=added, hits=hits, seconds=seconds,
                                    candidate_keys=c[:, 0] * g.node_count + c[:, 1],
                                    mean_score=sc.mean(axis=0)))
    return results


def repair_noise_seed(repair_seed: int, graph_index: int, series_index: int, level: int) -> int:
    words = [repair_seed, REPAIR_NOISE_STREAM, graph_index, series_index, level]
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])
