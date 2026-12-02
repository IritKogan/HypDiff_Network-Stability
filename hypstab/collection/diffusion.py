"""Stages 4-5 (Decision 15): per-graph communities, latent coordinates and the GENERATIVE denoisers.

Stage 4 - per graph (train graphs: complete graph; repair: damaged graph), with a frozen encoder:
    h = encoder(graph)                                   (ball points, n x dim)
    K-means on h with k communities (hypstab/models/kmeans.py), seed SeedSequence([community.seed, k, graph index])
    v_i = logmap_{mu_i}(h_i)                             (tangent space at the node's community centre)
    x0  = (v - mean(v)) / std(v)                         (ONE scalar mean / std per graph, as the HypDiff code)
    signs_i = sgn(logmap0(mu_i))                         (direction of the folded angular noise, paper App. C.1)

Stage 5 - forward process (paper Eq. 5-6, hypstab/diffusion/schedule.py):  x_t = a_t x0 + s_t * |e| * signs,
e ~ N(0, I); ONE step t per graph (all its nodes at the same noise level, as at repair time; upstream draws t per
node). Training: random t in [0, T), predict x0, MSE (paper Eq. 8). One epoch = one step over ALL train graphs
together (upstream hyperdiff_graphset), Adam, denoiser.epochs steps.

Three denoisers (students 2026-11-30 evening), input (G, n, dim) noisy coordinates + t / T, output x0:
- "mlp": every node alone (upstream collection code; paper widths 64-128-256-128-256-128).
- "gcn": the same widths as RESIDUAL graph convolutions over the graph the model SEES (complete train graph in
  training, damaged graph at repair): A_hat = D^-1/2 (A + I) D^-1/2 per graph.
- "attention": transformer encoder layers over ALL nodes of a graph, no adjacency (inspired by GeoLDM; model width
  = the last paper width 128 [NO SOURCE], heads / layers from the config).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from hypstab.collection.config import CollectionConfig
from hypstab.diffusion.denoiser import GraphConv
from hypstab.diffusion.schedule import DiffusionSchedule
from hypstab.geometry import get_geometry
from hypstab.models.hgcn import normalized_adjacency
from hypstab.models.kmeans import hyperbolic_kmeans

ARCHITECTURE_CODES = {"mlp": 1, "gcn": 2, "attention": 3}
T_STREAM = 1
NOISE_STREAM = 2


# --------------------------------------------------------------------------- stage 4: latents


@dataclass
class GraphLatent:
    graph_index: int
    x0: Tensor            # (n, dim) standardised tangent coordinates
    mean: Tensor          # scalar
    std: Tensor           # scalar
    node_centers: Tensor  # (n, dim) community centre of every node (ball)
    signs: Tensor         # (n, dim) sgn(logmap0(centre)) - folded noise direction
    labels: Tensor        # (n,) community of every node
    k: int


def community_seed(base_seed: int, k: int, graph_index: int) -> int:
    return int(np.random.SeedSequence([base_seed, k, graph_index]).generate_state(1, dtype=np.uint32)[0])


COMMUNITY_RULES = ("fixed", "per_size")
# Spread of the tangent coordinates at or below which a graph is "every node on its centre" (graph_latent).
# Measured 2026-12-02: float noise of identical points ~5e-10; smallest real spread on PROTEINS 2.7e-3 (median
# 0.008-0.028); SBM ~0.02. [NO SOURCE] numerical tolerance, 3+ orders of magnitude from both.
DEGENERATE_STD = 1e-6


def community_count(node_count: int, rule: str, value: int) -> int:
    """Number of communities k of one graph (Decision 16 item 3).

    "fixed":    k = min(value, n)                          (upstream graph-collection code: value 3)
    "per_size": k = max(1, floor(n / value + 0.5))          (value = mean nodes per community s; a graph with
                                                             fewer than ~s nodes is ONE community)
    Never more communities than nodes, never fewer than 1, so no graph is excluded because of k.
    """
    if node_count < 1 or value < 1:
        raise ValueError("node_count and value must be >= 1")
    if rule == "fixed":
        return min(value, node_count)
    if rule == "per_size":
        return max(1, int(np.floor(node_count / value + 0.5)))
    raise ValueError(f"unknown community rule {rule!r}; expected one of {COMMUNITY_RULES}")


def pad_stack(tensors: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Stack (n_i, dim) tensors into (G, n_max, dim) with ZERO rows after each graph's own nodes, and the node
    mask (G, n_max) (True = a real node). Zero padding = zero x0, zero noise sign (so zero noise), centre at the
    origin; every place that mixes nodes must also use the mask (attention keys, loss, guidance scale)."""
    n_max = max(t.shape[0] for t in tensors)
    out = tensors[0].new_zeros((len(tensors), n_max) + tuple(tensors[0].shape[1:]))
    mask = torch.zeros((len(tensors), n_max), dtype=torch.bool, device=tensors[0].device)
    for i, t in enumerate(tensors):
        out[i, :t.shape[0]] = t
        mask[i, :t.shape[0]] = True
    return out, mask


def masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Mean squared error over REAL nodes only (mask (G, n)); fake nodes add nothing."""
    weight = mask.unsqueeze(-1).to(prediction.dtype)
    return ((prediction - target) ** 2 * weight).sum() / (weight.sum() * prediction.shape[-1])


@torch.no_grad()
def graph_latent(embeddings: Tensor, graph_index: int, k: int, config: CollectionConfig) -> GraphLatent:
    com, c = config.community, config.geometry.curvature
    geo = get_geometry(config.geometry.manifold)
    # K-means on the CPU: many small sequential steps (4 min on a GPU laptop vs 36 s on a CPU for 400 graphs,
    # 2026-11-30); also avoids the non-reproducible GPU K-means seen in Decision 14 round 2.
    result = hyperbolic_kmeans(embeddings.detach().cpu(), k=k, c=c, seed=community_seed(com.seed, k, graph_index),
                               max_iter=com.max_iter, frechet_steps=com.frechet_steps, frechet_tol=com.frechet_tol,
                               manifold=config.geometry.manifold)
    labels = result.labels.to(embeddings.device)
    centers = result.centers.to(embeddings)
    node_centers = centers[labels]
    tangent = geo.logmap(node_centers, embeddings, c)
    mean, std = tangent.mean(), tangent.std()
    if std <= DEGENERATE_STD:
        # Every node sits on its community centre: k >= the number of distinct points. Happens on small PROTEINS
        # graphs whose structurally identical nodes get identical features and so identical points (graph 85: 7
        # nodes, 3 distinct points, k = 3; 46 of 1033 graphs at k = 3, none with k from the size). Dividing would turn
        # 0 / 0 into NaN, or float noise (~5e-10) into unit-size coordinates. The latent is exactly 0 instead.
        std = torch.ones_like(std)
        x0 = torch.zeros_like(tangent)
    else:
        x0 = (tangent - mean) / std
    if not torch.isfinite(x0).all():
        raise ValueError(f"non-finite latent coordinates (graph {graph_index}, k = {k})")
    signs = torch.sign(geo.logmap0(centers, c))[labels]
    return GraphLatent(graph_index, x0, mean, std, node_centers, signs, labels, k)


def latent_to_ball(x0: Tensor, latent: GraphLatent, config: CollectionConfig) -> Tensor:
    geo = get_geometry(config.geometry.manifold)
    return geo.expmap(latent.node_centers, x0 * latent.std + latent.mean, config.geometry.curvature)


# --------------------------------------------------------------------------- denoisers


class TimeEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, t_normalized: Tensor) -> Tensor:   # (G,) -> (G, 1, width)
        return self.net(t_normalized.reshape(-1, 1)).unsqueeze(1)


class MLPDenoiser(nn.Module):
    """Every node alone: x0_i = f(x_t,i, t)."""

    def __init__(self, dim: int, widths: tuple[int, ...]):
        super().__init__()
        self.input = nn.Linear(dim, widths[0])
        self.time = TimeEmbedding(widths[0])
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))
        self.output = nn.Linear(widths[-1], dim)

    def forward(self, x_t: Tensor, t_normalized: Tensor, adjacency: Tensor | None = None,
                mask: Tensor | None = None) -> Tensor:
        # every node alone: a fake node cannot influence a real one, so the mask is not needed
        h = F.gelu(self.input(x_t) + self.time(t_normalized))
        for layer in self.layers:
            h = F.gelu(layer(h))
        return self.output(h)


class GCNDenoiser(nn.Module):
    """The same widths as RESIDUAL graph convolutions over the visible graph (block-diagonal sparse A_hat).

    Every layer (width a -> b):  h <- skip(h) + gelu(conv(LayerNorm(h)))  with skip = identity when a == b, else a
    linear map without bias. Same pre-norm residual form as hypstab/diffusion/denoiser.ResidualGCNDenoiser (Cora)
    and as the attention denoiser's transformer layers. Fix of 2026-12-01: the first version stacked plain
    convolutions (no skip), so after 5 averaging layers a node's own position was lost (training MSE 0.17-0.70 vs
    0.04-0.10 for mlp / attention) - an unfair comparison caused by the architecture, not by seeing the edges.
    """

    def __init__(self, dim: int, widths: tuple[int, ...]):
        super().__init__()
        self.input = nn.Linear(dim, widths[0])
        self.time = TimeEmbedding(widths[0])
        pairs = list(zip(widths, widths[1:]))
        self.norms = nn.ModuleList(nn.LayerNorm(a) for a, _ in pairs)
        self.convs = nn.ModuleList(GraphConv(a, b) for a, b in pairs)
        self.skips = nn.ModuleList(nn.Identity() if a == b else nn.Linear(a, b, bias=False) for a, b in pairs)
        self.output = nn.Linear(widths[-1], dim)

    def forward(self, x_t: Tensor, t_normalized: Tensor, adjacency: Tensor | None = None,
                mask: Tensor | None = None) -> Tensor:
        # fake nodes have no edges (self-loop only), so they never reach a real node; mask not needed
        if adjacency is None:
            raise ValueError("the gcn denoiser needs the visible graph's adjacency")
        graphs, nodes, _ = x_t.shape
        h = (self.input(x_t) + self.time(t_normalized)).reshape(graphs * nodes, -1)
        for norm, conv, skip in zip(self.norms, self.convs, self.skips):
            h = skip(h) + F.gelu(conv(norm(h), adjacency))
        return self.output(h.reshape(graphs, nodes, -1))


class AttentionDenoiser(nn.Module):
    """Transformer encoder over all nodes of each graph; no adjacency input."""

    def __init__(self, dim: int, width: int, layers: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError(f"attention width {width} must be divisible by heads {heads}")
        self.input = nn.Linear(dim, width)
        self.time = TimeEmbedding(width)
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Linear(width, dim)

    def forward(self, x_t: Tensor, t_normalized: Tensor, adjacency: Tensor | None = None,
                mask: Tensor | None = None) -> Tensor:
        """``mask`` (G, n) True = real node: fake (padding) nodes are never attended to (key padding mask)."""
        padding = None if mask is None or bool(mask.all()) else ~mask
        return self.output(self.encoder(self.input(x_t) + self.time(t_normalized), src_key_padding_mask=padding))


def build_denoiser(architecture: str, dim: int, config: CollectionConfig, attention_layers: int) -> nn.Module:
    den = config.denoiser
    if architecture == "mlp":
        return MLPDenoiser(dim, den.widths)
    if architecture == "gcn":
        return GCNDenoiser(dim, den.widths)
    if architecture == "attention":
        return AttentionDenoiser(dim, den.widths[-1], attention_layers, den.attention_heads)
    raise ValueError(f"unknown architecture {architecture!r}")


def block_adjacency(edge_lists: list[np.ndarray], node_count: int, device: torch.device) -> Tensor:
    """Block-diagonal D^-1/2 (A + I) D^-1/2 of several graphs with the same node count."""
    edges = np.concatenate([np.asarray(e, dtype=np.int64).reshape(-1, 2) + i * node_count
                            for i, e in enumerate(edge_lists)])
    return normalized_adjacency(node_count * len(edge_lists), edges, device, "symmetric")


# --------------------------------------------------------------------------- stage 5: training


def schedule_of(config: CollectionConfig) -> DiffusionSchedule:
    return DiffusionSchedule(config.diffusion.timesteps, config.diffusion.radial_delta, config.geometry.curvature)


def coefficients(schedule: DiffusionSchedule, t: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    a, s = schedule.coefficients(t, dtype)          # (G, 1)
    return a.reshape(-1, 1, 1), s.reshape(-1, 1, 1)


def folded_noise(signs: Tensor, generator: torch.Generator | None, mode: str) -> Tensor:
    e = torch.randn(signs.shape, dtype=signs.dtype, device=signs.device, generator=generator)
    return (e.abs() if mode == "folded" else e) * signs


@dataclass
class DenoiserResult:
    model: nn.Module
    history: dict[str, Any]


def train_generative_denoiser(latents: list[GraphLatent], edge_lists: list[np.ndarray], architecture: str,
                              config: CollectionConfig, device: torch.device, attention_layers: int = 0,
                              epochs: int | None = None, log_every: int = 0,
                              community_tag: int | None = None, size_buckets: int = 1) -> DenoiserResult:
    """Generative x0-prediction training on the COMPLETE train graphs (paper Eq. 8).

    Graphs of different sizes (PROTEINS) are zero-padded to the largest one (pad_stack); the loss counts real
    nodes only and the attention never attends to a fake node. With equal sizes (SBM) nothing is padded and the
    computation is the same as before. ``community_tag`` replaces k in the seeds when k differs between graphs
    (rule "per_size": pass the nodes-per-community value); None = all graphs must share one k (SBM).

    ``size_buckets`` > 1 (graphs of different sizes only): the graphs are sorted by size and cut into that many
    groups of (nearly) equal count; each group is padded only to its own largest graph. One epoch is still ONE
    optimizer step over ALL train graphs: the gradients of the groups are summed, and each group's squared error is
    divided by the TOTAL number of real values, so the loss is the same masked MSE as without groups (tested); only
    the fake-node computation is saved (PROTEINS: median 24 nodes, padded to 99 otherwise).
    """
    den = config.denoiser
    if community_tag is None:
        ks = {lat.k for lat in latents}
        if len(ks) != 1:
            raise ValueError("graphs have different k: pass community_tag")
        k = latents[0].k
    else:
        k = community_tag
    code = ARCHITECTURE_CODES[architecture]
    torch.manual_seed(int(np.random.SeedSequence([den.seed, code, k, attention_layers]).generate_state(1)[0]))
    t_rng = np.random.default_rng([den.seed, T_STREAM, code, k, attention_layers])
    noise = torch.Generator(device=device).manual_seed(
        int(np.random.SeedSequence([den.seed, NOISE_STREAM, code, k, attention_layers]).generate_state(1)[0]))

    sizes = [lat.x0.shape[0] for lat in latents]
    if size_buckets < 1:
        raise ValueError("size_buckets must be >= 1")
    if len(set(sizes)) == 1:
        groups = [np.arange(len(latents))]
    else:
        if architecture == "gcn":
            raise ValueError("the gcn denoiser is not used with graphs of different sizes")
        order = np.argsort(np.asarray(sizes), kind="stable")
        groups = [g for g in np.array_split(order, min(size_buckets, len(latents))) if len(g)]
    batches = []           # (graph positions, x0, signs, mask or None)
    for group in groups:
        if len(set(sizes)) == 1:
            batches.append((group, torch.stack([lat.x0 for lat in latents]).to(device),
                            torch.stack([lat.signs for lat in latents]).to(device), None))
        else:
            x0_g, mask_g = pad_stack([latents[i].x0.to(device) for i in group])
            signs_g, _ = pad_stack([latents[i].signs.to(device) for i in group])
            batches.append((group, x0_g, signs_g, mask_g))
    real_values = float(sum(sizes)) * latents[0].x0.shape[1]
    graphs, dim = len(latents), latents[0].x0.shape[1]
    nodes = max(sizes)
    adjacency = block_adjacency(edge_lists, nodes, device) if architecture == "gcn" else None
    schedule = schedule_of(config)
    model = build_denoiser(architecture, dim, config, attention_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=den.learning_rate)

    losses: list[float] = []
    skipped: list[int] = []
    for epoch in range(den.epochs if epochs is None else epochs):
        model.train()
        t_all = torch.as_tensor(t_rng.integers(0, schedule.timesteps, size=graphs), device=device)
        optimizer.zero_grad()
        loss = torch.zeros((), device=device)
        bad = False
        for group, x0, signs, mask in batches:
            t = t_all[torch.as_tensor(group, device=device)]
            a, s = coefficients(schedule, t, x0.dtype)
            x_t = a * x0 + s * folded_noise(signs, noise, config.diffusion.angular_noise)
            if mask is None:
                part = F.mse_loss(model(x_t, t.to(x0.dtype) / schedule.timesteps, adjacency), x0)
            else:
                prediction = model(x_t, t.to(x0.dtype) / schedule.timesteps, adjacency, mask)
                part = ((prediction - x0) ** 2 * mask.unsqueeze(-1).to(x0.dtype)).sum() / real_values
            if not torch.isfinite(part):
                bad = True
                break
            part.backward()
            loss = loss + part.detach()
        if not bad:
            bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        if bad:
            skipped.append(epoch)
            losses.append(float("nan"))
            if len(skipped) > den.nonfinite_max_skips:
                raise RuntimeError(f"more than {den.nonfinite_max_skips} non-finite denoiser epochs")
            continue
        optimizer.step()
        losses.append(float(loss.detach()))
        if log_every and epoch % log_every == 0:
            print(f"[denoiser {architecture} k={k}] epoch {epoch} loss {losses[-1]:.4f}", flush=True)
    model.eval()
    history = {"architecture": architecture, "k": k, "community_tag": community_tag,
               "k_per_graph": [lat.k for lat in latents], "attention_layers": attention_layers, "train_loss": losses,
               "skipped_epochs": skipped, "graphs": [lat.graph_index for lat in latents]}
    return DenoiserResult(model=model, history=history)
