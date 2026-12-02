"""Decision 16, module 2: graphs of different sizes (PROTEINS). The central check, in every place that mixes
nodes: a graph gives the SAME result alone (no padding) and inside a batch with a larger graph (zero padding +
mask), i.e. a fake node changes nothing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hypstab.collection.config import ConfigError, collection_config_from_dict, load_collection_config
from hypstab.collection.data import (
    CollectionGraph,
    laplacian_eigenvectors,
    node_features,
    padded_laplacian_eigenvectors,
    tag_one_hot,
)
from hypstab.collection.diffusion import (
    AttentionDenoiser,
    GraphLatent,
    MLPDenoiser,
    community_count,
    graph_latent,
    masked_mse,
    pad_stack,
    train_generative_denoiser,
)
from hypstab.collection.encoder import build_batch, encode_graphs
from hypstab.collection.repair import RepairSetting, StackedLatents, repair_damaged_graphs, reverse_chain
from hypstab.training.autoencoder import build_autoencoder

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")


def random_graph(index: int, n: int, p: float, seed: int, tags: bool = False):
    rng = np.random.default_rng(seed)
    u, v = np.triu_indices(n, 1)
    keep = rng.random(len(u)) < p
    edges = np.stack([u[keep], v[keep]], axis=1).astype(np.int64)
    graph = CollectionGraph(index=index, node_count=n, edges=edges, blocks=np.zeros(n, dtype=np.int64))
    if tags:
        object.__setattr__(graph, "node_tags", rng.integers(0, 3, size=n))
    return graph


# --------------------------------------------------------------------------- features


def test_padded_eigenvectors_fill_missing_columns_with_zeros():
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]])
    out = padded_laplacian_eigenvectors(edges, 4, 4)           # only 3 non-trivial eigenvectors exist
    assert out.shape == (4, 4)
    assert np.allclose(out[:, 3], 0.0)
    assert np.allclose(out[:, :3], laplacian_eigenvectors(edges, 4, 3))
    big = random_graph(0, 30, 0.2, 1)
    assert np.array_equal(padded_laplacian_eigenvectors(big.edges, 30, 4), laplacian_eigenvectors(big.edges, 30, 4))


def test_tag_features_append_a_one_hot_after_the_laplacian_columns():
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    tags = np.array([0, 2, 1, 1, 0])
    plain = node_features(edges, 5, "laplacian_degree", pe_dim=2).numpy()
    tagged = node_features(edges, 5, "laplacian_degree_tags", pe_dim=2, node_tags=tags, tag_count=3).numpy()
    assert tagged.shape == (5, 2 + 1 + 3)
    assert np.allclose(tagged[:, :3], plain)
    assert np.array_equal(tagged[:, 3:], np.eye(3)[tags])
    with pytest.raises(ValueError):
        node_features(edges, 5, "laplacian_degree_tags", pe_dim=2)                 # no tags given
    with pytest.raises(ValueError):
        tag_one_hot(np.array([0, 3]), 3)                                             # tag outside 0..2


def test_config_tag_count_rules():
    from hypstab.collection.config import collection_config_to_toml
    import tomllib

    raw = tomllib.loads(collection_config_to_toml(CONFIG))
    assert CONFIG.features.tag_count == 0
    raw["features"]["mode"] = "laplacian_degree_tags"
    with pytest.raises(ConfigError, match="tag_count"):
        collection_config_from_dict(raw)
    raw["features"]["tag_count"] = 3
    assert collection_config_from_dict(raw).features.tag_count == 3


# --------------------------------------------------------------------------- communities


@pytest.mark.parametrize("n, rule, value, k", [
    (40, "per_size", 10, 4), (8, "per_size", 10, 1), (4, "per_size", 20, 1), (15, "per_size", 10, 2),
    (14, "per_size", 10, 1), (90, "per_size", 10, 9), (99, "per_size", 5, 20), (4, "fixed", 3, 3),
    (2, "fixed", 3, 2), (60, "fixed", 3, 3),
])
def test_community_count(n, rule, value, k):
    assert community_count(n, rule, value) == k


def test_community_count_rejects_bad_input():
    with pytest.raises(ValueError):
        community_count(10, "other", 3)
    with pytest.raises(ValueError):
        community_count(10, "per_size", 0)


# --------------------------------------------------------------------------- encoder


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return build_autoencoder(4 + 1, CONFIG).eval()           # laplacian_degree, pe_dim 4 -> 5 columns


def test_encoder_batch_of_different_sizes_equals_each_graph_alone(encoder):
    small, big = random_graph(0, 6, 0.6, 2), random_graph(1, 23, 0.25, 3)
    batch = build_batch([small, big], [small.edges, big.edges], "laplacian_degree", "row", CPU, 4)
    assert batch.offsets.tolist() == [0, 6, 29]
    together = encode_graphs(encoder, [small, big], [small.edges, big.edges], CONFIG, CPU)
    alone = encode_graphs(encoder, [small], [small.edges], CONFIG, CPU)[0]
    assert together[0].shape == (6, alone.shape[1]) and together[1].shape[0] == 23
    torch.testing.assert_close(together[0], alone, rtol=1e-5, atol=1e-6)


def test_kmeans_with_one_community_on_a_small_graph(encoder):
    small = random_graph(0, 4, 0.9, 4)
    emb = encode_graphs(encoder, [small], [small.edges], CONFIG, CPU)[0]
    latent = graph_latent(emb, 0, community_count(4, "per_size", 10), CONFIG)
    assert latent.k == 1 and torch.isfinite(latent.x0).all() and (latent.labels == 0).all()


# --------------------------------------------------------------------------- denoisers / loss


def test_pad_stack_and_masked_mse():
    a, b = torch.randn(3, 5), torch.randn(7, 5)
    stacked, mask = pad_stack([a, b])
    assert stacked.shape == (2, 7, 5) and mask.sum().item() == 10
    assert torch.equal(stacked[0, 3:], torch.zeros(4, 5))
    target = torch.randn_like(stacked)
    real = torch.cat([stacked[0, :3] - target[0, :3], stacked[1] - target[1]])
    torch.testing.assert_close(masked_mse(stacked, target, mask), real.pow(2).mean())
    torch.testing.assert_close(masked_mse(stacked[1:], target[1:], mask[1:]), F.mse_loss(stacked[1:], target[1:]))


@pytest.mark.parametrize("make", [lambda: AttentionDenoiser(5, 16, 2, 4), lambda: MLPDenoiser(5, (8, 16, 8))])
def test_denoiser_output_of_real_nodes_ignores_padding(make):
    torch.manual_seed(1)
    model = make().eval()
    small, big = torch.randn(4, 5), torch.randn(9, 5)
    x, mask = pad_stack([small, big])
    t = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        together = model(x, t, None, mask)
        alone = model(small.unsqueeze(0), t[:1])
    torch.testing.assert_close(together[0, :4], alone[0], rtol=1e-5, atol=1e-6)


def _latent(index: int, n: int, k: int, seed: int, dim: int = 6) -> GraphLatent:
    g = torch.Generator().manual_seed(seed)
    centers = 0.3 * torch.rand((k, dim), generator=g) - 0.15
    labels = torch.arange(n) % k
    return GraphLatent(index, torch.randn((n, dim), generator=g), torch.tensor(0.01), torch.tensor(0.02),
                       centers[labels], torch.sign(centers)[labels], labels, k)


def test_training_with_different_sizes_runs_and_records_k():
    latents = [_latent(0, 4, 1, 0), _latent(1, 11, 2, 1), _latent(2, 17, 3, 2)]
    edges = [np.zeros((0, 2), dtype=np.int64)] * 3
    with pytest.raises(ValueError, match="community_tag"):
        train_generative_denoiser(latents, edges, "attention", CONFIG, CPU, attention_layers=2, epochs=2)
    result = train_generative_denoiser(latents, edges, "attention", CONFIG, CPU, attention_layers=2, epochs=5,
                                       community_tag=10)
    loss = result.history["train_loss"]
    assert len(loss) == 5 and np.isfinite(loss).all()
    assert result.history["k_per_graph"] == [1, 2, 3] and result.history["k"] == 10


def test_padded_training_loss_equals_unpadded_loss_for_one_graph():
    """One graph padded next to a larger one contributes exactly its own squared error to the masked loss."""
    torch.manual_seed(3)
    model = MLPDenoiser(6, (8, 8)).eval()
    lat = [_latent(0, 4, 1, 0), _latent(1, 9, 2, 1)]
    x, mask = pad_stack([l.x0 for l in lat])
    t = torch.tensor([0.5, 0.5])
    with torch.no_grad():
        pred = model(x, t, None, mask)
        manual = torch.cat([(pred[0, :4] - lat[0].x0), (pred[1] - lat[1].x0)]).pow(2).mean()
    torch.testing.assert_close(masked_mse(pred, x, mask), manual)


# --------------------------------------------------------------------------- repair chain


@pytest.mark.parametrize("guidance, clip", [(0.0, False), (0.05, True)])
@pytest.mark.parametrize("architecture", ["attention", "mlp"])
def test_reverse_chain_small_graph_same_alone_and_padded(architecture, guidance, clip):
    torch.manual_seed(4)
    model = (AttentionDenoiser(6, 16, 2, 4) if architecture == "attention" else MLPDenoiser(6, (8, 16, 8))).eval()
    small, big = _latent(0, 5, 2, 10), _latent(1, 12, 3, 11)
    edges = [np.array([[0, 1], [1, 2], [3, 4]]), np.array([[0, 5], [2, 9], [10, 11]])]
    setting = RepairSetting("diffusion", architecture, 2, 0, 30, guidance, clip)
    together = reverse_chain(StackedLatents.build([small, big], 3), model, setting, edges, 9, CONFIG, CPU)
    alone = reverse_chain(StackedLatents.build([small], 3), model, setting, edges[:1], 9, CONFIG, CPU)
    torch.testing.assert_close(together[:3, :5], alone, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(together).all()


def test_stacked_latents_padding_has_zero_noise_on_fake_nodes():
    stacked = StackedLatents.build([_latent(0, 3, 1, 0), _latent(1, 7, 2, 1)], 2)
    assert stacked.mask is not None and stacked.mask.shape == (4, 7) and stacked.node_counts == (3, 7)
    noise = stacked.start_noise(torch.Generator().manual_seed(0), "folded")
    assert torch.equal(noise[:2, 3:], torch.zeros_like(noise[:2, 3:]))
    same = StackedLatents.build([_latent(0, 3, 1, 0), _latent(1, 3, 1, 1)], 2)
    assert same.mask is None                                     # equal sizes: no padding, unchanged path


@pytest.mark.parametrize("method", ["diffusion", "guidance_only", "no_diffusion", "common_neighbours"])
def test_repair_of_a_small_graph_same_alone_and_with_a_larger_one(encoder, method):
    small, big = random_graph(0, 7, 0.5, 5), random_graph(1, 20, 0.3, 6)
    graphs = [small, big]
    rng = np.random.default_rng(0)
    visible, removed = [], []
    for g in graphs:
        cut = rng.choice(len(g.edges), size=max(1, len(g.edges) // 3), replace=False)
        keep = np.ones(len(g.edges), dtype=bool)
        keep[cut] = False
        visible.append(g.edges[keep])
        removed.append(g.edges[cut])
    torch.manual_seed(7)
    denoiser = AttentionDenoiser(CONFIG.encoder.dim, 16, 2, 4).eval() if method == "diffusion" else None
    setting = RepairSetting(method, "attention" if method == "diffusion" else "", 2, 2, 25, 0.02, True)
    config = replace(CONFIG, features=replace(CONFIG.features, pe_dim=4))
    together = repair_damaged_graphs(encoder, denoiser, setting, graphs, visible, removed, 3, 13, config, CPU)
    alone = repair_damaged_graphs(encoder, denoiser, setting, graphs[:1], visible[:1], removed[:1], 3, 13, config,
                                  CPU)
    assert np.array_equal(together[0].added, alone[0].added)
    assert np.array_equal(together[0].hits, alone[0].hits)
    # every added pair is a pair of REAL nodes of its own graph and not a visible edge
    for g, v, r in zip(graphs, visible, together):
        u, w = r.added // g.node_count, r.added % g.node_count
        assert (u < w).all() and (w < g.node_count).all()
        assert not np.isin(r.added, v[:, 0] * g.node_count + v[:, 1]).any()


def test_latent_of_a_graph_whose_nodes_all_sit_on_their_centres():
    """Structurally identical nodes get identical points (graph 85 of PROTEINS: 7 nodes, 3 distinct points). With
    k = number of distinct points every node is ON its centre: the spread is exactly 0 and the latent must be
    exactly 0 (not 0 / 0), and it must decode back to the same points."""
    from hypstab.collection.diffusion import latent_to_ball

    g = torch.Generator().manual_seed(0)
    distinct = 0.3 * torch.rand((3, CONFIG.encoder.dim), generator=g) / CONFIG.encoder.dim ** 0.5
    points = distinct[torch.tensor([0, 0, 0, 1, 2, 1, 1])]
    latent = graph_latent(points, 85, 3, CONFIG)
    assert torch.equal(latent.x0, torch.zeros_like(latent.x0)) and latent.std.item() == 1.0
    torch.testing.assert_close(latent_to_ball(latent.x0, latent, CONFIG), points, rtol=1e-5, atol=1e-6)
    assert torch.isfinite(graph_latent(points, 85, 2, CONFIG).x0).all()            # k < distinct: normal path
