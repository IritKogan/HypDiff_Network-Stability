"""Tests for hypstab/collection/diffusion.py (Decision 15, stages 4-5)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import generate_sbm_collection
from hypstab.collection.diffusion import (
    AttentionDenoiser,
    GCNDenoiser,
    MLPDenoiser,
    block_adjacency,
    build_denoiser,
    graph_latent,
    latent_to_ball,
    train_generative_denoiser,
)
from hypstab.geometry import poincare as pb

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")
DIM = 16


def ball_points(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return pb.expmap0(0.5 * torch.randn(n, DIM, generator=g), 1.0)


@pytest.fixture(scope="module")
def latents():
    graphs = generate_sbm_collection(replace(BASE.collection, graphs=4))
    return graphs, [graph_latent(ball_points(100, g.index), g.index, 5, BASE) for g in graphs]


def test_latent_is_standardised_and_maps_back(latents):
    _, lats = latents
    lat = lats[0]
    assert lat.x0.shape == (100, DIM)
    assert abs(float(lat.x0.mean())) < 1e-5 and abs(float(lat.x0.std()) - 1) < 1e-4
    assert torch.allclose(latent_to_ball(lat.x0, lat, BASE), ball_points(100, 0), atol=1e-4)
    assert set(torch.unique(lat.signs).tolist()) <= {-1.0, 0.0, 1.0}
    assert lat.labels.shape == (100,) and int(lat.labels.max()) < 5


def test_latent_is_reproducible(latents):
    _, lats = latents
    again = graph_latent(ball_points(100, 0), 0, 5, BASE)
    assert torch.equal(again.labels, lats[0].labels) and torch.allclose(again.x0, lats[0].x0)


def _inputs(graphs=2, nodes=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(graphs, nodes, DIM, generator=g), torch.tensor([0.1, 0.7])[:graphs]


def test_mlp_treats_every_node_alone():
    model = MLPDenoiser(DIM, (8, 12, 8)).eval()
    x, t = _inputs()
    out = model(x, t)
    changed = x.clone()
    changed[0, 3] += 1.0
    diff = (model(changed, t) - out).abs().sum(dim=-1)
    assert diff[0, 3] > 0 and diff[0].sum() == diff[0, 3] and diff[1].sum() == 0


def test_attention_sees_other_nodes_and_is_permutation_equivariant():
    model = AttentionDenoiser(DIM, 8, layers=2, heads=4).eval()
    x, t = _inputs()
    out = model(x, t)
    changed = x.clone()
    changed[0, 3] += 1.0
    diff = (model(changed, t) - out).abs().sum(dim=-1)
    assert diff[0, 0] > 0                       # node 0 reacts to node 3 (no adjacency needed)
    assert diff[1].sum() == 0                   # graphs do not mix
    permutation = torch.randperm(10, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(model(x[:, permutation], t), out[:, permutation], atol=1e-5)


def test_gcn_uses_only_the_visible_edges():
    model = GCNDenoiser(DIM, (8, 8)).eval()     # one convolution: 1-hop neighbourhood
    x, t = _inputs()
    edges = [np.array([[0, 1], [1, 2]]), np.array([[0, 1]])]
    adjacency = block_adjacency(edges, 10, CPU)
    out = model(x, t, adjacency)
    changed = x.clone()
    changed[0, 2] += 1.0
    diff = (model(changed, t, adjacency) - out).abs().sum(dim=-1)
    assert diff[0, 1] > 0 and diff[0, 2] > 0    # node 2 and its neighbour 1
    assert diff[0, 0] == 0 and diff[0, 5] == 0  # not a neighbour
    assert diff[1].sum() == 0
    with pytest.raises(ValueError):
        model(x, t, None)


@pytest.mark.parametrize("architecture", ["mlp", "gcn", "attention"])
def test_training_runs_and_is_reproducible(latents, architecture):
    graphs, lats = latents
    config = replace(BASE, denoiser=replace(BASE.denoiser, learning_rate=1e-3))
    edges = [g.edges for g in graphs]
    first = train_generative_denoiser(lats, edges, architecture, config, CPU, attention_layers=2, epochs=40)
    again = train_generative_denoiser(lats, edges, architecture, config, CPU, attention_layers=2, epochs=40)
    losses = first.history["train_loss"]
    assert len(losses) == 40 and np.isfinite(losses).all()
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
    assert np.allclose(losses, again.history["train_loss"])
    assert first.history["graphs"] == [g.index for g in graphs]


def test_build_denoiser_widths():
    assert isinstance(build_denoiser("mlp", DIM, BASE, 0), MLPDenoiser)
    attention = build_denoiser("attention", DIM, BASE, 2)
    assert isinstance(attention, AttentionDenoiser) and attention.input.out_features == BASE.denoiser.widths[-1]
    with pytest.raises(ValueError):
        build_denoiser("transformer", DIM, BASE, 2)


def test_denoiser_script_smoke_and_resume(tmp_path):
    import json
    import subprocess
    import sys

    run_dir = tmp_path / "run"
    encoder = [sys.executable, str(REPO_ROOT / "scripts" / "collection_encoder.py"), "--run-dir", str(run_dir),
               "--set", "collection.graphs=6", "--set", "split.train_graphs=3", "--set", "split.validation_graphs=2",
               "--set", "split.test_graphs=1", "--set", "selection.validation_graphs=2",
               "--set", "encoder.max_epochs=2", "--set", "encoder.dim=8", "--set", "run.device=\"cpu\""]
    subprocess.run(encoder, check=True, capture_output=True, cwd=REPO_ROOT)
    denoisers = [sys.executable, str(REPO_ROOT / "scripts" / "collection_denoisers.py"), "--run-dir", str(run_dir),
                 "--k", "3", "--epochs", "3"]
    subprocess.run(denoisers, check=True, capture_output=True, cwd=REPO_ROOT)
    names = sorted(p.stem for p in (run_dir / "denoisers").glob("*.json"))
    assert names == ["attention_L2_k3", "attention_L4_k3", "gcn_L0_k3", "mlp_L0_k3"]
    history = json.loads((run_dir / "denoisers" / "mlp_L0_k3.json").read_text())
    assert len(history["train_loss"]) == 3 and history["epochs_override"] == 3
    again = subprocess.run(denoisers, check=True, capture_output=True, cwd=REPO_ROOT, text=True)
    assert again.stdout.count("skipped") == 4


def test_gcn_keeps_each_node_through_the_layers():
    """Residual fix (2026-12-01): every layer has a per-node path besides the neighbourhood average.

    With all graph convolutions switched off (weights and biases 0) the old plain stack would output the same
    vector for every node; the residual network still maps every node from its OWN input only.
    """
    torch.manual_seed(0)
    model = GCNDenoiser(DIM, BASE.denoiser.widths).eval()
    assert len(model.convs) == len(BASE.denoiser.widths) - 1
    with torch.no_grad():
        for conv in model.convs:
            for parameter in conv.parameters():
                parameter.zero_()
    x, t = _inputs(graphs=1, nodes=10)
    ring = np.array([[i, (i + 1) % 10] for i in range(10)])
    adjacency = block_adjacency([ring], 10, CPU)
    x = x.requires_grad_(True)
    out = model(x, t[:1], adjacency)
    grad, = torch.autograd.grad(out[0, 4].sum(), x)
    influence = grad[0].abs().sum(dim=1)
    assert influence[4] > 0 and float(influence.sum() - influence[4]) == 0.0
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_kmeans_runs_on_cpu_and_results_return_to_the_input_device(latents):
    _, lats = latents
    assert lats[0].labels.device.type == "cpu" and lats[0].node_centers.dtype == torch.float32
