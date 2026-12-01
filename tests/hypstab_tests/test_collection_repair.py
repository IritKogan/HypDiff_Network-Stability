"""Tests for hypstab/collection/repair.py and realism.py (Decision 15, stages 6-9)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import generate_sbm_collection
from hypstab.collection.diffusion import build_denoiser, graph_latent
from hypstab.collection.encoder import encode_graphs
from hypstab.collection.realism import (
    added_jaccard_diversity,
    adjacency_from_keys,
    clustering_histogram,
    degree_histogram,
    mmd_gaussian_tv,
    realism,
    spectral_histogram,
)
from hypstab.collection.repair import (
    RepairSetting,
    StackedLatents,
    candidate_pairs,
    damage_series_for_graph,
    repair_damaged_graphs,
    reverse_chain,
    split_damage,
    structural_scores,
    top_m_keys,
)
from hypstab.data.split import pair_keys
from hypstab.training.autoencoder import build_autoencoder

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")
CONFIG = replace(BASE, encoder=replace(BASE.encoder, dim=16),
                 denoiser=replace(BASE.denoiser, widths=(16, 16)))


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    graphs = generate_sbm_collection(replace(CONFIG.collection, graphs=3))
    encoder = build_autoencoder(CONFIG.features.pe_dim + 1, CONFIG).eval()
    damage = [damage_series_for_graph(g, (0.1, 0.3), ("random",), 2, CONFIG.perturbation.seed)["random"]
              for g in graphs]
    visible, removed = zip(*[split_damage(g, d[0], 1) for g, d in zip(graphs, damage)])
    return graphs, encoder, damage, list(visible), list(removed)


# ---------------------------------------------------------------- damage


def test_damage_is_nested_counted_and_per_graph(world):
    graphs, _, damage, _, _ = world
    g, series = graphs[0], damage[0][0]
    v10, r10 = split_damage(g, series, 0)
    v30, r30 = split_damage(g, series, 1)
    assert len(r30) == int(np.floor(0.3 * len(g.edges) + 0.5)) and len(r10) == int(np.floor(0.1 * len(g.edges) + 0.5))
    assert set(map(tuple, r10.tolist())) <= set(map(tuple, r30.tolist()))          # cumulative
    assert len(v30) + len(r30) == len(g.edges)
    assert not set(map(tuple, v30.tolist())) & set(map(tuple, r30.tolist()))
    again = damage_series_for_graph(g, (0.1, 0.3), ("random",), 2, CONFIG.perturbation.seed)["random"][0]
    assert np.array_equal(again.order, series.order)
    assert not np.array_equal(damage[0][0].order, damage[0][1].order)              # series differ


def test_candidates_are_all_non_visible_pairs(world):
    graphs, _, _, visible, removed = world
    n = graphs[0].node_count
    cand = candidate_pairs(visible[0], n)
    keys = set((cand[:, 0] * n + cand[:, 1]).tolist())
    assert len(keys) == n * (n - 1) // 2 - len(visible[0])
    assert not keys & set(pair_keys(visible[0], n).tolist())
    assert set(pair_keys(removed[0], n).tolist()) <= keys                         # removed edges are candidates
    assert np.all(cand[:, 0] < cand[:, 1])


def test_top_m_breaks_ties_by_pair_key():
    candidates = np.array([[0, 3], [0, 1], [1, 2], [0, 2]])
    scores = np.array([[1.0, 1.0, 5.0, 1.0]])
    assert top_m_keys(scores, candidates, 3, 4).tolist() == [[6, 1, 2]]          # 1-2 first, then keys 1 < 2 < 3


def test_structural_scores_by_hand():
    visible = np.array([[0, 1], [1, 2], [0, 3], [3, 2], [2, 4]])                  # 0 and 2 share 1 and 3
    cand = np.array([[0, 2], [0, 4], [1, 3]])
    assert structural_scores(visible, 5, cand, "common_neighbours").tolist() == [2.0, 0.0, 2.0]
    aa = structural_scores(visible, 5, cand, "adamic_adar")
    assert np.isclose(aa[0], 2 / np.log(2)) and aa[1] == 0


# ---------------------------------------------------------------- the reverse chain


class Oracle(nn.Module):
    """Always returns the true x0: the deterministic chain must then end exactly at x0."""

    def __init__(self, x0):
        super().__init__()
        self.x0 = x0

    def forward(self, x_t, t, adjacency=None):
        return self.x0


@pytest.mark.parametrize("t_star", [1, 37, 999])
def test_chain_with_a_perfect_denoiser_returns_the_start(world, t_star):
    graphs, encoder, _, visible, _ = world
    emb = encode_graphs(encoder, graphs[:2], visible[:2], CONFIG, CPU)
    stacked = StackedLatents.build([graph_latent(e, g.index, 5, CONFIG) for e, g in zip(emb, graphs)], 3)
    setting = RepairSetting("diffusion", "mlp", 0, 5, t_star, 0.0, False)
    out = reverse_chain(stacked, Oracle(stacked.x0), setting, visible[:2], 7, CONFIG, CPU)
    assert torch.allclose(out, stacked.x0, atol=1e-4)


def test_guidance_only_keeps_noise_and_guidance_pulls_known_edges(world):
    graphs, encoder, _, visible, _ = world
    emb = encode_graphs(encoder, graphs[:1], visible[:1], CONFIG, CPU)
    stacked = StackedLatents.build([graph_latent(emb[0], graphs[0].index, 5, CONFIG)], 4)
    base = RepairSetting("guidance_only", "", 0, 5, 200, 0.0, False)
    plain = reverse_chain(stacked, None, base, visible[:1], 3, CONFIG, CPU)
    assert not torch.allclose(plain, stacked.x0, atol=1e-3)                        # noise is never removed
    pulled = reverse_chain(stacked, None, replace(base, guidance=0.01), visible[:1], 3, CONFIG, CPU)
    known = torch.as_tensor(visible[0])
    from hypstab.geometry import poincare as pb

    def mean_sq(x0):
        p = stacked.to_ball(x0, CONFIG)
        return float(pb.sqdistance(p[:, known[:, 0]], p[:, known[:, 1]], 1.0).mean())
    assert mean_sq(pulled) < mean_sq(plain)


# ---------------------------------------------------------------- whole repairs


@pytest.mark.parametrize("method", ["diffusion", "guidance_only", "no_diffusion", "clamp_only",
                                    "common_neighbours", "adamic_adar"])
def test_repairs_add_m_non_visible_pairs(world, method):
    graphs, encoder, _, visible, removed = world
    n = graphs[0].node_count
    torch.manual_seed(1)
    denoiser = build_denoiser("attention", 16, CONFIG, 1).eval() if method == "diffusion" else None
    setting = RepairSetting(method, "attention" if method == "diffusion" else "", 1 if method == "diffusion" else 0,
                            5, 30, 0.1, False)
    results = repair_damaged_graphs(encoder, denoiser, setting, graphs[:2], visible[:2], removed[:2], 4, 11,
                                    CONFIG, CPU)
    for res, v, r in zip(results, visible, removed):
        assert res.added.shape == (4, len(r)) and res.hits.shape == (4, len(r))
        assert not set(res.added.ravel().tolist()) & set(pair_keys(v, n).tolist())
        assert all(len(set(row.tolist())) == len(r) for row in res.added)
        assert np.array_equal(res.hits[0], np.isin(pair_keys(r, n), res.added[0]))
        if method in ("no_diffusion", "clamp_only", "common_neighbours", "adamic_adar"):
            assert all(np.array_equal(row, res.added[0]) for row in res.added)
        else:
            assert not all(np.array_equal(row, res.added[0]) for row in res.added)   # K repairs differ
    again = repair_damaged_graphs(encoder, denoiser, setting, graphs[:2], visible[:2], removed[:2], 4, 11,
                                  CONFIG, CPU)
    assert np.array_equal(again[0].added, results[0].added)


def test_repairs_never_see_the_removed_edges(world):
    """Same visible graph, a different hidden set of the same size: the repairs (added pairs) are identical."""
    graphs, encoder, _, visible, removed = world
    n = graphs[0].node_count
    cand = candidate_pairs(visible[0], n)
    other = cand[np.random.default_rng(0).choice(len(cand), size=len(removed[0]), replace=False)]
    setting = RepairSetting("guidance_only", "", 0, 5, 20, 0.1, True)
    a = repair_damaged_graphs(encoder, None, setting, graphs[:1], visible[:1], removed[:1], 3, 5, CONFIG, CPU)[0]
    b = repair_damaged_graphs(encoder, None, setting, graphs[:1], visible[:1], [other], 3, 5, CONFIG, CPU)[0]
    assert np.array_equal(a.added, b.added)


# ---------------------------------------------------------------- realism


def test_histograms_by_hand():
    triangle_plus_leaf = adjacency_from_keys(np.array([0 * 4 + 1, 0 * 4 + 2, 1 * 4 + 2, 2 * 4 + 3]), 4)
    assert degree_histogram(triangle_plus_leaf).tolist() == [0, 1, 2, 1]
    clustering = clustering_histogram(triangle_plus_leaf, bins=2)                  # coeffs 1, 1, 1/3, 0
    assert clustering.tolist() == [2, 2]
    k3 = adjacency_from_keys(np.array([1, 2, 5]), 3)                              # triangle: eigenvalues 0, 1.5, 1.5
    hist = spectral_histogram(k3, bins=4)                                         # bins of width ~0.5 on [0, 2]
    assert hist.tolist() == [1, 0, 0, 2]


def test_mmd_zero_for_identical_sets_and_positive_otherwise():
    graphs = generate_sbm_collection(replace(CONFIG.collection, graphs=4))
    adj = [adjacency_from_keys(pair_keys(g.edges, 100), 100) for g in graphs]
    same = realism(adj[:2], adj[:2])
    assert all(abs(v) < 1e-12 for v in same.values())
    empty_ish = [adjacency_from_keys(pair_keys(g.edges[:20], 100), 100) for g in graphs[2:]]
    assert all(v > 0.01 for v in realism(adj[:2], empty_ish).values())
    assert mmd_gaussian_tv([np.array([1.0, 0])], [np.array([0, 1.0])], sigma=1.0) > 0


def test_diversity():
    assert added_jaccard_diversity(np.array([[1, 2], [1, 2]])) == 1.0
    assert added_jaccard_diversity(np.array([[1, 2], [3, 4]])) == 0.0
    assert np.isclose(added_jaccard_diversity(np.array([[1, 2], [2, 3]])), 1 / 3)


def test_guidance_strength_is_the_typical_step_size(world):
    from hypstab.collection.repair import guidance_step
    graphs, encoder, _, visible, _ = world
    emb = encode_graphs(encoder, graphs[:1], visible[:1], CONFIG, CPU)
    stacked = StackedLatents.build([graph_latent(emb[0], graphs[0].index, 5, CONFIG)], 2)
    known = [torch.as_tensor(visible[0])]
    for strength in (0.001, 0.1):
        moved = guidance_step(stacked.x0, stacked, known, strength, CONFIG) - stacked.x0
        rms = moved.pow(2).mean(dim=(1, 2)).sqrt()
        assert torch.allclose(rms, torch.full_like(rms, strength), rtol=1e-4)
    assert torch.equal(guidance_step(stacked.x0, stacked, known, 0.0, CONFIG), stacked.x0)


def test_selection_script_smoke(tmp_path):
    import json
    import subprocess
    import sys

    run_dir = tmp_path / "run"
    base = [sys.executable, str(REPO_ROOT / "scripts" / "collection_encoder.py"), "--run-dir", str(run_dir),
            "--set", "collection.graphs=6", "--set", "split.train_graphs=3", "--set", "split.validation_graphs=2",
            "--set", "split.test_graphs=1", "--set", "selection.validation_graphs=2",
            "--set", "selection.reconstructions=2",
            "--set", "encoder.max_epochs=2", "--set", "encoder.dim=8", "--set", "run.device=\"cpu\""]
    subprocess.run(base, check=True, capture_output=True, cwd=REPO_ROOT)
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "collection_denoisers.py"), "--run-dir", str(run_dir),
                    "--k", "3", "--architectures", "mlp", "--epochs", "2"], check=True, capture_output=True,
                   cwd=REPO_ROOT)
    select = [sys.executable, str(REPO_ROOT / "scripts" / "collection_select.py"), "--run-dir", str(run_dir),
              "--k", "3", "--architectures", "mlp", "--t-star", "5", "--guidance", "0", "0.01"]
    subprocess.run(select, check=True, capture_output=True, cwd=REPO_ROOT)
    names = sorted(p.stem for p in (run_dir / "selection").glob("*.json"))
    assert "no_diffusion" in names and "clamp_only_k3" in names
    assert "diffusion_mlp_L0_k3_t5_g0.01_clip1" in names and "guidance_only_k3_t5_g0_clip0" in names
    assert len(names) == 3 + 1 + 4 + 4
    row = json.loads((run_dir / "selection" / "no_diffusion.json").read_text())
    assert 0 <= row["return_rate"] <= 1 and row["diversity_mean_jaccard"] == 1.0
    again = subprocess.run(select, check=True, capture_output=True, cwd=REPO_ROOT, text=True)
    assert again.stdout.count("[select] {") == 0                                  # all skipped (resume)
    assert (run_dir / "selection_summary.csv").exists()
