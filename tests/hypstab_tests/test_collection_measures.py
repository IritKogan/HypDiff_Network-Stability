"""Tests for PROTEINS module 5: per-graph k inside the repair, and measures for graphs of any size."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import CollectionGraph
from hypstab.collection.diffusion import AttentionDenoiser
from hypstab.collection.measures import (
    graph_measures,
    pool_measures,
    realism_of_repairs,
    repaired_adjacency,
)
from hypstab.collection.repair import RepairSetting, repair_damaged_graphs
from hypstab.data.split import pair_keys
from hypstab.training.autoencoder import build_autoencoder

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")
BINS = (0, 1, 2, 3)


# --------------------------------------------------------------------------- settings


def test_setting_k_per_graph_and_names():
    per_size = RepairSetting("diffusion", "attention", 2, 10, 250, 0.0, True, "per_size")
    assert [per_size.k_for(n) for n in (4, 14, 15, 40, 99)] == [1, 1, 2, 4, 10]
    assert per_size.name == "diffusion_attention_L2_s10_t250_g0_clip1"
    fixed = RepairSetting("clamp_only", k=3, community_rule="fixed")
    assert fixed.k_for(4) == 3 and fixed.name == "clamp_only_k3fixed"
    sbm = RepairSetting("diffusion", "mlp", 0, 5, 100, 0.0, False)          # unchanged SBM naming
    assert sbm.k_for(100) == 5 and sbm.name == "diffusion_mlp_L0_k5_t100_g0_clip0"
    assert RepairSetting("guidance_only", "", 0, 20, 999, 0.1, False, "per_size").name == \
        "guidance_only_s20_t999_g0.1_clip0"


# --------------------------------------------------------------------------- measures by hand


def test_graph_measures_hand_example():
    # 4 nodes, 6 pairs. Visible edges 0-1, 1-2, 2-3; removed 0-2. Candidates: 0-2 (removed), 0-3, 1-3 (non-edges).
    n = 4
    removed = np.array([[0, 2]])
    candidates = np.array([0 * 4 + 2, 0 * 4 + 3, 1 * 4 + 3])            # keys 2, 3, 7 (sorted)
    added = np.array([[2], [2], [3]])                                       # K = 3 repairs, m = 1
    hits = np.array([[True], [True], [False]])
    score = np.array([0.9, 0.5, 0.5])
    g = graph_measures(n, removed, added, hits, candidates, score, BINS)
    assert g.candidates == 3 and g.removed == 1
    assert g.return_rate == pytest.approx(2 / 3)
    assert g.random_reference == pytest.approx(1 / 3)
    # counts: 0-2 -> 2, 0-3 -> 1, 1-3 -> 0: the removed edge beats both non-edges
    assert g.frequency_auc == pytest.approx(1.0)
    assert g.score_auc == pytest.approx(1.0)
    # Jaccard of {2},{2},{3}: pairs (1, 0, 0) -> 1/3
    assert g.diversity == pytest.approx(1 / 3)
    assert g.bin_pairs.tolist() == [1, 1, 1, 0] and g.bin_removed.tolist() == [0, 0, 1, 0]


def test_frequency_auc_counts_ties_as_half_and_deterministic_methods_sit_at_half():
    n = 4
    removed = np.array([[0, 2]])
    candidates = np.array([2, 3, 7])
    same_every_time = np.array([[3], [3], [3]])                             # always the WRONG pair
    g = graph_measures(n, removed, same_every_time, np.zeros((3, 1), bool), candidates, np.array([0.1, 0.9, 0.2]),
                       BINS)
    # counts 0, 3, 0: vs 0-3 lost, vs 1-3 tie -> (0 + 0.5) / 2
    assert g.frequency_auc == pytest.approx(0.25)
    assert g.score_auc == pytest.approx(0.0)                                 # 0.1 loses to 0.9 and to 0.2


def test_complete_candidates_are_refused():
    with pytest.raises(ValueError, match="complete"):
        graph_measures(3, np.array([[0, 1]]), np.array([[1]]), np.ones((1, 1), bool), np.array([1]),
                       np.array([1.0]), BINS)


def test_pool_means_every_graph_once_and_sums_bins():
    a = graph_measures(4, np.array([[0, 2]]), np.array([[2], [2], [3]]), np.array([[1], [1], [0]], bool),
                       np.array([2, 3, 7]), np.array([0.9, 0.5, 0.5]), BINS)
    b = graph_measures(4, np.array([[0, 2]]), np.array([[3], [3], [3]]), np.zeros((3, 1), bool),
                       np.array([2, 3, 7]), np.array([0.1, 0.9, 0.2]), BINS)
    pooled = pool_measures([a, b], BINS)
    assert pooled["graphs"] == 2
    assert pooled["return_rate"] == pytest.approx((2 / 3 + 0) / 2)
    assert pooled["return_minus_random"] == pytest.approx((2 / 3 - 1 / 3 + 0 - 1 / 3) / 2)
    assert pooled["frequency_auc"] == pytest.approx((1.0 + 0.25) / 2)
    assert pooled["frequency_bins"]["3+"] == {"pairs": 1, "share_original": 0.0}
    assert pooled["frequency_bins"]["2-2"] == {"pairs": 1, "share_original": 1.0}


def test_realism_of_repairs_with_different_sizes():
    small = (4, np.array([[0, 1], [1, 2], [2, 3]]))
    big = (6, np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]]))
    same = [repaired_adjacency(4, small[1][:2], np.array([2 * 4 + 3])),
            repaired_adjacency(6, big[1][:5], np.array([0 * 6 + 5]))]
    result = realism_of_repairs([small, big], same)
    assert all(abs(v) < 1e-12 for v in result.values())                     # repaired = complete -> MMD 0
    other = [repaired_adjacency(4, small[1][:2], np.array([0 * 4 + 3])),
             repaired_adjacency(6, big[1][:5], np.array([0 * 6 + 2]))]
    assert realism_of_repairs([small, big], other)["mmd_degree"] > 0


# --------------------------------------------------------------------------- repair with k per graph


def _graph(index, n, p, seed):
    rng = np.random.default_rng(seed)
    u, v = np.triu_indices(n, 1)
    keep = rng.random(len(u)) < p
    edges = np.stack([u[keep], v[keep]], axis=1).astype(np.int64)
    return CollectionGraph(index=index, node_count=n, edges=edges, blocks=np.zeros(n, dtype=np.int64))


@pytest.mark.parametrize("method", ["diffusion", "clamp_only", "common_neighbours"])
def test_repair_with_k_per_graph_size_and_scores_for_measures(method):
    torch.manual_seed(0)
    encoder = build_autoencoder(5, CONFIG).eval()
    config = replace(CONFIG, features=replace(CONFIG.features, pe_dim=4))
    graphs = [_graph(0, 6, 0.5, 1), _graph(1, 23, 0.25, 2)]
    rng = np.random.default_rng(3)
    visible, removed = [], []
    for g in graphs:
        cut = rng.choice(len(g.edges), size=max(1, len(g.edges) // 3), replace=False)
        keep = np.ones(len(g.edges), bool)
        keep[cut] = False
        visible.append(g.edges[keep])
        removed.append(g.edges[cut])
    denoiser = AttentionDenoiser(CONFIG.encoder.dim, 16, 2, 4).eval() if method == "diffusion" else None
    setting = RepairSetting(method, "attention" if method == "diffusion" else "", 2, 10, 20, 0.0, True, "per_size")
    results = repair_damaged_graphs(encoder, denoiser, setting, graphs, visible, removed, 4, 9, config, CPU)
    for g, v, r, res in zip(graphs, visible, removed, results):
        assert res.candidate_keys.shape == res.mean_score.shape
        assert np.all(np.diff(res.candidate_keys) > 0)                              # sorted, unique
        assert np.isin(pair_keys(r, g.node_count), res.candidate_keys).all()
        assert not np.isin(pair_keys(v, g.node_count), res.candidate_keys).any()
        measures = graph_measures(g.node_count, r, res.added, res.hits, res.candidate_keys, res.mean_score, BINS)
        assert 0 <= measures.frequency_auc <= 1 and 0 <= measures.score_auc <= 1
        assert measures.random_reference == pytest.approx(len(r) / len(res.candidate_keys))
    if method == "common_neighbours":                  # deterministic: same pairs in every repair
        assert all(np.all(res.added == res.added[0]) for res in results)
