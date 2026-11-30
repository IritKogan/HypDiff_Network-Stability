"""Tests for hypstab/collection/data.py (Decision 15, stages 1-2)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import (
    collection_summary,
    generate_sbm_collection,
    generate_sbm_graph,
    graph_seed,
    laplacian_eigenvectors,
    load_collection,
    node_features,
    save_collection,
    split_graphs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")


@pytest.fixture(scope="module")
def small():
    section = replace(CONFIG.collection, graphs=12)
    split = replace(CONFIG.split, train_graphs=8, validation_graphs=2, test_graphs=2)
    graphs = generate_sbm_collection(section)
    return section, split, graphs, split_graphs(len(graphs), split)


def test_graphs_are_simple_undirected_and_keep_all_nodes(small):
    section, _, graphs, _ = small
    for g in graphs:
        assert g.node_count == 100 and g.blocks.shape == (100,)
        assert g.edges.dtype == np.int64 and g.edges.shape[1] == 2
        assert np.all(g.edges[:, 0] < g.edges[:, 1])                     # canonical, no self-loops
        assert len({tuple(e) for e in g.edges}) == len(g.edges)          # no duplicates
        assert g.edges.min() >= 0 and g.edges.max() < 100
        assert np.bincount(g.blocks, minlength=5).tolist() == [20] * 5   # equal blocks


def test_generation_is_reproducible_and_graphs_differ(small):
    section, _, graphs, _ = small
    again = generate_sbm_graph(section, 3)
    assert np.array_equal(again.edges, graphs[3].edges) and np.array_equal(again.blocks, graphs[3].blocks)
    assert not np.array_equal(graphs[0].edges, graphs[1].edges)


def test_global_rng_untouched(small):
    section, *_ = small
    state = np.random.get_state()[1].copy()
    generate_sbm_graph(section, 0)
    assert np.array_equal(np.random.get_state()[1], state)


def test_shuffle_hides_block_order_but_keeps_the_graph(small):
    section, _, graphs, _ = small
    plain = generate_sbm_graph(replace(section, shuffle_nodes=False), 5)
    shuffled = graphs[5]
    assert np.array_equal(plain.blocks, np.repeat(np.arange(5), 20))
    assert not np.array_equal(shuffled.blocks, plain.blocks)
    # same graph up to relabelling: same edge count and same within-block edges
    assert len(plain.edges) == len(shuffled.edges)
    within = lambda g: int(np.sum(g.blocks[g.edges[:, 0]] == g.blocks[g.edges[:, 1]]))
    assert within(plain) == within(shuffled)
    assert sorted(np.bincount(plain.edges.ravel(), minlength=100)) == \
        sorted(np.bincount(shuffled.edges.ravel(), minlength=100))


def test_split_is_disjoint_complete_and_reproducible(small):
    _, split_section, graphs, split = small
    parts = [split.train, split.validation, split.test]
    assert [len(p) for p in parts] == [8, 2, 2]
    assert sorted(np.concatenate(parts).tolist()) == list(range(len(graphs)))
    assert np.array_equal(split_graphs(len(graphs), split_section).test, split.test)
    assert split.part_of(int(split.test[0])) == "test"
    with pytest.raises(ValueError):
        split_graphs(len(graphs) + 1, split_section)


def test_features_from_visible_edges_only():
    edges = np.array([[0, 1], [1, 2]])
    full = node_features(edges, 4, "identity_degree").numpy()
    assert full.shape == (4, 5)
    assert np.allclose(full[:, :4], np.eye(4))
    assert np.allclose(full[:, 4], np.array([2, 3, 2, 1]) / 4)           # (degree + 1) / n
    damaged = node_features(edges[:1], 4, "identity_degree").numpy()       # edge (1, 2) removed
    assert np.allclose(damaged[:, 4], np.array([2, 2, 1, 1]) / 4)
    assert node_features(edges, 4, "identity").shape == (4, 4)
    with pytest.raises(ValueError):
        node_features(edges, 4, "original")


def test_save_load_round_trip(small, tmp_path):
    _, _, graphs, split = small
    save_collection(tmp_path / "collection.npz", graphs, split)
    loaded, loaded_split = load_collection(tmp_path / "collection.npz")
    assert len(loaded) == len(graphs)
    for a, b in zip(graphs, loaded):
        assert a.index == b.index and a.node_count == b.node_count
        assert np.array_equal(a.edges, b.edges) and np.array_equal(a.blocks, b.blocks)
    for name in ("train", "validation", "test"):
        assert np.array_equal(getattr(split, name), getattr(loaded_split, name))


def test_summary_matches_the_planned_density(small):
    summary = collection_summary(small[2])
    # Claude's planning check (200 simulated graphs): ~299 edges, mean degree 6, ~2/3 inside blocks
    assert 240 < summary["edges_mean"] < 360
    assert 0.55 < summary["within_block_share"] < 0.75


def test_laplacian_features_do_not_depend_on_node_numbers(small):
    section, _, graphs, _ = small
    plain = generate_sbm_graph(replace(section, shuffle_nodes=False), 5)
    shuffled = graphs[5]
    # recover the relabelling from the blocks is not possible; use the generator's permutation instead
    rng = np.random.default_rng(graph_seed(section.seed, 5, stream=1))
    permutation = rng.permutation(100)
    a = node_features(plain.edges, 100, "laplacian_degree", pe_dim=8).numpy()
    b = node_features(shuffled.edges, 100, "laplacian_degree", pe_dim=8).numpy()
    # same rows, relabelled, up to the sign of each eigenvector (eigenvalues distinct here)
    assert np.allclose(np.abs(a), np.abs(b[permutation]), atol=1e-6)
    assert np.allclose(a[:, -1], b[permutation, -1])


def test_laplacian_eigenvectors_basic():
    edges = np.array([[0, 1], [1, 2], [2, 3]])          # path graph + isolated node 4
    vectors = laplacian_eigenvectors(edges, 5, 2)
    assert vectors.shape == (5, 2)
    assert np.allclose(vectors.T @ vectors, np.eye(2), atol=1e-8)
    with pytest.raises(ValueError):
        laplacian_eigenvectors(edges, 5, 5)
