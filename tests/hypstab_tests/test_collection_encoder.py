"""Tests for hypstab/collection/encoder.py (Decision 15, stage 3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import generate_sbm_collection, node_features
from hypstab.collection.encoder import (
    augmented_features,
    build_batch,
    reference_aucs,
    encode_graphs,
    train_collection_encoder,
    validation_task,
)
from hypstab.data.split import pair_keys

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")


def small_config(epochs: int = 30):
    return replace(
        BASE,
        collection=replace(BASE.collection, graphs=14),
        split=replace(BASE.split, train_graphs=10, validation_graphs=2, test_graphs=2),
        encoder=replace(BASE.encoder, dim=16, max_epochs=epochs, patience=epochs),
    )


@pytest.fixture(scope="module")
def setup():
    config = small_config()
    graphs = generate_sbm_collection(config.collection)
    train, validation = graphs[:10], graphs[10:12]
    result = train_collection_encoder(train, validation, config, CPU, audit=True)
    return config, graphs, train, validation, result


def test_batch_is_block_diagonal():
    graphs = generate_sbm_collection(replace(BASE.collection, graphs=3))
    batch = build_batch(graphs, [g.edges for g in graphs], "identity_degree", "row", CPU)
    assert batch.offsets.tolist() == [0, 100, 200, 300]
    index = batch.adjacency.indices().numpy()
    graph_of = index // 100
    assert np.all(graph_of[0] == graph_of[1])                    # no entry crosses graphs
    assert batch.features.shape == (300, 101)
    # each graph's features = its own identity + degree column
    assert torch.equal(batch.features[100:200], node_features(graphs[1].edges, 100, "identity_degree"))
    lap = build_batch(graphs, [g.edges for g in graphs], "laplacian_degree", "row", CPU, pe_dim=8)
    assert lap.features.shape == (300, 9)


@pytest.mark.parametrize("mode", ["sign", "rotation"])
def test_augmentation_changes_only_the_eigenvector_columns(mode):
    graphs = generate_sbm_collection(replace(BASE.collection, graphs=3))
    batch = build_batch(graphs, [g.edges for g in graphs], "laplacian_degree", "row", CPU, pe_dim=8)
    out = augmented_features(batch, 8, mode, np.random.default_rng(0))
    assert torch.equal(out[:, 8], batch.features[:, 8])                      # degree column untouched
    assert not torch.allclose(out[:, :8], batch.features[:, :8])
    for position in range(3):
        rows = batch.node_slice(position)
        # pairwise inner products inside a graph are unchanged (sign flips and rotations are orthogonal)
        assert torch.allclose(out[rows, :8] @ out[rows, :8].T,
                              batch.features[rows, :8] @ batch.features[rows, :8].T, atol=1e-5)


def test_validation_task_is_fixed_and_hides_edges():
    graph = generate_sbm_collection(replace(BASE.collection, graphs=1))[0]
    visible, hidden, negatives = validation_task(graph, 0.1, seed=5)
    again = validation_task(graph, 0.1, seed=5)
    assert all(np.array_equal(a, b) for a, b in zip((visible, hidden, negatives), again))
    assert len(hidden) == int(np.floor(0.1 * len(graph.edges) + 0.5)) and len(negatives) == len(hidden)
    assert len(visible) + len(hidden) == len(graph.edges)
    keys = set(pair_keys(graph.edges, 100).tolist())
    assert not keys & set(pair_keys(negatives, 100).tolist())     # negatives are true non-edges
    assert not set(pair_keys(hidden, 100).tolist()) & set(pair_keys(visible, 100).tolist())


def test_hidden_validation_edges_never_reach_the_encoder(setup):
    _, _, _, _, result = setup
    audit = result.audit
    adjacency = {tuple(p) for p in np.sort(audit["validation_adjacency_pairs"], axis=1).tolist()}
    hidden = {tuple(p) for p in np.sort(audit["validation_hidden_pairs"], axis=1).tolist()}
    assert hidden and not adjacency & hidden
    # degree column is computed without the hidden edges
    features = audit["validation_features"]
    for position in range(len(audit["validation_offsets"]) - 1):
        lo, hi = audit["validation_offsets"][position], audit["validation_offsets"][position + 1]
        degree_in_adjacency = np.bincount(
            [a - lo for pair in adjacency for a in pair if lo <= a < hi], minlength=hi - lo)
        assert np.allclose(features[lo:hi, -1], (degree_in_adjacency + 1) / (hi - lo))


def test_only_train_and_validation_graphs_are_used(setup):
    _, graphs, train, validation, result = setup
    assert result.history["train_graphs"] == [g.index for g in train]
    assert result.history["validation_graphs"] == [g.index for g in validation]
    assert not set(result.history["train_graphs"]) & {g.index for g in graphs[12:]}


def test_training_runs_and_learns(setup):
    _, _, _, _, result = setup
    history = result.history
    assert history["epochs_run"] == 30 and len(history["val_auc"]) == 30
    assert np.isfinite(history["train_loss"]).all()
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["best_val_auc"] > 0.5


def test_training_is_reproducible(setup):
    config, _, train, validation, result = setup
    again = train_collection_encoder(train, validation, config, CPU)
    assert np.allclose(again.history["train_loss"], result.history["train_loss"], atol=1e-5)


def test_encode_graphs_uses_only_visible_edges(setup):
    config, graphs, _, _, result = setup
    graph = graphs[12]
    full = encode_graphs(result.model, [graph], [graph.edges], config, CPU)[0]
    alone = encode_graphs(result.model, [graph, graphs[13]], [graph.edges, graphs[13].edges], config, CPU)[0]
    assert full.shape == (100, 16)
    assert torch.allclose(full, alone, atol=1e-5)                 # other graphs in the batch do not matter
    damaged = encode_graphs(result.model, [graph], [graph.edges[: len(graph.edges) // 2]], config, CPU)[0]
    assert not torch.allclose(full, damaged)


def test_reference_aucs_order(setup):
    config, graphs, _, _, _ = setup
    references = reference_aucs(graphs[:4], config)
    assert set(references) == {"true_blocks", "common_neighbours", "spectral"}
    assert references["true_blocks"] > 0.6                     # blocks separate hidden edges from non-edges


def test_script_smoke(tmp_path):
    import json
    import subprocess
    import sys

    run_dir = tmp_path / "run"
    command = [sys.executable, str(REPO_ROOT / "scripts" / "collection_encoder.py"), "--run-dir", str(run_dir),
               "--set", "collection.graphs=6", "--set", "split.train_graphs=3", "--set", "split.validation_graphs=2",
               "--set", "split.test_graphs=1", "--set", "selection.validation_graphs=2",
               "--set", "encoder.max_epochs=3", "--set", "encoder.dim=8", "--set", "run.device=\"cpu\"", "--zip"]
    subprocess.run(command, check=True, capture_output=True, cwd=REPO_ROOT)
    for name in ("config.toml", "run_info.json", "collection.npz", "collection_summary.json", "encoder.pt",
                 "encoder_history.json", "summary.json"):
        assert (run_dir / name).exists(), name
    assert (tmp_path / "run.zip").exists()
    assert json.loads((run_dir / "summary.json").read_text())["epochs_run"] == 3
