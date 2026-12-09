"""Stage 3: hyperbolic autoencoder (HGCN + Fermi-Dirac) trained on a graph COLLECTION (Decision 15).

The same model as the single-graph code (hypstab/training/autoencoder.build_autoencoder: round-1 paper package,
NO edge drop). The graphs of a part are put side by side in ONE block-diagonal graph (global node id =
position * n + local id), so a full-batch epoch encodes all of them at once and no message crosses graphs.

Training (train graphs only, complete): positives = all their edges; negatives = per graph,
``negatives_per_positive`` x its edge count non-edges of THAT graph (never pairs across graphs; capped at the
graph's number of non-edges for small dense graphs), resampled every epoch from np.random.default_rng([encoder.seed, 1]). Loss = BCE positives + BCE negatives (as link_loss).

Laplacian features (features.mode "laplacian_degree", features.pe_augment): eigenvector signs (and, for nearly
equal eigenvalues, the basis) are arbitrary, so in every TRAINING epoch each graph's eigenvector columns get a random
sign ("sign", Dwivedi et al. 2020) or a random rotation ("rotation") from np.random.default_rng([encoder.seed, 4]).
Validation and repair use the eigensolver's output unchanged.

Early stopping (validation graphs only): in every validation graph a fixed share
(encoder_validation.hidden_fraction) of its edges is hidden; the encoder sees the remaining edges, the features
are computed from them too, and the AUC of hidden edges vs the same number of non-edges of the COMPLETE graph is
pooled over the validation graphs. Hidden edges / negatives are drawn once from
SeedSequence([encoder.seed, 3, graph index]). Test graphs are never passed to this module.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from hypstab.collection.config import CollectionConfig
from hypstab.collection.data import CollectionGraph, node_features
from hypstab.data.split import pair_keys, sample_non_edges
from hypstab.models.hgcn import normalized_adjacency
from hypstab.training.autoencoder import HyperbolicAutoencoder, build_autoencoder, link_loss, validation_auc

NEGATIVE_STREAM = 1
VALIDATION_STREAM = 3
SIGN_STREAM = 4


@dataclass
class GraphBatch:
    """Several graphs as one block-diagonal graph."""
    graph_indices: np.ndarray      # collection index of each graph, in batch order
    offsets: np.ndarray            # first global node id of each graph (len = graphs + 1)
    features: Tensor               # (total nodes, feature dim)
    adjacency: Tensor              # sparse normalised A + I of the visible edges

    def global_pairs(self, position: int, local_pairs: np.ndarray) -> np.ndarray:
        return np.asarray(local_pairs, dtype=np.int64).reshape(-1, 2) + self.offsets[position]

    def node_slice(self, position: int) -> slice:
        return slice(int(self.offsets[position]), int(self.offsets[position + 1]))


def build_batch(graphs: list[CollectionGraph], visible_edges: list[np.ndarray], feature_mode: str,
                adjacency_norm: str, device: torch.device, pe_dim: int = 0, tag_count: int = 0) -> GraphBatch:
    """Block-diagonal batch; features and adjacency come ONLY from ``visible_edges`` (one array per graph).

    Graphs may have different node counts (PROTEINS): the block-diagonal form needs no padding, so no fake node
    ever enters the encoder. Node tags (feature mode "laplacian_degree_tags") are read from ``graph.node_tags``.
    """
    sizes = np.array([g.node_count for g in graphs], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    features = torch.cat([node_features(e, g.node_count, feature_mode, pe_dim,
                                        getattr(g, "node_tags", None), tag_count, getattr(g, "centre", None))
                          for g, e in zip(graphs, visible_edges)])
    edges = np.concatenate([np.asarray(e, dtype=np.int64).reshape(-1, 2) + offsets[i]
                            for i, e in enumerate(visible_edges)])
    adjacency = normalized_adjacency(int(offsets[-1]), edges, device, adjacency_norm)
    return GraphBatch(np.array([g.index for g in graphs]), offsets, features.to(device), adjacency)


def validation_task(graph: CollectionGraph, hidden_fraction: float, seed: int):
    """(visible edges, hidden edges, non-edges) of one validation graph; fixed by (seed, graph index)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, VALIDATION_STREAM, graph.index]))
    m = len(graph.edges)
    hidden_count = max(1, int(np.floor(hidden_fraction * m + 0.5)))
    hidden_mask = np.zeros(m, dtype=bool)
    hidden_mask[rng.choice(m, size=hidden_count, replace=False)] = True
    negatives = sample_non_edges(hidden_count, graph.node_count, pair_keys(graph.edges, graph.node_count), rng)
    return graph.edges[~hidden_mask], graph.edges[hidden_mask], negatives


@dataclass
class CollectionEncoderResult:
    model: HyperbolicAutoencoder      # best epoch (pooled validation AUC), eval mode
    history: dict[str, Any]
    audit: dict[str, Any]


def augmented_features(batch: GraphBatch, pe_dim: int, mode: str, rng: np.random.Generator) -> Tensor:
    """Training-only augmentation of each graph's first ``pe_dim`` (eigenvector) columns.

    "sign": every column times a random sign (Dwivedi et al. 2020).
    "rotation": the k columns times a random orthogonal k x k matrix (QR of a Gaussian, sign-corrected =
    Haar), per graph: eigenvectors of (nearly) equal eigenvalues are defined only up to a rotation.
    """
    graphs = len(batch.graph_indices)
    features = batch.features.clone()
    if mode == "sign":
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(graphs, pe_dim))
        per_node = np.repeat(signs, np.diff(batch.offsets), axis=0)
        features[:, :pe_dim] *= torch.as_tensor(per_node, device=features.device)
        return features
    if mode == "rotation":
        q, r = np.linalg.qr(rng.standard_normal((graphs, pe_dim, pe_dim)))
        q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
        for position in range(graphs):
            rows = batch.node_slice(position)
            features[rows, :pe_dim] = features[rows, :pe_dim] @ torch.as_tensor(
                q[position], dtype=features.dtype, device=features.device)
        return features
    raise ValueError(f"unknown augmentation {mode!r}")


def train_collection_encoder(train_graphs: list[CollectionGraph], validation_graphs: list[CollectionGraph],
                             config: CollectionConfig, device: torch.device, log_every: int = 0,
                             audit: bool = False, task_seed: int | None = None) -> CollectionEncoderResult:
    """task_seed: seed of the hidden validation edges / non-edges (default encoder.seed = the old behaviour). The
    Cora ego sweep passes a FIXED seed so every variant and replicate is scored on the same pairs."""
    enc = config.encoder
    feature_mode = config.features.mode
    torch.manual_seed(enc.seed)
    negative_rng = np.random.default_rng([enc.seed, NEGATIVE_STREAM])
    sign_rng = np.random.default_rng([enc.seed, SIGN_STREAM])
    pe_dim = config.features.pe_dim
    augment = (config.features.pe_augment
               if feature_mode in ("laplacian_degree", "laplacian_degree_tags", "laplacian_degree_centre") else "none")

    tags = config.features.tag_count
    train = build_batch(train_graphs, [g.edges for g in train_graphs], feature_mode, enc.adjacency_norm, device,
                        pe_dim, tags)
    train_pos = torch.as_tensor(np.concatenate([train.global_pairs(i, g.edges) for i, g in enumerate(train_graphs)]),
                                device=device)
    task_seed = enc.seed if task_seed is None else task_seed
    tasks = [validation_task(g, config.encoder_validation.hidden_fraction, task_seed) for g in validation_graphs]
    val = build_batch(validation_graphs, [t[0] for t in tasks], feature_mode, enc.adjacency_norm, device, pe_dim,
                      tags)
    val_pos = torch.as_tensor(np.concatenate([val.global_pairs(i, t[1]) for i, t in enumerate(tasks)]), device=device)
    val_neg = torch.as_tensor(np.concatenate([val.global_pairs(i, t[2]) for i, t in enumerate(tasks)]), device=device)
    forbidden = [pair_keys(g.edges, g.node_count) for g in train_graphs]
    # negatives_per_positive x edges, capped at the graph's number of non-edges: small dense PROTEINS graphs have
    # fewer non-edges than edges (78 of 1033, e.g. 5 nodes / 9 edges / 1 non-edge) -> all their non-edges are used.
    # Each group's BCE is its own mean (link_loss), so fewer negatives do not shift the balance. SBM: never capped.
    negative_counts = [min(len(g.edges) * enc.negatives_per_positive,
                           g.node_count * (g.node_count - 1) // 2 - len(g.edges)) for g in train_graphs]

    model = build_autoencoder(train.features.shape[1], config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=enc.learning_rate, weight_decay=enc.weight_decay)
    train_loss: list[float] = []
    val_auc: list[float] = []
    best_auc, best_epoch, best_state = -np.inf, -1, None
    for epoch in range(enc.max_epochs):
        model.train()
        negatives = np.concatenate([
            train.global_pairs(i, sample_non_edges(negative_counts[i], g.node_count, forbidden[i], negative_rng))
            for i, g in enumerate(train_graphs)
        ])
        optimizer.zero_grad()
        features = train.features if augment == "none" else augmented_features(train, pe_dim, augment, sign_rng)
        loss = link_loss(model, model.encode(features, train.adjacency), train_pos,
                         torch.as_tensor(negatives, device=device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite encoder loss at epoch {epoch}")
        loss.backward()
        if enc.grad_clip_norm > 0:   # per parameter, as upstream lp_train.py
            for parameter in model.parameters():
                torch.nn.utils.clip_grad_norm_(parameter, enc.grad_clip_norm)
        optimizer.step()
        train_loss.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            auc = validation_auc(model, model.encode(val.features, val.adjacency), val_pos, val_neg)
        val_auc.append(auc)
        if auc > best_auc:
            best_auc, best_epoch, best_state = auc, epoch, copy.deepcopy(model.state_dict())
        if log_every and epoch % log_every == 0:
            print(f"[collection encoder] epoch {epoch} loss {train_loss[-1]:.4f} val_auc {auc:.4f}", flush=True)
        if epoch - best_epoch >= enc.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    history = {
        "train_loss": train_loss, "val_auc": val_auc, "best_epoch": best_epoch, "best_val_auc": best_auc,
        "epochs_run": len(train_loss), "early_stopped": len(train_loss) < enc.max_epochs,
        "train_graphs": [int(g.index) for g in train_graphs],
        "validation_graphs": [int(g.index) for g in validation_graphs],
        "validation_hidden_edges": int(len(val_pos)),
    }
    audit_record: dict[str, Any] = {}
    if audit:
        index = val.adjacency.indices().cpu().numpy()
        audit_record = {
            "validation_adjacency_pairs": index[:, index[0] != index[1]].T,
            "validation_hidden_pairs": val_pos.cpu().numpy(),
            "validation_features": val.features.cpu().numpy(),
            "validation_offsets": val.offsets,
        }
    return CollectionEncoderResult(model=model, history=history, audit=audit_record)


@torch.no_grad()
def encode_graphs(model: HyperbolicAutoencoder, graphs: list[CollectionGraph], visible_edges: list[np.ndarray],
                  config: CollectionConfig, device: torch.device) -> list[Tensor]:
    """Ball embeddings (n, dim) of every graph, from its visible edges only (complete or damaged graph)."""
    batch = build_batch(graphs, visible_edges, config.features.mode, config.encoder.adjacency_norm, device,
                        config.features.pe_dim, config.features.tag_count)
    embeddings = model.encode(batch.features, batch.adjacency)
    return [embeddings[batch.node_slice(i)] for i in range(len(graphs))]


def reference_aucs(validation_graphs: list[CollectionGraph], config: CollectionConfig, spectral_dim: int = 4) -> dict:
    """AUCs of simple scores on the SAME validation task as the encoder (hidden edges vs non-edges), pooled.

    "true_blocks" (uses the block labels: ceiling, analysis only), "common_neighbours" and "spectral" (cosine of
    the normalised rows of eigenvectors 2 .. spectral_dim + 1 of the normalised Laplacian of the visible graph; no
    learning). References for the encoder's validation AUC, not model inputs.
    """
    from hypstab.collection.data import laplacian_eigenvectors
    from hypstab.metrics import roc_auc

    scores: dict[str, tuple[list, list]] = {"true_blocks": ([], []), "common_neighbours": ([], []), "spectral": ([], [])}
    for graph in validation_graphs:
        visible, hidden, negatives = validation_task(graph, config.encoder_validation.hidden_fraction,
                                                     config.encoder.seed)
        n = graph.node_count
        adjacency = np.zeros((n, n))
        adjacency[visible[:, 0], visible[:, 1]] = adjacency[visible[:, 1], visible[:, 0]] = 1.0
        common = adjacency @ adjacency
        spectral = laplacian_eigenvectors(visible, n, spectral_dim)
        spectral = spectral / (np.linalg.norm(spectral, axis=1, keepdims=True) + 1e-12)
        functions = {
            "true_blocks": lambda p: (graph.blocks[p[:, 0]] == graph.blocks[p[:, 1]]).astype(float),
            "common_neighbours": lambda p: common[p[:, 0], p[:, 1]],
            "spectral": lambda p: np.sum(spectral[p[:, 0]] * spectral[p[:, 1]], axis=1),
        }
        for name, score in functions.items():
            scores[name][0].append(score(hidden))
            scores[name][1].append(score(negatives))
    return {name: roc_auc(np.concatenate(pos), np.concatenate(neg)) for name, (pos, neg) in scores.items()}
