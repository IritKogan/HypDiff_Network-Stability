"""HepTh citation pilot (hypstab/collection/hepth.py) and the sparse Laplacian features (collection/data.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection.data import (EigensolverError, laplacian_eigenvectors, node_features,
                                     padded_laplacian_eigenvectors, sparse_laplacian_eigenvectors)
from hypstab.collection.repair import candidate_pairs
from hypstab.config import ConfigError
from hypstab.models.hgcn import normalized_adjacency
from hypstab.training.autoencoder import build_autoencoder

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "hypstab" / "hepth.toml"
EIG = dict(eig_tol=1e-10, dense_max_nodes=200, residual_max=1e-6, block_guard=4, eig_max_iter=5000, eig_seed=0,
           dense_fallback_max_nodes=0)


# --------------------------------------------------------------------------- config


def raw_config() -> dict:
    import tomllib
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def test_config_loads_and_round_trips():
    config = H.load_hepth_config(CONFIG)
    again = H.hepth_config_from_dict(__import__("tomllib").loads(H.hepth_config_to_toml(config)))
    assert again == config


@pytest.mark.parametrize("change", [
    lambda r: r["damage"].update(extra=1),
    lambda r: r["damage"].pop("seed"),
    lambda r: r["damage"].update(levels=[0.3, 0.1]),
    lambda r: r["damage"].update(band_low=0.4, band_high=0.6),          # band narrower than the 30 % level
    lambda r: r["benchmark"].update(group="test"),
    lambda r: r["benchmark"].update(batch_sizes=[8, 1]),
    lambda r: r["features"].update(mode="laplacian_degree_centre"),
])
def test_config_rejects(change):
    raw = raw_config()
    change(raw)
    with pytest.raises(ConfigError):
        H.hepth_config_from_dict(raw)


# --------------------------------------------------------------------------- time


def test_arxiv_month_parses_old_ids_and_leading_zeros():
    months = H.arxiv_month(np.array([9501001, 9912293, 1001, 10001, 111002, 304271]))
    assert months.tolist() == [1995 * 12, 1999 * 12 + 11, 2000 * 12, 2000 * 12 + 9, 2001 * 12 + 10, 2003 * 12 + 3]


@pytest.mark.parametrize("bad", [9513001, 9500001, 9501000, 0, 12345678])
def test_arxiv_month_rejects_invalid_ids(bad):
    with pytest.raises(ValueError):
        H.arxiv_month(np.array([9501001, bad]))


def test_chronological_split_never_splits_a_month():
    month = np.repeat(np.arange(10), [5, 5, 5, 5, 5, 5, 5, 20, 5, 5])   # one big month at the 70 % mark
    split = H.chronological_split(month, H.HepthSplitSection(0.70, 0.15))
    groups = split.group_of(month)
    for m in np.unique(month):
        assert len(set(groups[month == m])) == 1
    share = np.cumsum([5] * 7 + [20, 5, 5]) / 65
    assert split.train_end == int(np.argmax(share >= 0.70))            # the cut month goes to the earlier group
    with pytest.raises(ValueError):
        split.bounds("test")


# --------------------------------------------------------------------------- windows


def toy_citations() -> H.Citations:
    """Papers as YYMMNNN ids: old (1995-01), window (1995-04), later (1995-07)."""
    old = [9501001, 9501002, 9501003, 9501004]
    new = [9504001, 9504002, 9504003]
    later = [9507001]
    rows = [
        (9504001, 9501001), (9504001, 9501002), (9504001, 9501003),     # targets of paper A = 9504001
        (9504002, 9501002), (9504002, 9504001), (9504001, 9504002),     # mutual between two window papers
        (9501001, 9501002), (9501002, 9501003),                        # history (background)
        (9501004, 9504003),                                            # old paper cites a window paper: uncertain
        (9504003, 9501004),                                            # ... and the window paper cites it back
        (9504003, 9507001),                                            # citation to a later paper: excluded
        (9507001, 9501001),                                            # later paper: outside the pool
    ]
    return H.build_citations(np.array(rows))


def idx(cit, paper):
    return int(np.searchsorted(cit.papers, paper))


def test_window_statuses_and_owner_rule():
    cit = toy_citations()
    start = 1995 * 12 + 3
    w = H.build_window(cit, start, start)
    n = len(cit.papers)
    key = lambda a, b: int(H.undirected_keys(np.array([idx(cit, a)]), np.array([idx(cit, b)]), n)[0])
    assert set(w.target_keys.tolist()) == {key(9504001, 9501001), key(9504001, 9501002), key(9504001, 9501003),
                                           key(9504002, 9501002), key(9504001, 9504002), key(9504003, 9501004)}
    assert set(w.background_keys.tolist()) == {key(9501001, 9501002), key(9501002, 9501003)}
    assert w.uncertain_keys.size == 0                                  # its only pair is a target (target wins)
    assert w.counts["target_with_uncertain_direction"] == 1
    assert w.counts["mutual_both_targets"] == 1
    assert w.counts["citations_to_later_than_window"] == 1
    owner = dict(zip(w.target_keys.tolist(), w.target_owner.tolist()))
    assert owner[key(9504001, 9504002)] == max(idx(cit, 9504001), idx(cit, 9504002))   # technical rule
    assert owner[key(9504003, 9501004)] == idx(cit, 9504003)
    assert not set(w.target_keys) & set(w.background_keys)


def damage_section(**kw) -> H.HepthDamageSection:
    base = dict(levels=(0.1, 0.2, 0.3), attacks=("random", "medium_degree"), band_low=0.25, band_high=0.75,
                series=3, seed=7)
    base.update(kw)
    return H.HepthDamageSection(**base)


def random_window(seed=0, n_old=60, n_new=30, per_new=8) -> tuple[H.Citations, H.WindowGraph]:
    rng = np.random.default_rng(seed)
    old = [9501000 + i + 1 for i in range(n_old)]
    new = [9504000 + i + 1 for i in range(n_new)]
    rows = set()
    for i, a in enumerate(old):
        for b in rng.choice(old[:i] or old[:1], size=min(3, max(i, 1)), replace=False):
            if a != b:
                rows.add((a, int(b)))
    for a in new:
        for b in rng.choice(old, size=per_new, replace=False):
            rows.add((a, int(b)))
    cit = H.build_citations(np.array(sorted(rows)))
    return cit, H.build_window(cit, 1995 * 12 + 3, 1995 * 12 + 3)


def test_damage_levels_nested_and_band_only():
    cit, w = random_window()
    d = damage_section()
    for attack in d.attacks:
        order, rec = H.damage_order(w, attack, d, 0, 1)
        masks = [H.removed_mask(w, order, level) for level in d.levels]
        assert all((masks[i] <= masks[i + 1]).all() for i in range(2))
        assert [int(m.sum()) for m in masks] == [int(np.floor(l * len(w.target_keys))) for l in d.levels]
        again, _ = H.damage_order(w, attack, d, 0, 1)
        assert (again == order).all()                                   # reproducible from the seed
    order, rec = H.damage_order(w, "medium_degree", d, 0, 1)
    total = len(w.target_keys)
    rank = np.empty(total, int)
    rank[np.lexsort((rec["tie_key"], H.degree_products(w)))] = np.arange(total)
    assert ((rank[order] >= np.floor(0.25 * total)) & (rank[order] < np.ceil(0.75 * total))).all()


def test_damage_refuses_a_band_too_small():
    cit, w = random_window()
    with pytest.raises(ValueError):
        H.damage_order(w, "medium_degree", damage_section(band_low=0.45, band_high=0.55), 0, 0)


# --------------------------------------------------------------------------- neighbourhood, candidates, leakage


def test_examples_pass_leakage_checks_and_counts_are_consistent():
    cit, w = random_window(seed=3)
    d = damage_section()
    order, _ = H.damage_order(w, "random", d, 0, 0)
    removed = H.removed_mask(w, order, 0.3)
    adj = H.visible_adjacency(w, removed)
    for centre in np.unique(w.target_owner[removed]):
        ex = H.centre_example(w, removed, adj, int(centre), 2)
        H.check_example(w, removed, ex)
        assert ex.m == int((removed & (w.target_owner == centre)).sum())
        assert ex.k == min(ex.m, len(ex.candidates))


def test_check_example_catches_a_visible_removed_edge():
    cit, w = random_window(seed=4)
    order, _ = H.damage_order(w, "random", damage_section(), 0, 0)
    removed = H.removed_mask(w, order, 0.3)
    centre = int(w.target_owner[removed][0])
    leaky = H.visible_adjacency(w, np.zeros_like(removed))              # built WITHOUT the damage
    ex = H.centre_example(w, removed, leaky, centre, 2)
    with pytest.raises(AssertionError):
        H.check_example(w, removed, ex)


def test_a_paper_cited_only_through_a_hidden_edge_does_not_enter():
    """The leak found on 2026-12-11: paper X is linked to the rest ONLY by the centre's removed citation."""
    rows = [(9504001, 9501001), (9504001, 9501002), (9501001, 9501002),   # A cites 1, 2 (kept)
            (9504001, 9501009)]                                          # A cites X = 9501009 (to be removed)
    cit = H.build_citations(np.array(rows))
    w = H.build_window(cit, 1995 * 12 + 3, 1995 * 12 + 3)
    x = idx(cit, 9501009)
    removed = np.isin(w.target_keys, H.undirected_keys(np.array([idx(cit, 9504001)]), np.array([x]), len(cit.papers)))
    adj = H.visible_adjacency(w, removed)
    ex = H.centre_example(w, removed, adj, idx(cit, 9504001), 2)
    assert x not in ex.nodes
    assert ex.m == 1 and len(ex.removed_local) == 0                     # not covered -> counts as not recovered


def test_outputs_depend_on_visible_edges_only():
    """Two windows with the same visible graph but DIFFERENT hidden citations give identical examples."""
    base = [(9504001, 9501001), (9504001, 9501002), (9501001, 9501002), (9501002, 9501003), (9501003, 9501004)]
    one = H.build_citations(np.array(base + [(9504001, 9501003)]))
    two = H.build_citations(np.array(base + [(9504001, 9501004)]))
    outs = []
    for cit, hidden in ((one, 9501003), (two, 9501004)):
        w = H.build_window(cit, 1995 * 12 + 3, 1995 * 12 + 3)
        a = idx(cit, 9504001)
        removed = np.isin(w.target_keys, H.undirected_keys(np.array([a]), np.array([idx(cit, hidden)]),
                                                           len(cit.papers)))
        ex = H.centre_example(w, removed, H.visible_adjacency(w, removed), a, 2)
        feats = node_features(ex.edges, len(ex.nodes), "laplacian_degree_centre_sparse", 2, centre=ex.centre_local,
                              **EIG)
        outs.append((cit.papers[ex.nodes].tolist(), ex.edges.tolist(), ex.candidates.tolist(), feats))
    assert outs[0][:3] == outs[1][:3]
    assert torch.equal(outs[0][3], outs[1][3])


@pytest.mark.parametrize("case", ["normal", "isolated_centre", "centre_linked_to_all", "excluded"])
def test_direct_candidates_equal_filtered_all_pairs(case):
    rng = np.random.default_rng(1)
    n = 12
    pairs = np.array([(u, v) for u in range(n) for v in range(u + 1, n)])
    edges = pairs[rng.random(len(pairs)) < 0.3]
    centre = 4
    if case == "isolated_centre":
        edges = edges[(edges[:, 0] != centre) & (edges[:, 1] != centre)]
    if case == "centre_linked_to_all":
        edges = np.unique(np.vstack([edges, [[min(centre, v), max(centre, v)] for v in range(n) if v != centre]]),
                          axis=0)
    excluded = np.zeros(n, bool)
    if case == "excluded":
        excluded[[0, 7]] = True
    direct = H.centre_candidates(edges, n, centre, excluded)
    allp = candidate_pairs(edges, n)
    allp = allp[(allp[:, 0] == centre) | (allp[:, 1] == centre)]
    allp = allp[~excluded[np.where(allp[:, 0] == centre, allp[:, 1], allp[:, 0])]]
    assert set(map(tuple, direct.tolist())) == set(map(tuple, allp.tolist()))
    if case == "centre_linked_to_all":
        assert len(direct) == 0


def test_expected_hits_with_ties_and_short_candidates():
    assert H.expected_hits(np.array([3, 2, 2, 1.0]), np.array([1, 1, 0, 0]), 2) == pytest.approx(1.5)
    assert H.expected_hits(np.array([1.0]), np.array([1]), 1) == 1.0
    assert H.expected_hits(np.array([]), np.array([]), 0) == 0.0


# --------------------------------------------------------------------------- sparse Laplacian


def projector(u):
    return u @ u.T


def ring_with_chords(n, seed=0):
    rng = np.random.default_rng(seed)
    edges = {(i, (i + 1) % n) for i in range(n)}
    for _ in range(n):
        a, b = rng.integers(0, n, 2)
        if a != b:
            edges.add((int(a), int(b)))
    return np.array(sorted({(min(a, b), max(a, b)) for a, b in edges}))


def test_sparse_equals_dense_subspace_on_a_connected_graph():
    e = ring_with_chords(400)
    dense = laplacian_eigenvectors(e, 400, 4)
    sparse = sparse_laplacian_eigenvectors(e, 400, 4, 1e-10, 0, 1e-6)
    assert np.abs(projector(dense) - projector(sparse)).max() < 1e-6
    assert np.allclose(np.abs(dense), np.abs(sparse), atol=1e-5)        # no ties here: equal up to sign


def test_small_graphs_take_the_exact_dense_path():
    e = ring_with_chords(50)
    assert np.array_equal(sparse_laplacian_eigenvectors(e, 50, 4, 1e-10, 200, 1e-6),
                          padded_laplacian_eigenvectors(e, 50, 4))
    tiny = np.array([[0, 1], [1, 2]])
    assert np.array_equal(sparse_laplacian_eigenvectors(tiny, 3, 4, 1e-10, 0, 1e-6),
                          padded_laplacian_eigenvectors(tiny, 3, 4))


@pytest.mark.parametrize("kind", ["disconnected", "isolated_nodes", "tied"])
def test_sparse_basis_is_valid_where_it_is_not_unique(kind):
    if kind == "disconnected":
        e = np.vstack([ring_with_chords(150, 1), ring_with_chords(150, 2) + 150])
        n = 300
    elif kind == "isolated_nodes":
        e = ring_with_chords(290, 3)
        n = 300                                                       # nodes 290 .. 299 have no edge
    else:
        n = 300                                                       # a plain cycle: every eigenvalue is doubled
        e = np.array([(i, i + 1) for i in range(n - 1)] + [(0, n - 1)])
    u = sparse_laplacian_eigenvectors(e, n, 4, 1e-10, 0, 1e-6)
    assert np.allclose(u.T @ u, np.eye(4), atol=1e-8)
    a = np.zeros((n, n))
    a[e[:, 0], e[:, 1]] = a[e[:, 1], e[:, 0]] = 1
    d = a.sum(1)
    s = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    lap = np.eye(n) - s[:, None] * a * s[None, :]
    dense_values = np.linalg.eigvalsh(lap)[1:5]
    rayleigh = np.diag(u.T @ lap @ u)
    assert np.allclose(np.sort(rayleigh), dense_values, atol=1e-7)     # the same eigenvalues as the dense path
    assert np.linalg.norm(lap @ u - u * rayleigh[None, :], axis=0).max() < 1e-6


def test_solver_failure_raises(monkeypatch):
    import scipy.sparse.linalg as sla

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("breakdown")
    monkeypatch.setattr(sla, "lobpcg", fail)
    with pytest.raises(EigensolverError):
        sparse_laplacian_eigenvectors(ring_with_chords(300), 300, 4, 1e-10, 0, 1e-6)


def test_residual_check_raises():
    with pytest.raises(EigensolverError):
        sparse_laplacian_eigenvectors(ring_with_chords(300), 300, 4, 1e-10, 0, 1e-30)
    with pytest.raises(EigensolverError):                              # too few iterations to converge
        sparse_laplacian_eigenvectors(ring_with_chords(300), 300, 4, 1e-10, 0, 1e-6, 4, 2)


def test_sparse_feature_mode_columns_and_encoder_output():
    """Same columns as laplacian_degree_centre; with sign-aligned eigenvectors (no ties) the encoder output is the
    same. A HepTh encoder is trained on the sparse features anyway; this only shows the pipeline is unchanged."""
    e = ring_with_chords(400, 5)
    old = node_features(e, 400, "laplacian_degree_centre", 4, centre=3)
    new = node_features(e, 400, "laplacian_degree_centre_sparse", 4, centre=3, **{**EIG, "dense_max_nodes": 0})
    assert old.shape == new.shape
    assert torch.equal(old[:, 4:], new[:, 4:])                         # degree + centre-distance columns
    signs = torch.sign((old[:, :4] * new[:, :4]).sum(0))
    aligned = new.clone()
    aligned[:, :4] *= signs
    assert torch.allclose(old, aligned, atol=1e-5)
    config = H.load_hepth_config(CONFIG)
    torch.manual_seed(0)
    model = build_autoencoder(old.shape[1], config).eval()
    adj = normalized_adjacency(400, e, "cpu", config.encoder.adjacency_norm)
    with torch.no_grad():
        assert torch.allclose(model.encode(old, adj), model.encode(aligned, adj), atol=1e-4)
    with pytest.raises(ValueError):
        node_features(e, 400, "laplacian_degree_centre_sparse", 4, centre=3)   # no hidden defaults


# --------------------------------------------------------------------------- communities


def ball_points(n, d=6, seed=0, duplicates=0):
    from hypstab.geometry import poincare as pb
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64) * 0.4
    if duplicates:
        x[-duplicates:] = x[0]                                        # identical points (as identical nodes)
    return pb.expmap0(x, 1.0)


@pytest.mark.parametrize("n,k,chunk,dups", [(200, 5, 7, 0), (200, 20, 64, 0), (57, 3, 1, 10), (40, 12, 13, 25)])
def test_chunked_kmeans_equals_unchunked(n, k, chunk, dups):
    from hypstab.models.kmeans import hyperbolic_kmeans
    x = ball_points(n, seed=n + k, duplicates=dups)
    full = hyperbolic_kmeans(x, k, 1.0, seed=3, max_iter=50)
    part = hyperbolic_kmeans(x, k, 1.0, seed=3, max_iter=50, chunk_size=chunk)
    assert torch.equal(full.labels, part.labels)
    assert torch.equal(full.centers, part.centers)
    assert full.iterations == part.iterations and full.converged == part.converged
    assert part.inertia == pytest.approx(full.inertia, rel=1e-12)


def test_unchunked_default_is_unchanged():
    """chunk_size=None must be the original code path: compare with a re-implementation of the old argmin."""
    from hypstab.models.kmeans import nearest_centre, pairwise_distance
    x = ball_points(100)
    centres = x[:4]
    assert torch.equal(nearest_centre(x, centres, 1.0), pairwise_distance(x, centres, 1.0).argmin(dim=1))
    with pytest.raises(ValueError):
        nearest_centre(x, centres, 1.0, chunk_size=0)


def test_community_count_rules():
    section = H.CommunitiesSection(("fixed", "per_size_capped"), 3, 20, 20, 1024, 100, 0)
    assert [H.community_count(n, "fixed", section) for n in (1, 2, 3, 500)] == [1, 2, 3, 3]
    assert [H.community_count(n, "per_size_capped", section) for n in (1, 29, 30, 50, 410, 7928)] == [1, 1, 2, 3, 20, 20]
    with pytest.raises(ValueError):
        H.community_count(0, "fixed", section)


def test_medium_band_is_the_same_in_every_series():
    """Many tied degree products at the band edges: the band must not depend on the series (second chat)."""
    rows = [(9504000 + i + 1, 9501000 + (i % 4) + 1) for i in range(40)]       # 40 targets, only 4 distinct products
    rows += [(9504000 + i + 1, 9501000 + ((i + 1) % 4) + 1) for i in range(40)]
    cit = H.build_citations(np.array(rows))
    w = H.build_window(cit, 1995 * 12 + 3, 1995 * 12 + 3)
    d = damage_section(series=5)
    bands = []
    for series in range(5):
        order, rec = H.damage_order(w, "medium_degree", d, 0, series)
        bands.append(set(np.flatnonzero(np.isin(np.arange(len(w.target_keys)), order)).tolist()))
        assert np.array_equal(rec["tie_key"], H.damage_order(w, "medium_degree", d, 0, 0)[1]["tie_key"])
    assert all(b == bands[0] for b in bands)
    orders = [tuple(H.damage_order(w, "medium_degree", d, 0, s)[0][:5]) for s in range(5)]
    assert len(set(orders)) > 1                                         # the draw itself still changes per series


def test_other_owners_hidden_citation_and_uncertain_pairs_are_neutral_candidates():
    """A hidden citation between two window papers belongs to its citing paper; for the OTHER paper it stays a
    candidate (built from the visible graph) but is NEUTRAL, never a negative. Same for an uncertain pair."""
    rows = [(9504001, 9501001), (9504002, 9501001), (9504001, 9504002),          # A cites B (B = 9504002)
            (9504002, 9501002), (9501001, 9501002), (9504001, 9501003), (9501003, 9501002),
            (9501003, 9504002)]                                                    # old paper cites B: uncertain
    cit = H.build_citations(np.array(rows))
    w = H.build_window(cit, 1995 * 12 + 3, 1995 * 12 + 3)
    n = len(cit.papers)
    a, b = idx(cit, 9504001), idx(cit, 9504002)
    ab = H.undirected_keys(np.array([a]), np.array([b]), n)
    removed = np.isin(w.target_keys, ab)
    assert w.target_owner[removed].tolist() == [a]
    adj = H.visible_adjacency(w, removed)
    ex_b = H.centre_example(w, removed, adj, b, 2)
    H.check_example(w, removed, ex_b)
    keys = H.undirected_keys(ex_b.nodes[ex_b.candidates[:, 0]], ex_b.nodes[ex_b.candidates[:, 1]], n)
    lab = dict(zip(keys.tolist(), ex_b.label.tolist()))
    assert lab[int(ab[0])] == -1                                        # candidate of B, neutral
    unc = H.undirected_keys(np.array([b]), np.array([idx(cit, 9501003)]), n)
    assert lab[int(unc[0])] == -1 and int(unc[0]) in w.uncertain_keys
    assert ex_b.m == 0 and (ex_b.label == 1).sum() == 0
    ex_a = H.centre_example(w, removed, adj, a, 2)
    H.check_example(w, removed, ex_a)
    assert ex_a.m == 1 and (ex_a.label == 1).sum() == 1


def test_dense_fallback_when_the_residual_is_too_large():
    from hypstab.collection import data as D
    e = ring_with_chords(300)
    before = dict(D.EIGENSOLVER_COUNTS)
    out = sparse_laplacian_eigenvectors(e, 300, 4, 1e-10, 0, 1e-30, 4, 5000, 0, dense_fallback_max_nodes=300)
    assert np.array_equal(out, padded_laplacian_eigenvectors(e, 300, 4))           # the exact dense features
    assert D.EIGENSOLVER_COUNTS["dense_fallback"] == before["dense_fallback"] + 1  # counted, not silent
    with pytest.raises(EigensolverError):                                            # above the bound: stop
        sparse_laplacian_eigenvectors(e, 300, 4, 1e-10, 0, 1e-30, 4, 5000, 0, dense_fallback_max_nodes=299)


def test_centre_common_neighbours_feature():
    from hypstab.collection.data import centre_common_neighbours
    # centre 0 - 1, 0 - 2; 1 - 3, 2 - 3, 1 - 4: node 3 shares {1, 2} with the centre, node 4 shares {1}
    e = np.array([[0, 1], [0, 2], [1, 3], [2, 3], [1, 4], [0, 1]])          # duplicate edge counts once
    col = centre_common_neighbours(e, 6, 0).ravel()
    assert np.allclose(col, np.log1p([0, 0, 0, 2, 1, 0]))                     # centre row 0; isolated node 5: 0
    feats = node_features(e, 6, "laplacian_degree_centre_cn_sparse", 2, centre=0, **EIG)
    base = node_features(e, 6, "laplacian_degree_centre_sparse", 2, centre=0, **EIG)
    assert torch.equal(feats[:, :-1], base) and torch.allclose(feats[:, -1], torch.tensor(col, dtype=torch.float32))


def test_common_neighbour_column_ignores_hidden_edges():
    """Built from the visible edges passed in: adding a hidden (not passed) edge cannot change it."""
    from hypstab.collection.data import centre_common_neighbours
    visible = np.array([[0, 1], [1, 2]])
    assert centre_common_neighbours(visible, 3, 0).ravel().tolist() == [0.0, 0.0, float(np.log1p(1))]
