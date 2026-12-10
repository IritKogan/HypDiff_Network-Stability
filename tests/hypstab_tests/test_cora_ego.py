"""Tests for hypstab/collection/cora_ego.py (Cora ego collection, stage 1). No network access needed."""

from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
import tomllib

import networkx as nx
import numpy as np
import pytest

from hypstab.collection import cora_ego
from hypstab.collection.cora_ego import (
    EgoGraph,
    EgoSection,
    EgoSplit,
    EgoSplitSection,
    SplitError,
    assert_no_leakage,
    build_graph,
    check_source,
    cora_ego_config_from_dict,
    cora_ego_config_to_toml,
    cora_ego_config_to_toml,
    ego_networks,
    keep_ego,
    leakage_audit,
    load_cora_ego_config,
    load_edges_npz,
    load_split,
    save_split,
    split_ego_networks,
    structure_summary,
)
from hypstab.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"
CONFIG = load_cora_ego_config(CONFIG_PATH)
EGO = EgoSection(radius=2, min_nodes=5, max_nodes=20, damage_fraction=0.3, exclude_complete_graphs=True)


def raw_config() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def toy_graph(seed: int = 0, n: int = 240) -> tuple[int, np.ndarray]:
    """3-regular random graph: every 2-hop ego network has at most 1 + 3 + 6 = 10 nodes."""
    g = nx.random_regular_graph(3, n, seed=seed)
    edges = np.array(sorted(tuple(sorted(e)) for e in g.edges), dtype=np.int64)
    return n, edges


# --------------------------------------------------------------------------- config


def test_config_file_loads_and_round_trips():
    assert CONFIG.ego.radius == 2 and CONFIG.ego.max_nodes == 20 and CONFIG.data.expected_edges == 5278
    again = cora_ego_config_from_dict(tomllib.loads(cora_ego_config_to_toml(CONFIG)))
    assert again == CONFIG


@pytest.mark.parametrize("section,key,value", [
    ("ego", "radius", 0), ("ego", "min_nodes", 1), ("ego", "max_nodes", 3), ("ego", "damage_fraction", 1.0),
    ("split", "test_graphs", 0), ("data", "dataset", "CiteSeer")])
def test_config_rejects_bad_values(section, key, value):
    raw = raw_config()
    raw[section][key] = value
    with pytest.raises(ConfigError):
        cora_ego_config_from_dict(raw)


def test_config_rejects_unknown_and_missing_keys():
    raw = raw_config()
    raw["ego"]["features"] = "text"
    with pytest.raises(ConfigError):
        cora_ego_config_from_dict(raw)
    raw = raw_config()
    del raw["split"]["seed"]
    with pytest.raises(ConfigError):
        cora_ego_config_from_dict(raw)


# --------------------------------------------------------------------------- ego networks


def test_keep_rules():
    assert keep_ego(5, 4, EGO)                      # floor(0.3 * 4) = 1
    assert not keep_ego(5, 3, EGO)                  # floor(0.9) = 0: no edge can be removed
    assert not keep_ego(4, 4, EGO) and not keep_ego(21, 30, EGO)
    assert not keep_ego(5, 10, EGO)                 # complete K5
    assert keep_ego(5, 10, replace(EGO, exclude_complete_graphs=False))


def test_ego_networks_by_hand():
    # path 0-1-2-3-4-5-6 plus a separate star 10-(11..14) with an extra edge 11-12
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6],
                      [10, 11], [10, 12], [10, 13], [10, 14], [11, 12]])
    g = build_graph(15, edges)
    egos = ego_networks(g, EGO)
    sets = {g_.centre: g_.nodes.tolist() for g_ in egos}
    # path: radius 2 gives 5 nodes / 4 edges only for centres 2, 3, 4; the star: every centre sees all 5 nodes
    # (5 edges) -> one graph, kept for the lowest centre (10)
    assert sets == {2: [0, 1, 2, 3, 4], 3: [1, 2, 3, 4, 5], 4: [2, 3, 4, 5, 6], 10: [10, 11, 12, 13, 14]}
    star = [e for e in egos if e.centre == 10][0]
    assert star.edges.tolist() == [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2]]
    assert star.cora_edges().tolist() == [[10, 11], [10, 12], [10, 13], [10, 14], [11, 12]]
    assert all(e.unchanged for e in egos)


def test_unchanged_flag_against_full_graph():
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    full = build_graph(8, edges)
    reduced = full.copy()
    reduced.remove_nodes_from([7])
    section = replace(EGO, min_nodes=3, damage_fraction=0.5)
    egos = {e.centre: e for e in ego_networks(reduced, section, full_graph=full)}
    assert egos[3].unchanged                         # {1..5} in both graphs
    assert not egos[5].unchanged                     # full {3..7}, reduced {3..6}


# --------------------------------------------------------------------------- split and leakage


def test_split_has_no_leakage_and_counts():
    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    assert len(split.test) == 6 and len(split.validation) == 4 and len(split.train) > 0
    audit = assert_no_leakage(split)
    assert all(v == 0 for v in audit.values())
    held = set(split.held_out_nodes.tolist())
    assert held == set(np.concatenate([g.nodes for g in split.test + split.validation]).tolist())
    # train graphs are ego networks of the graph WITHOUT the held-out nodes
    remaining = build_graph(n, edges)
    remaining.remove_nodes_from(held)
    assert all(cora_ego.ego_node_set(remaining, g.centre, 2) == frozenset(g.nodes.tolist()) for g in split.train)
    # every test / validation graph is a real ego network of the full graph
    full = build_graph(n, edges)
    assert all(cora_ego.ego_node_set(full, g.centre, 2) == frozenset(g.nodes.tolist())
               for g in split.test + split.validation)


def test_split_is_deterministic_and_seed_dependent():
    n, edges = toy_graph()
    a = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    b = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    c = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=4, test_graphs=6, validation_graphs=4))
    assert [g.centre for g in a.test] == [g.centre for g in b.test]
    assert [g.centre for g in a.train] == [g.centre for g in b.train]
    assert [g.centre for g in a.test] != [g.centre for g in c.test]


def test_audit_detects_shared_node_edge_and_pair():
    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    leaked = EgoSplit(test=split.test, validation=split.validation, train=split.train + [split.test[0]],
                      held_out_nodes=split.held_out_nodes)
    audit = leakage_audit(leaked)
    assert audit["train_test_shared_nodes"] == split.test[0].node_count
    assert audit["test_edges_in_train"] >= len(split.test[0].edges)
    assert audit["test_pairs_in_train"] >= split.test[0].node_count * (split.test[0].node_count - 1) // 2
    with pytest.raises(AssertionError):
        assert_no_leakage(leaked)


def test_audit_counts_a_shared_non_edge_pair():
    # a training graph holding two test nodes WITHOUT their test edge: an edge check alone would miss it
    test = EgoGraph(centre=0, nodes=np.array([0, 1, 2]), edges=np.array([[0, 1], [1, 2]]), unchanged=True)
    train = EgoGraph(centre=9, nodes=np.array([0, 2, 9]), edges=np.array([[1, 2]]), unchanged=False)
    val = EgoGraph(centre=5, nodes=np.array([5, 6]), edges=np.array([[0, 1]]), unchanged=True)
    audit = leakage_audit(EgoSplit(test=[test], validation=[val], train=[train],
                                   held_out_nodes=np.array([0, 1, 2, 5, 6])))
    assert audit["test_edges_in_train"] == 0
    assert audit["test_pairs_in_train"] == 1 and audit["train_test_shared_nodes"] == 2


def test_split_refuses_too_many_graphs():
    n, edges = toy_graph(n=40)
    with pytest.raises(SplitError):
        split_ego_networks(n, edges, EGO, EgoSplitSection(seed=0, test_graphs=1000, validation_graphs=1))
    with pytest.raises(SplitError):
        split_ego_networks(n, edges, EGO, EgoSplitSection(seed=0, test_graphs=30, validation_graphs=30))


# --------------------------------------------------------------------------- structure, saving, no text


def test_structure_summary_by_hand():
    tri_tail = EgoGraph(centre=0, nodes=np.arange(4), edges=np.array([[0, 1], [0, 2], [1, 2], [2, 3]]),
                        unchanged=True)
    s = structure_summary([tri_tail])
    assert s["graphs"] == 1 and s["nodes"]["mean"] == 4 and s["edges"]["mean"] == 4
    assert s["density"]["mean"] == pytest.approx(4 / 6)
    assert s["degree"]["mean"] == pytest.approx(2.0)                     # degrees 2, 2, 3, 1
    assert s["clustering"]["mean"] == pytest.approx((1 + 1 + 1 / 3 + 0) / 4)


def test_save_load_round_trip(tmp_path):
    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    save_split(tmp_path / "s.npz", split)
    again = load_split(tmp_path / "s.npz")
    for a, b in zip(split.test + split.validation + split.train, again.test + again.validation + again.train):
        assert a.centre == b.centre and a.unchanged == b.unchanged
        assert np.array_equal(a.nodes, b.nodes) and np.array_equal(a.edges, b.edges)
    assert np.array_equal(split.held_out_nodes, again.held_out_nodes)
    with np.load(tmp_path / "s.npz") as data:
        assert not any("feature" in key for key in data.files)


def test_no_text_features_are_read(monkeypatch):
    class NoFeatures:
        edges = np.array([[0, 1], [1, 2]])
        class_labels = np.array([0, 1, 2])

        @property
        def features(self):
            raise AssertionError("cora_ego must not read the text features")

        @property
        def node_count(self):
            raise AssertionError("node_count reads the feature matrix")

    import hypstab.data.graph as graph_module

    monkeypatch.setattr(graph_module, "load_planetoid", lambda *a, **k: NoFeatures())
    section = replace(CONFIG.data, expected_nodes=3, expected_edges=2)
    n, edges = cora_ego.load_cora_edges(section)
    assert n == 3 and edges.tolist() == [[0, 1], [1, 2]]
    assert "features" not in {f.name for f in fields(EgoGraph)}


def test_load_edges_npz_and_source_check(tmp_path):
    np.savez(tmp_path / "graph.npz", edges=np.array([[0, 1], [1, 2]]), class_labels=np.array([0, 0, 1]))
    section = replace(CONFIG.data, expected_nodes=3, expected_edges=2)
    n, edges = load_edges_npz(tmp_path / "graph.npz", section)
    assert n == 3 and len(edges) == 2
    with pytest.raises(ValueError):
        check_source(3, np.array([[1, 0]]), replace(section, expected_edges=1))   # source > target
    with pytest.raises(ValueError):
        check_source(4, edges, section)                                           # wrong node count


# --------------------------------------------------------------------------- overlap


def _g(centre, nodes, edges):
    return EgoGraph(centre=centre, nodes=np.array(nodes), edges=np.array(edges).reshape(-1, 2), unchanged=True)


def test_group_overlap_by_hand():
    a = _g(0, [0, 1, 2], [[0, 1], [1, 2]])          # Cora edges (0,1), (1,2)
    b = _g(2, [2, 3, 4], [[0, 1], [1, 2]])          # (2,3), (3,4): shares node 2 with a, no edge
    c = _g(9, [9, 10, 11], [[0, 1]])                # alone
    o = cora_ego.group_overlap([a, b, c])
    assert o["graphs_sharing_a_node_with_another"] == 2
    assert o["node_slots"] == 9 and o["distinct_nodes"] == 8
    assert o["edge_slots"] == 5 and o["distinct_edges"] == 5
    assert o["max_node_jaccard"] == pytest.approx(1 / 5)                  # |{2}| / |{0..4}|
    assert o["median_max_node_jaccard"] == pytest.approx(1 / 5)


def test_cross_overlap_by_hand():
    new = [_g(0, [0, 1, 2], [[0, 1], [1, 2]]), _g(7, [7, 8], [[0, 1]])]
    old = [_g(1, [0, 1, 2], [[0, 1], [1, 2]]), _g(5, [5, 8], [[0, 1]])]
    o = cora_ego.cross_overlap(new, old)
    assert o["identical_graphs"] == 1 and o["graphs_touching_earlier_nodes"] == 2
    assert o["shared_nodes"] == 4 and o["distinct_nodes"] == 5
    assert o["shared_edges"] == 2 and o["distinct_edges"] == 3


def test_script_never_measures_test_structure(tmp_path, monkeypatch):
    """structure.json is computed without the test graphs: structure_summary / compare_groups never get them."""
    import scripts.cora_ego_split as script

    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    test_ids = {id(g) for g in split.test}
    seen = []
    real_summary, real_compare = script.structure_summary, script.compare_groups
    monkeypatch.setattr(script, "structure_summary", lambda gs: seen.append(gs) or real_summary(gs))
    monkeypatch.setattr(script, "compare_groups", lambda a, b: seen.extend([a, b]) or real_compare(a, b))
    report = script.structure_report(split, seed=0)
    assert seen and all(id(g) not in test_ids for group in seen for g in group)
    assert "test" not in report["groups"] and report["test_counts_only"]["graphs"] == 6


# --------------------------------------------------------------------------- stage 2: encoder features / sweep


def test_centre_distance_one_hot_by_hand():
    from hypstab.collection.data import centre_distance_one_hot

    # centre 0 - 1 - 2 - 3 (distance 3), node 4 not connected
    onehot = centre_distance_one_hot(np.array([[0, 1], [1, 2], [2, 3]]), 5, centre=0)
    assert onehot.argmax(axis=1).tolist() == [0, 1, 2, 2, 2]
    assert onehot.sum(axis=1).tolist() == [1, 1, 1, 1, 1]
    # the centre has lost every edge: it is still column 0, everyone else the last column
    assert centre_distance_one_hot(np.zeros((0, 2)), 3, centre=1).argmax(axis=1).tolist() == [2, 0, 2]
    with pytest.raises(ValueError):
        centre_distance_one_hot(np.zeros((0, 2)), 3, centre=3)


def test_centre_features_layout_and_small_graph_padding():
    from hypstab.collection.data import node_features

    edges = np.array([[0, 1], [0, 2], [2, 3], [3, 4]])
    plain = node_features(edges, 5, "laplacian_degree", pe_dim=8).numpy()
    centre = node_features(edges, 5, "laplacian_degree_centre", pe_dim=8, centre=0).numpy()
    assert plain.shape == (5, 9) and centre.shape == (5, 12)
    assert np.array_equal(centre[:, :9], plain)               # same Laplacian + degree columns first
    assert np.all(plain[:, 4:8] == 0)                          # 5 nodes -> only 4 eigenvectors, rest zero
    assert centre[:, 9:].argmax(axis=1).tolist() == [0, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        node_features(edges, 5, "laplacian_degree_centre", pe_dim=2)


def test_to_collection_graphs_centre_is_local():
    g = EgoGraph(centre=17, nodes=np.array([3, 9, 17, 40, 41]), edges=np.array([[0, 2], [1, 2], [2, 3], [3, 4]]),
                 unchanged=True)
    (c,) = cora_ego.to_collection_graphs([g])
    assert c.centre == 2 and c.index == 0 and c.node_count == 5
    with pytest.raises(ValueError):
        cora_ego.to_collection_graphs([replace(g, centre=5)])


@pytest.mark.parametrize("section,key,value", [
    ("features", "mode", "laplacian_degree_tags"), ("features", "tag_count", 3),
    ("encoder", "edge_drop_mode", "fixed"), ("encoder_validation", "report_fractions", [0.3]),
    ("encoder_sweep", "feature_modes", ["identity"])])
def test_stage2_config_rejects(section, key, value):
    raw = raw_config()
    raw[section][key] = value
    with pytest.raises(ConfigError):
        cora_ego_config_from_dict(raw)


def _tiny_config(**encoder):
    from dataclasses import replace as rep

    return rep(CONFIG, encoder=rep(CONFIG.encoder, max_epochs=3, dim=16, **encoder),
               features=rep(CONFIG.features, mode="laplacian_degree_centre", pe_dim=2))


def test_validation_pairs_do_not_depend_on_the_encoder_seed():
    import torch

    from hypstab.collection.encoder import train_collection_encoder

    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    train, val = cora_ego.to_collection_graphs(split.train[:20]), cora_ego.to_collection_graphs(split.validation)
    pairs = []
    for seed in (1, 2):
        res = train_collection_encoder(train, val, _tiny_config(seed=seed), torch.device("cpu"), audit=True,
                                       task_seed=99)
        pairs.append(res.audit["validation_hidden_pairs"])
    assert np.array_equal(pairs[0], pairs[1])
    # the features of a validation graph come from its VISIBLE edges: no hidden pair is in the adjacency
    adjacency_pairs = {tuple(sorted(p)) for p in res.audit["validation_adjacency_pairs"].tolist()}
    assert not adjacency_pairs & {tuple(sorted(p)) for p in pairs[0].tolist()}


def test_sweep_smoke_on_a_toy_split(tmp_path):
    import scripts.cora_ego_encoder_sweep as sweep

    n, edges = toy_graph(n=1000)
    split = split_ego_networks(n, edges, CONFIG.ego, CONFIG.split)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    save_split(split_dir / "ego_split.npz", split)
    (split_dir / "config.toml").write_text(cora_ego_config_to_toml(CONFIG), encoding="utf-8")
    result = sweep.main(["--split", str(split_dir / "ego_split.npz"), "--run-dir", str(tmp_path / "run"),
                         "--smoke", "--log-every", "0", "--set", "encoder.dim=16"])
    rows = list((tmp_path / "run" / "variants").iterdir())
    assert len(rows) == 3                                       # 2 modes x pe 2, + 1 replicate of the finalist
    assert set(result["references"]) == {"0.3", "0.1"}
    assert set(result["references"]["0.3"]) == {"common_neighbours", "adamic_adar", "spectral", "centre",
                                              "centre_disconnected", "degree_sum"}
    boot = result["bootstrap"]["0.3"]
    assert {"lap_pe2_r0", "lap_centre_pe2_r0", "centre", "spectral"} <= set(boot["auc"])
    assert "lap_centre_pe2_r0 - centre" in boot["difference"] and boot["graphs"] == 10           # --smoke keeps 10 validation graphs
    for variant in result["variants"]:
        assert set(variant) >= {"auc_0.3", "auc_0.1"}
    check = json.loads((tmp_path / "run" / "split_check.json").read_text())
    assert check["test_graphs_not_used"] == len(split.test) and all(v == 0 for v in check["leakage_audit"].values())
    # resume: nothing is trained again
    again = sweep.main(["--split", str(split_dir / "ego_split.npz"), "--run-dir", str(tmp_path / "run"),
                        "--smoke", "--log-every", "0", "--set", "encoder.dim=16"])
    assert again["best_by_mean_primary"] == result["best_by_mean_primary"]


def test_sweep_refuses_a_split_with_other_settings(tmp_path):
    import scripts.cora_ego_encoder_sweep as sweep

    n, edges = toy_graph(n=1000)
    split = split_ego_networks(n, edges, CONFIG.ego, CONFIG.split)
    save_split(tmp_path / "ego_split.npz", split)
    other = replace(CONFIG, split=replace(CONFIG.split, seed=1))
    (tmp_path / "config.toml").write_text(cora_ego_config_to_toml(other), encoding="utf-8")
    with pytest.raises(SystemExit):
        sweep.load_checked_split(tmp_path / "ego_split.npz", CONFIG)


def test_centre_reference_and_tie_rule_by_hand():
    # star around centre 0 (0-1, 0-2, 0-3) + 3-4; hide everything that the task hides; check the centre score
    g = cora_ego.EgoCollectionGraph(index=0, node_count=5, edges=np.array([[0, 1], [0, 2], [0, 3], [3, 4]]),
                                    centre=0)
    ref = cora_ego.reference_pair_scores([g], 0.5, task_seed=7)
    from hypstab.collection.encoder import validation_task

    _, hidden, negatives = validation_task(g, 0.5, 7)
    pos, neg = ref["centre"][0]
    assert pos.tolist() == [1.0 if 0 in p else 0.0 for p in hidden.tolist()]
    assert neg.tolist() == [1.0 if 0 in p else 0.0 for p in negatives.tolist()]
    # ties count one half: P(pos > neg) + 0.5 P(tie)
    expected = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert cora_ego.pooled_auc(ref["centre"]) == pytest.approx(expected)


def test_reference_scores_match_the_proteins_references():
    from hypstab.collection.proteins import proteins_reference_aucs

    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    graphs = cora_ego.to_collection_graphs(split.train[:30])
    ours = cora_ego.reference_pair_scores(graphs, 0.3, task_seed=5)
    theirs = proteins_reference_aucs(graphs, 0.3, 5)
    for name in ("common_neighbours", "adamic_adar", "spectral"):
        assert cora_ego.pooled_auc(ours[name]) == pytest.approx(theirs[name])


def test_bootstrap_by_hand_and_paired():
    perfect = [(np.array([1.0]), np.array([0.0])), (np.array([1.0]), np.array([0.0]))]
    chance = [(np.array([0.5]), np.array([0.5])), (np.array([0.5]), np.array([0.5]))]
    out = cora_ego.bootstrap_aucs({"a": perfect, "b": chance}, ("b",), samples=200, seed=0)
    assert out["auc"]["a"] == {"value": 1.0, "ci95": [1.0, 1.0]}
    assert out["auc"]["b"]["value"] == 0.5
    assert out["difference"]["a - b"] == {"value": 0.5, "ci95": [0.5, 0.5]}
    assert "b - b" not in out["difference"]
    assert out["within_graph_auc"]["a"]["value"] == 1.0 and out["within_graph_difference"]["a - b"]["value"] == 0.5


def test_pair_scores_round_trip(tmp_path):
    scores = {0.3: [(np.array([1.0, 2.0]), np.array([0.5])), (np.array([3.0]), np.array([0.1, 0.2]))],
              0.1: [(np.array([4.0]), np.array([0.0])), (np.array([5.0]), np.array([1.0]))]}
    cora_ego.save_pair_scores(tmp_path / "s.npz", scores)
    again = cora_ego.load_pair_scores(tmp_path / "s.npz", [0.3, 0.1])
    for f in scores:
        for (a, b), (c, d) in zip(scores[f], again[f]):
            assert np.array_equal(a, c) and np.array_equal(b, d)


def test_centre_disconnected_reference_by_hand():
    from hypstab.collection.encoder import validation_task

    # centre 0; 0-1, 1-2, 0-3, 3-4 ; with half of the edges hidden some nodes lose their path to 0
    g = cora_ego.EgoCollectionGraph(index=3, node_count=5, edges=np.array([[0, 1], [0, 3], [1, 2], [3, 4]]), centre=0)
    visible, hidden, negatives = validation_task(g, 0.5, 11)
    reach = {0}
    changed = True
    while changed:
        changed = False
        for u, v in visible.tolist():
            if (u in reach) != (v in reach):
                reach |= {u, v}
                changed = True
    expect = lambda pairs: [1.0 if (0 in p and (p[0] + p[1]) not in reach) else 0.0 for p in pairs.tolist()]
    pos, neg = cora_ego.reference_pair_scores([g], 0.5, task_seed=11)["centre_disconnected"][0]
    assert pos.tolist() == expect(hidden) and neg.tolist() == expect(negatives)
    assert len(reach) < 5                                   # this task does cut a node off (the case is exercised)


def test_degree_sum_reference_and_within_graph_auc_by_hand():
    from hypstab.collection.encoder import validation_task
    from hypstab.metrics import roc_auc

    g = cora_ego.EgoCollectionGraph(index=1, node_count=6, edges=np.array([[0, 1], [0, 2], [0, 3], [3, 4], [4, 5]]),
                                    centre=0)
    visible, hidden, negatives = validation_task(g, 0.4, 2)
    degree = np.bincount(visible.ravel(), minlength=6)
    pos, neg = cora_ego.reference_pair_scores([g], 0.4, task_seed=2)["degree_sum"][0]
    assert pos.tolist() == [degree[a] + degree[b] for a, b in hidden.tolist()]
    assert neg.tolist() == [degree[a] + degree[b] for a, b in negatives.tolist()]
    two = [(np.array([1.0, 2.0]), np.array([0.0])), (np.array([0.0]), np.array([1.0, 2.0]))]
    assert cora_ego.within_graph_auc(two) == pytest.approx((1.0 + 0.0) / 2)
    assert cora_ego.pooled_auc(two) == pytest.approx(roc_auc(np.array([1.0, 2.0, 0.0]), np.array([0.0, 1.0, 2.0])))


# --------------------------------------------------------------------------- k check (diagnostic)


def test_community_count_rounds_halves_up_not_python_round():
    from hypstab.collection.diffusion import community_count

    assert community_count(15, "per_size", 10) == 2          # 1.5 -> 2 (Python round(1.5) = 2 too)
    assert community_count(25, "per_size", 10) == 3          # 2.5 -> 3 (Python round(2.5) = 2: banker's rounding)
    assert community_count(12, "per_size", 5) == 2           # 2.4 -> 2
    assert community_count(4, "per_size", 10) == 1           # 0.4 -> 0 -> at least 1
    assert community_count(2, "fixed", 3) == 2 and community_count(9, "fixed", 3) == 3
    assert cora_ego.k_candidates(CONFIG.community) == [("s5", "per_size", 5), ("s10", "per_size", 10),
                                                       ("k3fixed", "fixed", 3)]


def test_expected_return_by_hand():
    # scores 3, 2, 2, 2, 1 ; removed = first and one of the tied 2s ; m = 2
    scores = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
    removed = np.array([True, True, False, False, False])
    # the 3 is taken (1 hit); one slot left among three tied 2s holding one removed edge -> 1/3
    assert cora_ego.expected_return(scores, removed, 2) == pytest.approx(1 + 1 / 3)
    # the order of the tied candidates does not matter
    assert cora_ego.expected_return(scores[[0, 3, 2, 1, 4]], removed[[0, 3, 2, 1, 4]], 2) == pytest.approx(1 + 1 / 3)
    assert cora_ego.expected_return(np.zeros(4), np.array([1, 0, 0, 0], bool), 2) == pytest.approx(0.5)  # random
    assert cora_ego.expected_return(scores, removed, 0) == 0.0


def test_damage_and_community_diagnostics_by_hand():
    import torch

    from hypstab.collection.diffusion import graph_latent

    d = cora_ego.damage_diagnostics(np.array([[0, 1], [1, 2]]), 5)
    assert d == {"components": 3, "isolated_nodes": 2, "largest_component": 3}
    # 4 points, two identical pairs -> 2 distinct points; k = 3 must leave a community empty or degenerate
    emb = torch.tensor([[0.1, 0.0], [0.1, 0.0], [-0.2, 0.1], [-0.2, 0.1]], dtype=torch.float64)
    latent = graph_latent(emb, 0, 3, CONFIG)
    diag = cora_ego.community_diagnostics(emb, latent, 3)
    assert diag["distinct_points"] == 2 and diag["k_above_distinct_points"] == 1
    assert diag["used_communities"] <= 3 and diag["empty_communities"] == 3 - diag["used_communities"]


def test_rule_scores_match_reference_pair_scores():
    from hypstab.collection.encoder import validation_task

    n, edges = toy_graph()
    split = split_ego_networks(n, edges, EGO, EgoSplitSection(seed=3, test_graphs=6, validation_graphs=4))
    graphs = cora_ego.to_collection_graphs(split.train[:10])
    ref = cora_ego.reference_pair_scores(graphs, 0.3, task_seed=8)
    for i, g in enumerate(graphs):
        visible, hidden, _ = validation_task(g, 0.3, 8)
        rules = cora_ego.rule_scores(visible, g.node_count, g.centre, hidden)
        for name in cora_ego.RULE_NAMES:
            assert np.array_equal(rules[name], ref[name][i][0])


def test_k_check_script_on_a_toy_split(tmp_path):
    import torch
    import scripts.cora_ego_k_check as kcheck
    from dataclasses import replace as rep

    n, edges = toy_graph(n=1000)
    split = split_ego_networks(n, edges, CONFIG.ego, CONFIG.split)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    save_split(split_dir / "ego_split.npz", split)
    small = rep(CONFIG, encoder=rep(CONFIG.encoder, dim=16))
    (split_dir / "config.toml").write_text(cora_ego_config_to_toml(small), encoding="utf-8")
    from hypstab.training.autoencoder import build_autoencoder

    torch.manual_seed(0)
    torch.save(build_autoencoder(8, small).state_dict(), tmp_path / "encoder.pt")
    summary = kcheck.main(["--split", str(split_dir / "ego_split.npz"), "--encoder", str(tmp_path / "encoder.pt"),
                           "--run-dir", str(tmp_path / "run"), "--set", "encoder.dim=16",
                           "--set", "k_check.series=2", "--set", "k_check.bootstrap_samples=100"])
    assert summary["damaged_graphs"] == 2 * len(split.validation)
    methods = set(summary["bootstrap"]["mean"])
    assert {"no_diffusion", "clamp_s5", "clamp_s10", "clamp_k3fixed", "degree_sum", "random"} <= methods
    assert summary["bootstrap"]["mean"]["random"]["within_auc"]["value"] == 0.5
    assert set(summary["community_diagnostics"]) == {"s5", "s10", "k3fixed"}
    check = json.loads((tmp_path / "run" / "split_check.json").read_text())
    assert check["test_graphs_not_used"] == len(split.test)


# --------------------------------------------------------------------------- denoiser training (pilot)


def _toy_latents(count=24, seed=0):
    """Latents of toy ego networks of different sizes (5-10 nodes), from random points."""
    import torch

    from hypstab.collection.diffusion import graph_latent

    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        n = int(rng.integers(5, 11))
        emb = torch.as_tensor(rng.normal(0, 0.1, size=(n, 6)), dtype=torch.float32)
        out.append(graph_latent(emb, i, max(1, int(np.floor(n / 5 + 0.5))), CONFIG))
    return out


def _small_config(epochs=12, **training):
    from dataclasses import replace as rep

    return rep(CONFIG, denoiser=rep(CONFIG.denoiser, epochs=epochs, widths=(16, 16)),
               denoiser_training=rep(CONFIG.denoiser_training, **{"eval_every": 3, "patience": 6,
                                                                  "checkpoint_every": 4, **training}))


def test_holdout_positions():
    from hypstab.collection.cora_ego_denoiser import holdout_positions

    fit, held = holdout_positions(100, 0.1, 5)
    assert len(held) == 10 and len(fit) == 90 and not set(fit) & set(held)
    assert sorted(set(fit) | set(held)) == list(range(100))
    again = holdout_positions(100, 0.1, 5)
    assert np.array_equal(fit, again[0]) and np.array_equal(held, again[1])


def test_training_copy_equals_train_generative_denoiser():
    import torch

    from hypstab.collection.cora_ego_denoiser import train_with_holdout
    from hypstab.collection.diffusion import train_generative_denoiser

    lat = _toy_latents()
    cfg = _small_config()
    ours = train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                              size_buckets=4, stop=False)
    theirs = train_generative_denoiser(lat[:20], [np.zeros((0, 2))] * 20, "mlp", cfg, torch.device("cpu"),
                                       community_tag=5, size_buckets=4)
    assert np.allclose(ours["history"]["train_loss"], theirs.history["train_loss"], rtol=0, atol=1e-7)
    for a, b in zip(ours["last_model"].state_dict().values(), theirs.model.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-7)


def test_training_keeps_the_best_holdout_epoch_and_stops():
    import torch

    from hypstab.collection.cora_ego_denoiser import fixed_draws, holdout_loss, train_with_holdout

    lat = _toy_latents()
    cfg = _small_config(epochs=60, patience=6)
    out = train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                             size_buckets=4)
    h = out["history"]
    values = dict((e, v) for e, v in h["holdout_loss"])
    assert h["best_epoch"] == min(values, key=values.get) and h["best_holdout_loss"] == min(values.values())
    if h["stopped"] == "patience":
        assert h["epochs_run"] - 1 - h["best_epoch"] >= 6
    # the kept model reproduces the best hold-out loss (fixed draws)
    draws = fixed_draws(lat[20:], cfg.denoiser_training.holdout_draws, cfg.denoiser_training.seed, cfg, 4,
                        torch.device("cpu"))
    assert holdout_loss(out["model"], draws, cfg) == pytest.approx(h["best_holdout_loss"], rel=1e-6)


def test_training_resume_continues_exactly(tmp_path):
    import torch

    from hypstab.collection.cora_ego_denoiser import train_with_holdout

    lat = _toy_latents()
    cfg = _small_config(epochs=20, patience=100)
    straight = train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"),
                                  tag=5, size_buckets=4)
    ck = tmp_path / "m.ckpt"
    assert train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                              size_buckets=4, checkpoint=ck, interrupt_after=9) is None
    resumed = train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                                 size_buckets=4, checkpoint=ck)
    assert resumed["history"]["train_loss"] == straight["history"]["train_loss"]
    assert resumed["history"]["holdout_loss"] == straight["history"]["holdout_loss"]
    for a, b in zip(resumed["model"].state_dict().values(), straight["model"].state_dict().values()):
        assert torch.equal(a, b)


def test_denoiser_script_smoke_on_a_toy_split(tmp_path):
    import torch
    import scripts.cora_ego_denoisers as den
    from dataclasses import replace as rep
    from hypstab.training.autoencoder import build_autoencoder

    n, edges = toy_graph(n=1000)
    split = split_ego_networks(n, edges, CONFIG.ego, CONFIG.split)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    save_split(split_dir / "ego_split.npz", split)
    small = rep(CONFIG, encoder=rep(CONFIG.encoder, dim=16))
    (split_dir / "config.toml").write_text(cora_ego_config_to_toml(small), encoding="utf-8")
    torch.manual_seed(0)
    torch.save(build_autoencoder(8, small).state_dict(), tmp_path / "encoder.pt")
    common = ["--split", str(split_dir / "ego_split.npz"), "--encoder", str(tmp_path / "encoder.pt"),
              "--run-dir", str(tmp_path / "run"), "--set", "encoder.dim=16", "--smoke", "--log-every", "0"]
    summary = den.main(common)
    assert list(summary) == ["mlp_L0_s5"]
    assert (tmp_path / "run" / "denoisers" / "mlp_L0_s5.pt").exists()
    assert (tmp_path / "run" / "checkpoints" / "mlp_L0_s5.ckpt").exists()
    holdout = json.loads((tmp_path / "run" / "holdout.json").read_text())
    assert len(holdout["holdout"]) == 4 and not set(holdout["fit"]) & set(holdout["holdout"])   # 10% of 40
    again = den.main(common)                                     # resume: nothing is trained again
    assert again == summary


def test_resume_loads_the_checkpoint_on_the_cpu(tmp_path, monkeypatch):
    """Regression (GTX 1660 Ti, 2026-12-10): loading with map_location=cuda moved the random-generator states to
    the GPU and set_state refused them. The checkpoint must be loaded with map_location='cpu'."""
    import torch

    import hypstab.collection.cora_ego_denoiser as mod

    lat = _toy_latents()
    cfg = _small_config(epochs=8, patience=100)
    ck = tmp_path / "m.ckpt"
    mod.train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                           size_buckets=4, checkpoint=ck, interrupt_after=3)
    seen = []
    real_load = torch.load
    monkeypatch.setattr(mod.torch, "load", lambda *a, **k: seen.append(k.get("map_location")) or real_load(*a, **k))
    mod.train_with_holdout(lat[:20], lat[20:], "mlp", cfg, cfg.denoiser_training, torch.device("cpu"), tag=5,
                           size_buckets=4, checkpoint=ck)
    assert seen == ["cpu"]
    saved = real_load(ck, map_location="cpu", weights_only=False)
    assert saved["noise"].dtype == torch.uint8 and saved["torch_rng"].dtype == torch.uint8


# --------------------------------------------------------------------------- selection stage


def test_top_m_breaks_ties_by_the_random_rank_not_the_key():
    from hypstab.collection.cora_ego_select import tie_orders, top_m

    keys = np.array([3, 7, 11, 20])
    scores = np.zeros((200, 4))                      # all tied -> every repair is a random 2-subset
    ties = tie_orders(1, 0, 0, 200, 4)
    added = top_m(scores, keys, 2, ties)
    assert {tuple(sorted(r)) for r in added.tolist()} == {(3, 7), (3, 11), (3, 20), (7, 11), (7, 20), (11, 20)}
    first = np.mean(np.isin(added, [3]).any(axis=1))
    assert 0.35 < first < 0.65                        # ~1/2, not always (key order would give 1.0)
    # the same seed -> the same tie order for every method
    assert np.array_equal(ties, tie_orders(1, 0, 0, 200, 4))
    # a strict score order is never changed by the ties
    assert top_m(np.array([[0.1, 0.9, 0.5, 0.2]]), keys, 2, ties[:1]).tolist() == [[7, 11]]


def test_stochastic_and_deterministic_measures_by_hand():
    from hypstab.collection.cora_ego_select import deterministic_measures, possible_repairs, stochastic_measures

    keys = np.array([1, 2, 3, 4])
    is_removed = np.array([True, False, False, False])
    added = np.array([[1], [1], [2], [1]])            # m = 1, K = 4
    s = stochastic_measures(added, keys, is_removed, cap=100)
    # counts 3, 1, 0, 0 -> removed (3) above every non-edge
    assert s["within_auc"] == 1.0 and s["return_rate"] == 0.75 and s["distinct"] == 2 and s["possible"] == 4
    assert s["diversity"] == pytest.approx(3 / 6)     # 6 pairs of repairs, 3 identical
    d = deterministic_measures(np.array([0.9, 0.9, 0.1, 0.0]), is_removed)
    assert d["within_auc"] == pytest.approx((0.5 + 1 + 1) / 3) and d["return_rate"] == pytest.approx(0.5)
    assert possible_repairs(30, 5, 1000) is None and possible_repairs(10, 2, 1000) == 45


def test_choose_setting_and_match_temperature():
    from hypstab.collection.cora_ego_select import choose_setting, match_temperature

    means = {"diffusion_a": {"within_auc": 0.70, "excess_similarity": 0.7},
             "diffusion_b": {"within_auc": 0.65, "excess_similarity": 0.5},
             "diffusion_c": {"within_auc": 0.60, "excess_similarity": 0.2},
             "guidance_only_b": {"within_auc": 0.99, "excess_similarity": 0.1},   # twins are not eligible
             "no_diffusion": {"within_auc": 0.99}}
    c = choose_setting(means, 0.6)
    assert c["chosen"] == "diffusion_b" and c["failed_threshold"] == ["diffusion_a"]
    m = match_temperature({0.01: 0.9, 0.1: 0.55, 1.0: 0.1}, target=0.5)
    assert m["temperature"] == 0.1 and m["neighbours"] == [0.01, 1.0]


def test_bootstrap_graphs_keeps_series_together_and_pairs():
    from hypstab.collection.cora_ego_select import bootstrap_graphs

    values = {"a": {0: [1.0, 1.0], 1: [0.0, 0.0]}, "b": {0: [0.5, 0.5], 1: [0.0, float("nan")]}}
    out = bootstrap_graphs(values, [("a", "b")], samples=200, seed=0)
    assert out["mean"]["a"]["value"] == 0.5 and out["mean"]["b"]["value"] == 0.25
    assert out["difference"]["a - b"]["value"] == 0.25 and out["dropped"]["b"] == 1
    lo, hi = out["difference"]["a - b"]["ci95"]
    assert 0.0 <= lo <= hi <= 0.5


def test_select_script_smoke_on_a_toy_split(tmp_path):
    import torch
    import scripts.cora_ego_select as select
    from dataclasses import replace as rep
    from hypstab.collection.diffusion import build_denoiser
    from hypstab.training.autoencoder import build_autoencoder

    n, edges = toy_graph(n=1000)
    split = split_ego_networks(n, edges, CONFIG.ego, CONFIG.split)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    save_split(split_dir / "ego_split.npz", split)
    small = rep(CONFIG, encoder=rep(CONFIG.encoder, dim=16))
    (split_dir / "config.toml").write_text(cora_ego_config_to_toml(small), encoding="utf-8")
    torch.manual_seed(0)
    torch.save(build_autoencoder(8, small).state_dict(), tmp_path / "encoder.pt")
    (tmp_path / "den" / "denoisers").mkdir(parents=True)
    torch.save(build_denoiser("mlp", 16, small, 0).state_dict(), tmp_path / "den" / "denoisers" / "mlp_L0_s5.pt")
    common = ["--split", str(split_dir / "ego_split.npz"), "--encoder", str(tmp_path / "encoder.pt"),
              "--denoisers", str(tmp_path / "den"), "--set", "encoder.dim=16", "--smoke"]
    search = select.main(["--stage", "search", "--run-dir", str(tmp_path / "search")] + common)
    names = set(search["means"])
    assert {"diffusion_mlp_L0_s5_t100_g0_clip0", "guidance_only_s5_t100_g0_clip1", "random", "degree_sum",
            "no_diffusion", "clamp_s5"} <= names
    for row in json.loads((tmp_path / "search" / "methods" / "random.json").read_text())["rows"]:
        assert row["return_rate"] <= 1 and row["distinct"] >= 1
    if search["choice"]["chosen"] is not None:
        assert "gumbel" in search["choice"]
        confirm = select.main(["--stage", "confirm", "--run-dir", str(tmp_path / "confirm"),
                               "--search-dir", str(tmp_path / "search")] + common)
        assert confirm["series"] == [1] and search["choice"]["chosen"] in confirm["means"]
        assert confirm["bootstrap"]["return_rate"]["graphs"] == 4
    again = select.main(["--stage", "search", "--run-dir", str(tmp_path / "search")] + common)   # resume
    assert again["choice"] == search["choice"]
    # the repairs themselves are saved and rebuild the measures
    rep_ = np.load(tmp_path / "search" / "repairs" / "random.npz")
    dam_ = np.load(tmp_path / "search" / "damages.npz")
    rows = json.loads((tmp_path / "search" / "methods" / "random.json").read_text())["rows"]
    for row in rows:
        added = rep_[f"g{row['graph']}_s{row['series']}"]
        removed = dam_[f"g{row['graph']}_s{row['series']}_removed"]
        assert added.shape == (10, row["m"]) and len(removed) == row["m"]
        assert not np.isin(added, dam_[f"g{row['graph']}_s{row['series']}_visible"]).any()
        assert np.isin(added, removed).mean() == pytest.approx(row["return_rate"])
    assert np.load(tmp_path / "search" / "repairs" / "degree_sum.npz")[f"g{rows[0]['graph']}_s0"].shape[0] == 1
    # other model files in the same run dir are refused
    torch.manual_seed(1)
    torch.save(build_denoiser("mlp", 16, small, 0).state_dict(), tmp_path / "den" / "denoisers" / "mlp_L0_s5.pt")
    with pytest.raises(SystemExit, match="DIFFERENT input files"):
        select.main(["--stage", "search", "--run-dir", str(tmp_path / "search")] + common)
