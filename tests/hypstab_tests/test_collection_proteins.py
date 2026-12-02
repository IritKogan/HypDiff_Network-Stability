"""Tests for hypstab/collection/proteins.py (Decision 16, module 1). No network access needed."""

from __future__ import annotations

import io
from pathlib import Path
import tomllib
import zipfile

import numpy as np
import pytest

from hypstab.collection.data import split_graphs
from hypstab.collection.proteins import (
    DatasetError,
    ProteinGraph,
    filter_by_size,
    filter_graphs,
    is_complete,
    random_repair_reference,
    graph_structure,
    load_proteins_config,
    load_saved_proteins,
    parse_gin_text,
    prepare_proteins,
    proteins_config_from_dict,
    proteins_config_to_toml,
    proteins_summary,
    read_archive_member,
    save_proteins,
    sha256_of,
)
from hypstab.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"
CONFIG = load_proteins_config(CONFIG_PATH)

# Three graphs: a triangle + pendant (4 nodes), a path of 3 with an isolated node (two components), and a
# 5-node graph. Node tags in 0..2, graph labels 0 / 1.
TOY = """3
4 0
0 2 1 2
1 3 0 2 3
2 2 0 1
0 1 1
4 1
1 1 1
1 2 0 2
2 1 1
0 0
5 0
0 2 1 4
0 2 0 2
1 2 1 3
1 2 2 4
2 2 3 0
"""


def _raw_config() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def _zip(text: str, member: str = "dataset/PROTEINS/PROTEINS.txt") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr(member, text)
    return buffer.getvalue()


def test_parse_toy_edges_tags_labels():
    graphs = parse_gin_text(TOY)
    assert [g.node_count for g in graphs] == [4, 4, 5]
    assert [g.graph_label for g in graphs] == [0, 1, 0]
    assert graphs[0].edges.tolist() == [[0, 1], [0, 2], [1, 2], [1, 3]]
    assert graphs[1].edges.tolist() == [[0, 1], [1, 2]]
    assert graphs[2].edges.tolist() == [[0, 1], [0, 4], [1, 2], [2, 3], [3, 4]]
    assert graphs[0].node_tags.tolist() == [0, 1, 2, 0]
    for g in graphs:
        assert g.edges.dtype == np.int64 and (g.edges[:, 0] < g.edges[:, 1]).all()
        assert g.node_tags.shape == (g.node_count,)
    assert [g.index for g in graphs] == [0, 1, 2]


@pytest.mark.parametrize("bad, message", [
    ("1\n2 0\n0 1 1\n0 0\n", "not symmetric"),
    ("1\n2 0\n0 1 0\n0 0\n", "self-loop"),
    ("1\n2 0\n0 2 1 1\n0 1 0\n", "repeated"),
    ("1\n2 0\n0 1 5\n0 0\n", "outside"),
    ("1\n2 0\n0 2 1\n0 1 0\n", "expected 2 neighbours"),
    ("1\n1 0\n0 0\n0 0\n", "unread"),
])
def test_parse_rejects_malformed(bad, message):
    with pytest.raises(DatasetError, match=message):
        parse_gin_text(bad)


def test_filter_is_strictly_below_the_limit():
    graphs = parse_gin_text(TOY)
    kept, excluded = filter_by_size(graphs, 5)          # keeps 4-node graphs, drops the 5-node one
    assert [g.index for g in kept] == [0, 1] and excluded == [2]
    kept, excluded = filter_by_size(graphs, 6)
    assert len(kept) == 3 and excluded == []


def test_archive_hash_is_checked():
    archive = _zip(TOY)
    assert parse_gin_text(read_archive_member(archive, "dataset/PROTEINS/PROTEINS.txt", sha256_of(archive)))
    with pytest.raises(DatasetError, match="SHA-256"):
        read_archive_member(archive, "dataset/PROTEINS/PROTEINS.txt", "0" * 64)


def test_structure_counts_components_and_isolated_nodes():
    graphs = parse_gin_text(TOY)
    assert graph_structure(graphs[0]) == (1, 0)
    assert graph_structure(graphs[1]) == (2, 1)


def test_save_load_round_trip(tmp_path):
    graphs = parse_gin_text(TOY)
    kept, excluded = filter_by_size(graphs, 5)
    split = split_graphs(2, split_graphs_section(1, 1))
    save_proteins(tmp_path / "p.npz", kept, excluded, split)
    loaded, excluded_loaded, split_loaded = load_saved_proteins(tmp_path / "p.npz")
    assert excluded_loaded == excluded
    for a, b in zip(kept, loaded):
        assert (a.index, a.node_count, a.graph_label) == (b.index, b.node_count, b.graph_label)
        assert np.array_equal(a.edges, b.edges) and np.array_equal(a.node_tags, b.node_tags)
    for name in ("train", "validation", "test"):
        assert np.array_equal(getattr(split, name), getattr(split_loaded, name))


def split_graphs_section(train: int, validation: int, test: int = 0):
    """GraphSplitSection without validate() (test needs a 0-size part for 2 graphs)."""
    from hypstab.collection.config import GraphSplitSection

    return GraphSplitSection(seed=1, train_graphs=train, validation_graphs=validation, test_graphs=test)


def test_summary_counts_on_toy():
    graphs = parse_gin_text(TOY)
    kept, _ = filter_by_size(graphs, 6)
    split = split_graphs(3, split_graphs_section(1, 1, 1))
    summary = proteins_summary(graphs, kept, split)
    assert summary["unfiltered"]["graphs"] == 3 and summary["excluded_by_size"]["graphs"] == 0
    assert summary["kept"]["disconnected_graphs"] == 1
    assert summary["kept"]["graphs_with_isolated_nodes"] == 1
    assert summary["kept"]["node_tags"] == {"0": 5, "1": 5, "2": 3}
    # round(0.3 * 2) = 1 for the 2-edge graph -> every toy graph has a removable edge
    assert summary["kept"]["graphs_without_a_removable_edge"] == 0
    assert {k: v["graphs"] for k, v in summary["split"].items()} == {"train": 1, "validation": 1, "test": 1}


def test_config_values_and_round_trip():
    assert CONFIG.data.max_nodes_exclusive == 100
    assert (CONFIG.split.train_graphs, CONFIG.split.validation_graphs, CONFIG.split.test_graphs) == (826, 103, 104)
    assert CONFIG.data.exclude_complete_graphs and CONFIG.data.expected_kept_graphs == 1033
    again = proteins_config_from_dict(tomllib.loads(proteins_config_to_toml(CONFIG)))
    assert again == CONFIG


def test_config_rejects_unknown_missing_and_inconsistent():
    raw = _raw_config()
    raw["data"]["extra"] = 1
    with pytest.raises(ConfigError, match="unknown"):
        proteins_config_from_dict(raw)
    raw = _raw_config()
    del raw["split"]["seed"]
    with pytest.raises(ConfigError, match="missing"):
        proteins_config_from_dict(raw)
    raw = _raw_config()
    raw["split"]["test_graphs"] = 103
    with pytest.raises(ConfigError, match="sum to"):
        proteins_config_from_dict(raw)
    raw = _raw_config()
    raw["data"]["archive_sha256"] = "abc"
    with pytest.raises(ConfigError, match="sha256"):
        proteins_config_from_dict(raw)


def test_split_is_disjoint_and_covers_all_kept_graphs():
    split = split_graphs(1033, CONFIG.split)
    joined = np.concatenate([split.train, split.validation, split.test])
    assert len(joined) == 1033 and len(np.unique(joined)) == 1033
    assert (len(split.train), len(split.validation), len(split.test)) == (826, 103, 104)


def _cached_archive() -> Path:
    cache = REPO_ROOT / CONFIG.data.cache_dir
    return cache / Path(CONFIG.data.source_url).name


@pytest.mark.skipif(not _cached_archive().exists(), reason="PROTEINS archive not cached (run scripts/proteins_data.py)")
def test_real_file_counts():
    kept, filtered, split, graphs = prepare_proteins(CONFIG, REPO_ROOT)
    assert len(graphs) == 1113
    assert len(kept) == 1033 and len(filtered.excluded_by_size) == 68 and len(filtered.excluded_complete) == 12
    assert all(graphs[i].node_count == 4 and len(graphs[i].edges) == 6 for i in filtered.excluded_complete)
    assert not any(is_complete(g) for g in kept)
    assert max(g.node_count for g in kept) == 99 and min(g.node_count for g in kept) == 4
    assert all(isinstance(g, ProteinGraph) for g in kept)
    assert len(split.test) == 104


def test_complete_graphs_are_detected_and_excluded():
    k4 = parse_gin_text("1\n4 0\n0 3 1 2 3\n0 3 0 2 3\n0 3 0 1 3\n0 3 0 1 2\n")[0]
    toy = parse_gin_text(TOY)
    assert is_complete(k4) and not any(is_complete(g) for g in toy)
    graphs = toy + [ProteinGraph(3, 4, k4.edges, k4.node_tags, 1)]
    result = filter_graphs(graphs, CONFIG.data)
    assert [g.index for g in result.kept] == [0, 1, 2] and result.excluded_complete == [3]
    assert result.excluded_by_size == [] and result.excluded == [3]
    from dataclasses import replace

    keep_all = filter_graphs(graphs, replace(CONFIG.data, exclude_complete_graphs=False))
    assert len(keep_all.kept) == 4 and keep_all.excluded_complete == []


def test_random_repair_reference():
    # A-B-C-D with 5 of 6 edges, A-C removed (4 visible): candidates = 6 - 4 = 2 (A-C and the one non-edge)
    assert random_repair_reference(4, 4, 1) == 0.5
    # 10 nodes, 45 pairs, 12 visible edges, 3 removed: 3 / 33
    assert random_repair_reference(10, 12, 3) == pytest.approx(3 / 33)
    assert random_repair_reference(4, 5, 1) == 1.0            # complete graph: the only empty pair is the removed one
    with pytest.raises(ValueError):
        random_repair_reference(4, 6, 1)
