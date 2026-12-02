"""Tests for the PROTEINS encoder sweep (Decision 16 item 2, module 3)."""

from __future__ import annotations

import json
from pathlib import Path
import tomllib

import numpy as np
import pytest

from hypstab.collection.proteins import (
    choose_finalists,
    load_proteins_config,
    parse_gin_text,
    proteins_config_from_dict,
    proteins_reference_aucs,
    replicate_seed,
    variant_config,
    variant_name,
)
from hypstab.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"
CONFIG = load_proteins_config(CONFIG_PATH)


def _raw() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def test_sweep_values_from_the_plan():
    assert CONFIG.encoder_sweep.feature_modes == ("laplacian_degree", "laplacian_degree_tags")
    assert CONFIG.encoder_sweep.pe_dims == (2, 4, 8)
    assert (CONFIG.encoder_sweep.replicates, CONFIG.encoder_sweep.finalists) == (3, 2)
    assert CONFIG.features.tag_count == 3 and CONFIG.encoder.edge_drop_mode == "none"
    assert (CONFIG.features.mode, CONFIG.features.pe_dim) == ("laplacian_degree_tags", 8)      # chosen 2026-12-02


@pytest.mark.parametrize("section, key, value, message", [
    ("encoder_sweep", "feature_modes", ["identity"], "not a Laplacian mode"),
    ("encoder_sweep", "pe_dims", [2, 2], "without repeats"),
    ("encoder_sweep", "replicates", 0, "replicates"),
    ("encoder_sweep", "finalists", 7, "finalists"),
    ("encoder_sweep", "finalists", 0, "finalists"),
    ("features", "tag_count", 0, "tag_count"),
    ("encoder", "edge_drop_mode", "fixed", "edge_drop"),
])
def test_sweep_config_rejects(section, key, value, message):
    raw = _raw()
    raw[section][key] = value
    if key == "edge_drop_mode":
        raw["encoder"]["edge_drop_fraction"] = 0.02
    with pytest.raises(ConfigError, match=message):
        proteins_config_from_dict(raw)


def test_variants_change_only_features_and_seed():
    a = variant_config(CONFIG, "laplacian_degree_tags", 8, 0)
    b = variant_config(CONFIG, "laplacian_degree_tags", 8, 2)
    assert a.encoder.seed == CONFIG.encoder.seed and b.encoder.seed != a.encoder.seed
    assert (a.features.mode, a.features.pe_dim) == ("laplacian_degree_tags", 8)
    assert a.data == CONFIG.data and a.split == CONFIG.split and a.encoder_validation == CONFIG.encoder_validation
    assert replicate_seed(5, 1) == replicate_seed(5, 1) != replicate_seed(5, 2)
    assert variant_name("laplacian_degree", 4, 1) == "lap_pe4_r1"
    assert variant_name("laplacian_degree_tags", 2, 0) == "lap_tags_pe2_r0"


def test_choose_finalists_by_stage_one_auc_ties_in_config_order():
    rows = [{"feature_mode": "a", "pe_dim": 2, "best_val_auc": 0.70},
            {"feature_mode": "a", "pe_dim": 4, "best_val_auc": 0.80},
            {"feature_mode": "b", "pe_dim": 2, "best_val_auc": 0.75},
            {"feature_mode": "b", "pe_dim": 4, "best_val_auc": 0.80}]
    assert choose_finalists(rows, 2) == [("a", 4), ("b", 4)]
    assert choose_finalists(rows, 3) == [("a", 4), ("b", 4), ("b", 2)]


def test_reference_aucs_are_valid_numbers():
    rng = np.random.default_rng(0)
    lines = ["6"]
    for g in range(6):
        n = int(rng.integers(8, 15))
        adjacency = np.triu(rng.random((n, n)) < 0.35, 1)
        adjacency[np.arange(n - 1), np.arange(1, n)] = True          # a path: connected, never complete
        adjacency = adjacency | adjacency.T
        lines.append(f"{n} {g % 2}")
        for i in range(n):
            nb = np.flatnonzero(adjacency[i])
            lines.append(" ".join(map(str, [i % 3, len(nb), *nb])))
    graphs = parse_gin_text("\n".join(lines))
    refs = proteins_reference_aucs(graphs, 0.2, 7)
    assert set(refs) == {"common_neighbours", "adamic_adar", "spectral"}
    assert all(0.0 <= v <= 1.0 for v in refs.values())
    assert refs == proteins_reference_aucs(graphs, 0.2, 7)                  # deterministic


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_smoke_sweep_runs_and_resumes(tmp_path, capsys):
    from scripts.proteins_encoder_sweep import main

    run_dir = tmp_path / "sweep"
    first = main(["--smoke", "--run-dir", str(run_dir), "--log-every", "0"])
    assert [v["feature_mode"] for v in first["variants"]] == ["laplacian_degree", "laplacian_degree_tags"]
    # stage 1: both variants once; stage 2: one more replicate for the single finalist -> 3 trainings
    assert sorted(v["replicates"] for v in first["variants"]) == [1, 2]
    assert len(list((run_dir / "variants").iterdir())) == 3
    assert first["best_by_mean"]["finalist"] and first["best_by_mean"]["replicates"] == 2
    assert (run_dir / "sweep_summary.csv").exists() and (run_dir / "references.json").exists()
    summary = json.loads((run_dir / "proteins_summary.json").read_text())
    assert summary["kept"]["graphs"] == 1033 and summary["excluded_complete"]["graphs"] == 12
    again = main(["--smoke", "--run-dir", str(run_dir), "--log-every", "0"])
    assert again["variants"] == first["variants"]
    assert "done before" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="DIFFERENT config"):
        main(["--smoke", "--run-dir", str(run_dir), "--set", "encoder.dropout=0.3"])
