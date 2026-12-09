"""Tests for the first PROTEINS test run (config [test_run], scripts/proteins_test_run.py, hypstab/collection/test_run.py):
config, settings, nested levels with paired seeds, resume, disk check, smoke never on test graphs, analysis."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypstab.collection import confirmation as cf
from hypstab.collection import test_run as trh
from hypstab.collection.proteins import load_proteins_config, proteins_config_from_dict
from hypstab.config import ConfigError, config_to_dict
from scripts.proteins_test_run import (level_batches, output_names, pre_set_contrasts, resolve_test_settings,
                                       series_blocks)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")


def test_config_values_and_rejections():
    tr = CONFIG.test_run
    assert tr.primary.endswith("clip0") and tr.consistency[0].endswith("clip1")
    assert tr.damage_fractions == (0.1, 0.2, 0.3) and tr.series == 50 and tr.baseline_temperature == 0.1
    raw = {k: dict(v) for k, v in config_to_dict(CONFIG).items()}
    raw["test_run"]["noise_twins"] = ["guidance_only_s20_t999_g0_clip0"]
    with pytest.raises(ConfigError, match="one twin"):
        proteins_config_from_dict(raw)
    raw = {k: dict(v) for k, v in config_to_dict(CONFIG).items()}
    raw["test_run"]["damage_fractions"] = [0.3, 0.1]
    with pytest.raises(ConfigError, match="increasing"):
        proteins_config_from_dict(raw)
    assert tr.attack == "targeted_weighted"
    raw = {k: dict(v) for k, v in config_to_dict(CONFIG).items()}
    raw["test_run"]["attack"] = "targeted_deterministic"
    with pytest.raises(ConfigError, match="attack"):
        proteins_config_from_dict(raw)


def test_output_names_keep_the_first_run_folders_for_random():
    assert output_names("random") == ("test_run_smoke", "test_run")
    assert output_names("targeted_weighted") == ("test_run_smoke_targeted_weighted", "test_run_targeted_weighted")


def test_saved_config_without_attack_is_read_as_random(tmp_path):
    from hypstab.collection.proteins import proteins_config_to_toml
    from scripts.proteins_confirm import load_saved_config

    text = proteins_config_to_toml(CONFIG)
    lines = [ln for ln in text.splitlines() if not ln.startswith("attack =")]
    assert len(lines) == len(text.splitlines()) - 1                  # only the test_run key (perturbation: "attacks")
    (tmp_path / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config, filled = load_saved_config(tmp_path)
    assert config.test_run.attack == "random" and filled == ["test_run.attack"]
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")       # a key that is present is never replaced
    config, filled = load_saved_config(tmp_path)
    assert config.test_run.attack == "targeted_weighted" and filled == []


def test_settings_and_contrasts():
    assert len(resolve_test_settings(CONFIG)) == 5
    bad = replace(CONFIG, test_run=replace(CONFIG.test_run, noise_twins=tuple(reversed(CONFIG.test_run.noise_twins))))
    with pytest.raises(SystemExit, match="twin"):
        resolve_test_settings(bad)
    labels = [c[0] for c in pre_set_contrasts(CONFIG.test_run)]
    assert labels[:4] == ["primary_vs_noise_twin", "primary_vs_baseline", "primary_vs_clamp", "primary_vs_random"]
    assert len(labels) == 6
    assert series_blocks(list(range(7)), 3) == [[0, 1, 2], [3, 4, 5], [6]]


def _graphs():
    rng = np.random.default_rng(0)
    out = []
    for index, n in enumerate((9, 11, 13)):
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
        edges = pairs[np.sort(rng.choice(len(pairs), size=2 * n, replace=False))]
        out.append(SimpleNamespace(index=index, node_count=n, edges=edges))
    return out


def test_level_batches_nested_same_seeds_and_blocks_independent():
    graphs = _graphs()
    by_level = [level_batches(CONFIG, graphs, [0, 1, 2], level) for level in range(3)]
    for low, high in zip(by_level, by_level[1:]):
        assert [b["seed"] for b in low] == [b["seed"] for b in high]            # same noise per (series, batch)
        for bl, bh in zip(low, high):
            for rl, rh in zip(bl["removed"], bh["removed"]):
                sl, sh = {tuple(e) for e in rl}, {tuple(e) for e in rh}
                assert sl < sh                                                 # nested, strictly larger
    # a block of series gives the same damaged graphs and seeds as the whole range
    alone = level_batches(CONFIG, graphs, [2], 2)
    together = [b for b in by_level[2] if b["series"] == 2]
    assert [b["seed"] for b in alone] == [b["seed"] for b in together]
    assert all(np.array_equal(a, b) for x, y in zip(alone, together) for a, b in zip(x["removed"], y["removed"]))


def _with_attack(attack):
    return replace(CONFIG, test_run=replace(CONFIG.test_run, attack=attack))


def test_targeted_run_same_seeds_other_edges_and_hubs_hit_more():
    graphs = _graphs()
    random_cfg, targeted_cfg = _with_attack("random"), _with_attack("targeted_weighted")
    series = list(range(20))
    rnd, tgt = (level_batches(c, graphs, series, 0) for c in (random_cfg, targeted_cfg))
    assert [b["seed"] for b in rnd] == [b["seed"] for b in tgt]                # repair noise paired across attacks
    assert [b["series"] for b in rnd] == [b["series"] for b in tgt]
    assert any(not np.array_equal(a, b) for x, y in zip(rnd, tgt) for a, b in zip(x["removed"], y["removed"]))
    for x, y in zip(rnd, tgt):                                                 # same number removed per graph
        assert [len(a) for a in x["removed"]] == [len(a) for a in y["removed"]]
    # nested levels hold for the targeted attack as well
    levels = [level_batches(targeted_cfg, graphs, [0, 1], level) for level in range(3)]
    for low, high in zip(levels, levels[1:]):
        for bl, bh in zip(low, high):
            for rl, rh in zip(bl["removed"], bh["removed"]):
                assert {tuple(e) for e in rl} < {tuple(e) for e in rh}
    # P ~ k_i k_j: over 20 series the removed edges have a higher mean degree product than under random damage
    def mean_product(batches):
        values = []
        for b in batches:
            for g, removed in zip(b["graphs"], b["removed"]):
                degree = np.bincount(g.edges.ravel(), minlength=g.node_count)
                values += [degree[i] * degree[j] for i, j in removed]
        return float(np.mean(values))
    assert mean_product(tgt) > mean_product(rnd)
    # the random attack gives exactly the first run's damaged graphs (the attack used to be hard-coded "random")
    from hypstab.collection.repair import damage_series_for_graph
    g = graphs[0]
    first = damage_series_for_graph(g, CONFIG.test_run.damage_fractions, ("random",), 1, CONFIG.perturbation.seed)
    removed = g.edges[first["random"][0].removed_pool_indices(0)]
    batch = next(b for b in rnd if b["series"] == 0 and g in b["graphs"])
    assert np.array_equal(batch["removed"][batch["graphs"].index(g)], removed)


def _saved(tmp_path, name, removed_per_series, k=4):
    recs = []
    for s, removed in enumerate(removed_per_series):
        keys = np.arange(10)
        flag = np.isin(keys, removed)
        count = np.where(flag, 2, 0)
        added = np.tile(keys[flag][None], (k, 1))
        recs.append(dict(graph_index=5, series=s, node_count=6, removed_count=int(flag.sum()), noise_seed=1,
                         candidate_key=keys, count=count * (k // 2), mean_score=np.zeros(10), removed=flag,
                         added=added, visible_key=np.array([20])))
    cf.save_repairs(tmp_path / f"{name}.npz", k, recs)
    return cf.load_repairs([tmp_path / f"{name}.npz"])


def test_check_nested_and_edge_pe(tmp_path):
    low = _saved(tmp_path, "low", [[1], [2]])
    high = _saved(tmp_path, "high", [[1, 3], [2, 4]])
    assert trh.check_nested([low, high]) == 2
    wrong = _saved(tmp_path, "wrong", [[1, 3], [5, 4]])
    with pytest.raises(ValueError, match="not nested"):
        trh.check_nested([low, wrong])
    rows = trh.edge_pe(high)
    assert {r["edge_key"] for r in rows} == {1, 2, 3, 4} and all(r["n_e"] == 1 for r in rows)
    assert all(r["p_e"] == pytest.approx(1.0) for r in rows)                    # count 4 of K 4
    assert rows[0]["random_reference"] == pytest.approx(2 / 10)
    q = trh.edge_quantiles(np.array([0.0, 0.5, 1.0]))
    assert q["q50"] == 0.5


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_smoke_resume_disk_check_and_analysis(tmp_path):
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_encoder_sweep import main as sweep
    from scripts.proteins_test_run import main as test_run
    from hypstab.collection.proteins import prepare_proteins

    sweep(["--smoke", "--run-dir", str(tmp_path / "sweep"), "--log-every", "0"])
    trained = ["--set", "features.pe_dim=2", "--set", "encoder.max_epochs=5", "--set", "denoiser.epochs=20",
               "--set", "community.per_size_candidates=[5]", "--set", "community.fixed_candidates=[]",
               "--set", "denoiser.architectures=['mlp']"]
    run_dir = tmp_path / "den"
    denoisers(["--smoke", "--encoder-dir", str(tmp_path / "sweep" / "variants" / "lap_tags_pe2_r0"),
               "--run-dir", str(run_dir), "--log-every", "0"] + trained)
    small = ["--run-dir", str(run_dir)] + trained + [
        "--set", "selection.reconstructions=4", "--set", "selection.frequency_bins=[0, 1, 2]",
        "--set", "repair.t_star_candidates=[6]", "--set", "selection.graphs_per_batch=3",
        "--set", "confirmation.bootstrap=30", "--set", "diverse_baseline.calibration_bins=[0, 1, 3]",
        "--set", "test_run.reference='clamp_only_s5'",
        "--set", "test_run.primary='diffusion_mlp_L0_s5_t6_g0_clip0'",
        "--set", "test_run.consistency=['diffusion_mlp_L0_s5_t6_g0_clip1']",
        "--set", "test_run.noise_twins=['guidance_only_s5_t6_g0_clip0', 'guidance_only_s5_t6_g0_clip1']",
        "--set", "test_run.smoke_graphs=4", "--set", "test_run.smoke_series=3", "--set", "test_run.series_per_file=2"]
    # the full run refuses to start without the smoke size estimate
    with pytest.raises(SystemExit, match="smoke"):
        test_run(["--run"] + small)
    result = test_run(["--smoke"] + small)
    smoke_name, run_name = output_names(CONFIG.test_run.attack)
    out = run_dir / smoke_name
    files = sorted((out / "repairs").glob("*.npz"))
    assert len(files) == 5 * 3 * 2                                   # 5 methods x 3 levels x 2 blocks of series
    estimate = json.loads((out / "size_estimate.json").read_text())
    assert estimate["projected_full_run_bytes"] > 0 and estimate["bytes_per_damaged_graph"] > 0
    assert result["projected_full_run_bytes"] == estimate["projected_full_run_bytes"]
    # never a test graph in the smoke run
    config = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")
    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    smoke_graphs = {g["index"] for g in json.loads((out / "graphs.json").read_text())}
    assert smoke_graphs <= {kept[i].index for i in split.validation}
    assert not smoke_graphs & {kept[i].index for i in split.test}
    # resume: a lost file is recomputed identically, the others are not touched
    victim = files[3]
    before = dict(np.load(victim))
    stamps = {p.name: p.stat().st_mtime_ns for p in files if p != victim}
    victim.unlink()
    test_run(["--smoke"] + small)
    after = dict(np.load(victim))
    assert all(np.array_equal(before[k], after[k]) for k in before)
    assert stamps == {p.name: p.stat().st_mtime_ns for p in sorted((out / "repairs").glob("*.npz")) if p != victim}
    assert not list((out / "repairs").glob("*.tmp.npz"))
    # a different config in the same folder is refused (files never mixed)
    with pytest.raises(SystemExit, match="DIFFERENT config"):
        test_run(["--smoke"] + small + ["--set", "test_run.seed=1"])
    # the full run now passes the disk check (or stops only for a real lack of space) - checked without running it
    from scripts.proteins_test_run import check_disk
    (run_dir / run_name / "repairs").mkdir(parents=True, exist_ok=True)
    disk = check_disk(run_dir, run_dir / run_name, 2.0, skip=False, smoke_name=smoke_name)
    assert disk["checked"] and disk["needed_bytes"] == pytest.approx(2 * estimate["projected_full_run_bytes"])
    # analysis on the smoke folder
    summary = test_run(["--analyse", str(out)])
    assert summary["attack"] == CONFIG.test_run.attack
    assert summary["nested_pairs_checked"] == 4 * 3 * 2
    for tag in ("L10", "L20", "L30"):
        lv = summary["levels"][tag]
        assert set(lv["contrasts"]) >= {"primary_vs_noise_twin", "primary_vs_baseline", "primary_vs_random"}
        assert {"baseline", "random"} <= set(lv["edge_pe"])
        assert lv["duplicates"]["clamp_only_s5"]["all"]["mean_distinct"] == 1.0
    assert (out / "edge_pe.csv").exists() and (out / "test_run_report.txt").exists()
