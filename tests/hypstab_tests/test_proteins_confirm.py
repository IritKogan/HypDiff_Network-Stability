"""Tests for the PROTEINS confirmation run (students 2026-12-03): config, strata, stratified AUC (within / pooled),
graph bootstrap, saved repairs, new damage series, the script end to end on smoke models."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypstab.collection import confirmation as cf
from hypstab.collection.proteins import load_proteins_config, proteins_config_from_dict
from hypstab.config import ConfigError, config_to_dict
from scripts.proteins_select import build_batches

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")


# --------------------------------------------------------------------------- config


def _raw(**changes):
    raw = config_to_dict(CONFIG)
    raw = {k: dict(v) for k, v in raw.items()}
    for key, value in changes.items():
        section, name = key.split("__")
        raw[section][name] = value
    return raw


def test_config_series_ids_and_settings():
    conf = CONFIG.confirmation
    assert conf.series_ids == (1, 2, 3, 4, 5)
    assert conf.settings[0] == conf.reference and conf.networks[0].endswith("clip1")
    assert conf.noise_twins[0].endswith("clip1") and conf.strata == 10 and conf.sensitivity_strata == 50


@pytest.mark.parametrize("changes, message", [
    ({"confirmation__first_series": 0}, "first_series must be >= selection.series"),
    ({"confirmation__noise_twins": ["guidance_only_s20_t999_g0_clip1"]}, "equally long"),
    ({"confirmation__networks": ["clamp_only_s20", "x"]}, "distinct"),
    ({"confirmation__confidence": 1.0}, "confidence"),
])
def test_config_rejects(changes, message):
    with pytest.raises(ConfigError, match=message):
        proteins_config_from_dict(_raw(**changes))


def test_config_rejects_missing_and_unknown_keys():
    raw = _raw()
    del raw["confirmation"]["strata"]
    with pytest.raises(ConfigError, match="missing"):
        proteins_config_from_dict(raw)
    raw = _raw()
    raw["confirmation"]["threshold"] = 0.55
    with pytest.raises(ConfigError, match="unknown"):
        proteins_config_from_dict(raw)


def test_settings_by_name_checks_twins():
    from scripts.proteins_confirm import settings_by_name

    assert len(settings_by_name(CONFIG)) == 5
    bad = replace(CONFIG, confirmation=replace(CONFIG.confirmation, noise_twins=(
        "guidance_only_s20_t999_g0_clip0", "guidance_only_s20_t999_g0_clip1")))
    with pytest.raises(SystemExit, match="twin"):
        settings_by_name(bad)
    bad = replace(CONFIG, confirmation=replace(CONFIG.confirmation, reference="nonsense"))
    with pytest.raises(SystemExit, match="not stage-A"):
        settings_by_name(bad)


# --------------------------------------------------------------------------- strata and AUC by hand


def test_quantile_strata_use_scores_only_and_keep_ties_together():
    score = np.array([0.1, 0.2, 0.2, 0.2, 0.9, 1.0])
    strata = cf.quantile_strata(score, 2)
    assert len(set(strata[1:4])) == 1                      # equal scores share a stratum
    assert strata[0] <= strata[1] <= strata[4] <= strata[5]
    assert np.array_equal(cf.quantile_strata(score, 1), np.zeros(6, dtype=int))


def test_stratified_auc_by_hand():
    # stratum 0: removed x = 3 vs non-edges 1, 3 -> 1 + 0.5 = 1.5 of 2; stratum 1: removed 0 vs non-edge 2 -> 0 of 1
    # stratum 2: only removed -> nothing (and counted as unusable)
    x = np.array([3.0, 1.0, 3.0, 0.0, 2.0, 5.0])
    label = np.array([True, False, False, True, False, True])
    strata = np.array([0, 0, 0, 1, 1, 2])
    num, den = cf.stratified_auc_parts(x, label, strata)
    assert (num, den) == (1.5, 3.0)
    assert cf.unusable_removed(label, strata) == 1


def _record(graph, series, keys, removed, count, score, added, visible, seed=7):
    return dict(graph_index=graph, series=series, node_count=6, removed_count=int(np.sum(removed)), noise_seed=seed,
                candidate_key=np.array(keys), count=np.array(count), mean_score=np.array(score, dtype=float),
                removed=np.array(removed), added=np.array(added), visible_key=np.array(visible))


def _toy(tmp_path, count_a, count_b, name="toy"):
    """Two graphs (0 two series, 1 one series), K = 2, candidates of 4 pairs, 1-2 removed."""
    recs_a, recs_b = [], []
    layout = [(0, 1, [1, 2, 3, 4], [True, False, False, False], [0.9, 0.8, 0.1, 0.0], [[1], [2]]),
              (0, 2, [1, 2, 3, 4], [False, True, False, False], [0.9, 0.8, 0.1, 0.0], [[2], [2]]),
              (1, 1, [5, 6, 7, 8], [True, True, False, False], [0.5, 0.4, 0.6, 0.0], [[5, 7], [6, 7]])]
    for i, (g, s, keys, removed, score, added) in enumerate(layout):
        recs_a.append(_record(g, s, keys, removed, count_a[i], score, added, [9, 10]))
        recs_b.append(_record(g, s, keys, removed, count_b[i], score, added, [9, 10]))
    cf.save_repairs(tmp_path / f"{name}_a.npz", 2, recs_a[:2])
    cf.save_repairs(tmp_path / f"{name}_a2.npz", 2, recs_a[2:])
    cf.save_repairs(tmp_path / f"{name}_b.npz", 2, recs_b)
    a = cf.load_repairs([tmp_path / f"{name}_a.npz", tmp_path / f"{name}_a2.npz"])
    b = cf.load_repairs([tmp_path / f"{name}_b.npz"])
    return a, b


def test_save_load_roundtrip_and_align(tmp_path):
    a, b = _toy(tmp_path, [[1, 1, 0, 0], [0, 2, 0, 0], [1, 1, 2, 0]], [[2, 0, 0, 0], [0, 2, 0, 0], [1, 1, 2, 0]])
    assert len(a) == 3 and a.reconstructions == 2
    assert np.array_equal(a.candidate_key[a.candidates(2)], [5, 6, 7, 8])
    assert np.array_equal(a.added_sets(2), [[5, 7], [6, 7]]) and np.array_equal(a.visible(1), [9, 10])
    aligned = cf.align({"a": a, "b": b})
    assert np.array_equal(aligned["a"].graph_index, aligned["b"].graph_index)
    shuffled = cf._subset(b, [2, 0, 1])
    again = cf.align({"a": a, "b": shuffled})
    assert np.array_equal(again["b"].count, aligned["b"].count)            # re-ordered by (graph, series)
    other = cf._subset(b, [0, 1, 2])
    other.removed = other.removed.copy()
    other.removed[0] = ~other.removed[0]
    with pytest.raises(ValueError, match="removed differs"):
        cf.align({"a": a, "b": other})
    with pytest.raises(ValueError, match="different damaged graphs"):
        cf.align({"a": a, "b": cf._subset(b, [0, 1])})


def test_within_graph_auc_by_hand(tmp_path):
    # one stratum (strata = 1) per damaged graph = plain AUC per damaged graph
    a, b = _toy(tmp_path, [[2, 1, 0, 0], [0, 2, 0, 0], [1, 1, 2, 0]], [[0, 1, 0, 0], [0, 2, 0, 0], [2, 2, 0, 0]])
    data = cf.align({"a": a, "b": b})
    ref = data["a"]
    scores = {"a": data["a"].count.astype(float), "b": data["b"].count.astype(float), "ref": ref.mean_score}
    w = cf.within_graph_auc(ref, ref.mean_score, scores, 1)
    # graph 0 series 1: removed 2 vs 1, 0, 0 -> 1; series 2: removed 2 vs 0, 0, 0 -> 1; graph 1: removed 1, 1 vs
    # 2, 0 -> (0.5... ) each removed beats 0, loses to 2 -> 2 of 4 = 0.5
    assert w["per_graph"]["a"].tolist() == [1.0, 0.5]
    # b: g0 s1 removed 0 vs 1, 0, 0 -> 0 + 0.5 + 0.5 = 1 of 3; s2 -> 1; graph 0 = (1/3 + 1) / 2; graph 1 -> 1
    assert w["per_graph"]["b"] == pytest.approx([(1 / 3 + 1) / 2, 1.0])
    stats = cf.within_statistics(w, cf.bootstrap_multiplicities(2, 50, 1), {"d": ("a", "b"), "z": ("a", "a")}, 0.95)
    assert stats["auc"]["a"] == pytest.approx(0.75)
    assert stats["contrasts"]["d"]["estimate"] == pytest.approx(np.mean([1 - 2 / 3, 0.5 - 1]))
    z = stats["contrasts"]["z"]
    assert (z["estimate"], z["low"], z["high"], z["positive"]) == (0.0, 0.0, 0.0, False)


def test_pooled_matches_brute_force_with_multiplicities():
    rng = np.random.default_rng(3)
    recs = []
    for g in range(4):
        for s in range(1 + g % 2):
            c = rng.integers(5, 12)
            removed = np.zeros(c, bool)
            removed[rng.choice(c, size=rng.integers(1, 4), replace=False)] = True
            recs.append(dict(graph=g, removed=removed, ref=rng.random(c).round(1), x=rng.integers(0, 4, c)))
    sizes = [len(r["removed"]) for r in recs]
    data = _Data(SimpleNamespace(graph_index=np.array([r["graph"] for r in recs]), removed=np.concatenate(
        [r["removed"] for r in recs]), candidate_offsets=np.concatenate([[0], np.cumsum(sizes)])))
    ref = np.concatenate([r["ref"] for r in recs])
    x = np.concatenate([r["x"] for r in recs]).astype(float)
    pooled = cf.pooled_matrices(data, ref, {"x": x}, 3)
    strata = cf.quantile_strata(ref, 3)
    g = np.repeat(data.graph_index, sizes)
    series = np.bincount(data.graph_index)
    base = 1.0 / (np.repeat(sizes, sizes) * series[g])
    for m in (np.ones(4), np.array([2.0, 0.0, 1.0, 3.0])):
        w = base * m[g]
        num = den = 0.0
        for i in np.flatnonzero(data.removed):
            for j in np.flatnonzero(~data.removed):
                if strata[i] != strata[j]:
                    continue
                den += w[i] * w[j]
                num += w[i] * w[j] * (1.0 if x[i] > x[j] else 0.5 if x[i] == x[j] else 0.0)
        assert cf.pooled_auc(pooled["numerators"]["x"], pooled["denominator"], m) == pytest.approx(num / den)


class _Data:
    def __init__(self, ns):
        self.__dict__.update(vars(ns))

    def __len__(self):
        return len(self.graph_index)


def test_every_graph_weighs_the_same_in_pooled():
    # graph 0 has 2 damaged graphs with many candidates, graph 1 one small damaged graph: total weight 1 each
    data = _Data(SimpleNamespace(graph_index=np.array([0, 0, 1]), removed=np.array(
        [True] + [False] * 9 + [True] + [False] * 9 + [True, False]), candidate_offsets=np.array([0, 10, 20, 22])))
    ref = np.zeros(22)
    x = np.zeros(22)
    pooled = cf.pooled_matrices(data, ref, {"x": x}, 1)
    # positive weight per graph: graph 0 = 2 x 1 / (10 * 2) = 0.1, graph 1 = 1 / 2; negatives: 0.9 and 0.5
    assert pooled["denominator"] == pytest.approx(np.outer([0.1, 0.5], [0.9, 0.5]))


def test_bootstrap_multiplicities_reproducible():
    m = cf.bootstrap_multiplicities(7, 20, 5)
    assert m.shape == (20, 7) and np.all(m.sum(axis=1) == 7)
    assert np.array_equal(m, cf.bootstrap_multiplicities(7, 20, 5))
    assert not np.array_equal(m, cf.bootstrap_multiplicities(7, 20, 6))


def test_duplicate_damage_and_size_groups():
    sets = {0: {1: np.array([1, 2]), 2: np.array([1, 2]), 3: np.array([3])}, 1: {1: np.array([1]), 2: np.array([2])}}
    assert cf.duplicate_damage(sets) == {"graphs_with_duplicates": 1, "duplicate_series": 1, "graphs": 2}
    group, names, info = cf.size_groups(np.array([5, 10, 20, 30, 40, 90]))
    assert group.tolist() == [0, 0, 1, 1, 2, 2] and len(names) == 3
    assert sum(info["graphs"].values()) == 6 and len(info["cuts"]) == 2
    # ties at a cut point go to the LOWER group, equal sizes always share a group
    group, _, info = cf.size_groups(np.array([10, 10, 10, 20, 20, 30]))
    assert info["cuts"] == [10.0, 20.0]                   # both cut points fall on tied sizes
    assert group.tolist() == [0, 0, 0, 1, 1, 2]


def test_within_statistics_graph_mask_and_empty_resamples():
    within = {"per_graph": {"a": np.array([0.9, 0.5, np.nan, 0.7]), "b": np.array([0.5, 0.5, np.nan, 0.5])}}
    m = cf.bootstrap_multiplicities(4, 200, 2)
    full = cf.within_statistics(within, m, {"d": ("a", "b")}, 0.95)
    assert full["graphs"] == 3 and full["contrasts"]["d"]["estimate"] == pytest.approx((0.4 + 0 + 0.2) / 3)
    sub = cf.within_statistics(within, m, {"d": ("a", "b")}, 0.95, graph_mask=np.array([True, False, True, False]))
    assert sub["graphs"] == 1 and sub["contrasts"]["d"]["estimate"] == pytest.approx(0.4)
    # resamples that miss graph 0 cannot be computed: skipped and counted, never silently zero
    assert sub["contrasts"]["d"]["skipped_resamples"] == int(np.sum(m[:, 0] == 0)) > 0
    assert sub["contrasts"]["d"]["low"] == pytest.approx(0.4)


# --------------------------------------------------------------------------- new damage series


def _graphs():
    rng = np.random.default_rng(0)
    out = []
    for index, n in enumerate((8, 10, 12)):
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
        edges = pairs[np.sort(rng.choice(len(pairs), size=2 * n, replace=False))]
        out.append(SimpleNamespace(index=index, node_count=n, edges=edges))
    return out


def test_build_batches_uses_real_series_ids():
    graphs = _graphs()
    default = build_batches(CONFIG, graphs)                    # stage A: series 0
    zero = build_batches(CONFIG, graphs, [0])
    assert [b["seed"] for b in default] == [b["seed"] for b in zero]
    assert all(np.array_equal(r1, r2) for b1, b2 in zip(default, zero) for r1, r2 in zip(b1["removed"],
                                                                                         b2["removed"]))
    new = build_batches(CONFIG, graphs, [1, 2])
    assert {b["series"] for b in new} == {1, 2}
    assert not set(b["seed"] for b in new) & set(b["seed"] for b in default)
    # series 2 is the same whether drawn alone or together with series 1 (own random stream per series)
    alone = build_batches(CONFIG, graphs, [2])
    together = [b for b in new if b["series"] == 2]
    assert [b["seed"] for b in alone] == [b["seed"] for b in together]
    assert all(np.array_equal(r1, r2) for b1, b2 in zip(alone, together) for r1, r2 in zip(b1["removed"],
                                                                                           b2["removed"]))


# --------------------------------------------------------------------------- script end to end


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_confirm_script_on_smoke_models(tmp_path):
    from scripts.proteins_confirm import main as confirm
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_encoder_sweep import main as sweep

    sweep(["--smoke", "--run-dir", str(tmp_path / "sweep"), "--log-every", "0"])
    trained = ["--set", "features.pe_dim=2", "--set", "encoder.max_epochs=5", "--set", "denoiser.epochs=20",
               "--set", "community.per_size_candidates=[5]", "--set", "community.fixed_candidates=[]",
               "--set", "denoiser.architectures=['mlp']"]
    run_dir = tmp_path / "den"
    denoisers(["--smoke", "--encoder-dir", str(tmp_path / "sweep" / "variants" / "lap_tags_pe2_r0"),
               "--run-dir", str(run_dir), "--log-every", "0"] + trained)
    small = ["--run-dir", str(run_dir)] + trained + [
        "--set", "selection.reconstructions=4", "--set", "selection.frequency_bins=[0, 1, 2]",
        "--set", "repair.t_star_candidates=[6]", "--set", "selection.validation_graphs=6",
        "--set", "selection.graphs_per_batch=4", "--set", "confirmation.series=2",
        "--set", "confirmation.bootstrap=50", "--set", "confirmation.reference='clamp_only_s5'",
        "--set", "confirmation.networks=['diffusion_mlp_L0_s5_t6_g0_clip1', 'diffusion_mlp_L0_s5_t6_g0_clip0']",
        "--set", "confirmation.noise_twins=['guidance_only_s5_t6_g0_clip1', 'guidance_only_s5_t6_g0_clip0']"]
    confirm(["--run"] + small)
    out = run_dir / "confirmation"
    files = sorted((out / "repairs").glob("*.npz"))
    assert len(files) == 5 * 2
    data = cf.load_repairs([out / "repairs" / "clamp_only_s5__series1.npz", out / "repairs" /
                            "clamp_only_s5__series2.npz"])
    assert set(data.series.tolist()) == {1, 2} and len(np.unique(data.graph_index)) == 6
    assert data.added_sets(0).shape == (4, data.removed_count[0])
    before = {p.name: p.stat().st_mtime_ns for p in files}
    confirm(["--run"] + small)                                      # resumable: nothing recomputed
    assert before == {p.name: p.stat().st_mtime_ns for p in sorted((out / "repairs").glob("*.npz"))}
    summary = confirm(["--analyse", str(out)])
    assert (out / "confirmation_summary.json").exists() and (out / "confirmation_report.txt").exists()
    main = summary["results"]["strata_10"]
    assert main["role"] == "main" and summary["results"]["strata_50"]["role"] == "sensitivity"
    assert set(main["within"]["contrasts"]) == {f"q1:{n}" for n in json.loads(json.dumps(
        summary["config"]["networks"] + summary["config"]["noise_twins"]))} | {
        f"q2:{n}" for n in summary["config"]["networks"]}
    assert 0 <= main["within"]["auc"]["reference_score"] <= 1
    assert isinstance(summary["decision"]["question_2_primary"]["network_contributes"], bool)
    assert summary["damage_duplicates"]["new_series_only"]["graphs"] == 6
    cov = main["within"]["coverage"]
    assert cov["usable_damaged_graphs"] + cov["excluded_damaged_graphs"] == cov["damaged_graphs"] == 12
    assert sum(cov["graphs_by_usable_damaged"].values()) == 6
    assert sum(v["damaged_graphs"] for v in cov["by_size"].values()) == 12
    assert sum(summary["size_groups"]["graphs"].values()) == 6
    assert main["within_all_usable"]["graphs"] == cov["graphs_by_usable_damaged"]["2"]
    assert len(main["within_by_size"]) == 3
    assert "NOTE pooled strata" in (out / "confirmation_report.txt").read_text()
    for m in summary["measures"].values():
        assert 0 <= m["return_rate"] <= 1 and m["mmd_degree"] >= 0
