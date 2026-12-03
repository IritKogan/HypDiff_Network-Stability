"""Tests for the diverse baseline, duplicate counts and calibration (students 2026-12-03)."""

from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pytest

from hypstab.collection import confirmation as cf
from hypstab.collection import diverse_baseline as db
from hypstab.collection.proteins import load_proteins_config, proteins_config_from_dict
from hypstab.collection.realism import added_jaccard_diversity
from hypstab.config import ConfigError, config_to_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")


def test_config_section():
    b = CONFIG.diverse_baseline
    assert b.tuning_graphs == 52 and b.temperatures[0] == 0.0 and b.calibration_bins[0] == 0
    raw = {k: dict(v) for k, v in config_to_dict(CONFIG).items()}
    raw["diverse_baseline"]["temperatures"] = [0.5, 0.1]
    with pytest.raises(ConfigError, match="increasing"):
        proteins_config_from_dict(raw)


def test_possible_and_expected_distinct_exact():
    assert np.exp(db.log_possible_repairs(6, 2)) == pytest.approx(15)
    n = comb(6, 2)
    assert db.expected_distinct_random(6, 2, 100) == pytest.approx(n * (1 - (1 - 1 / n) ** 100))
    assert db.expected_distinct_random(3, 3, 100) == 1.0                     # one possible repair
    assert db.expected_distinct_random(4000, 30, 100) == pytest.approx(100)  # huge N
    # simulation check of the formula
    rng = np.random.default_rng(0)
    sims = [len({tuple(sorted(rng.choice(6, 2, replace=False))) for _ in range(100)}) for _ in range(400)]
    assert np.mean(sims) == pytest.approx(db.expected_distinct_random(6, 2, 100), abs=0.1)


def test_distinct_and_vectorised_jaccard():
    added = np.array([[1, 2], [2, 1], [3, 4], [1, 3]])
    assert db.distinct_repairs(added) == 3                                 # order inside a repair ignored
    keys = np.arange(1, 6)
    assert db.jaccard_diversity(added, keys) == pytest.approx(added_jaccard_diversity(added))


def test_gumbel_top_m_limits():
    keys = np.array([10, 11, 12, 13, 14])
    score = np.array([0.0, 3.0, 1.0, 2.0, -1.0])
    noise = np.random.default_rng(1).gumbel(size=(50, 5))
    zero = db.gumbel_top_m(score, keys, 2, 0.0, noise)
    assert all(set(r) == {11, 13} for r in zero)                           # temperature 0 = the reference's top m
    hot = db.gumbel_top_m(score, keys, 2, 1e6, noise)
    assert db.distinct_repairs(hot) > 3                                    # very hot = (nearly) random
    # Gumbel-top-1 frequencies follow softmax(score / temperature)
    noise = np.random.default_rng(2).gumbel(size=(20000, 5))
    first = db.gumbel_top_m(score, keys, 1, 1.0, noise)[:, 0]
    p = np.exp(score) / np.exp(score).sum()
    assert np.mean(first == 11) == pytest.approx(p[1], abs=0.01)


def _reference(tmp_path):
    recs = []
    rng = np.random.default_rng(4)
    for g in range(6):
        for s in (1, 2):
            c = 12 + g
            keys = np.arange(c) + 100 * g
            removed = np.zeros(c, bool)
            removed[:3] = True
            score = rng.normal(size=c) + 2 * removed
            top = keys[np.lexsort((keys, -score))[:3]]
            added = np.repeat(top[None], 10, 0)
            recs.append(dict(graph_index=g, series=s, node_count=8, removed_count=3, noise_seed=1,
                             candidate_key=keys, count=np.isin(keys, top) * 10, mean_score=score, removed=removed,
                             added=added, visible_key=np.array([0, 1])))
    cf.save_repairs(tmp_path / "ref.npz", 10, recs)
    return cf.load_repairs([tmp_path / "ref.npz"])


def test_baseline_temperature_zero_is_reference_and_diversity_grows(tmp_path):
    ref = _reference(tmp_path)
    zero = db.make_baseline(ref, 0.0, 7)
    assert np.array_equal(zero.count, ref.count)
    again = db.make_baseline(ref, 0.5, 7)
    assert np.array_equal(again.count, db.make_baseline(ref, 0.5, 7).count)          # reproducible
    assert not np.array_equal(again.count, db.make_baseline(ref, 0.5, 8).count)
    tuned = db.tune_temperature(ref, [0.0, 0.3, 1.0, 10.0], 7, {"a": 0.5, "b": -5.0})
    curve = tuned["excess_similarity"]
    assert curve[0] == pytest.approx(1.0) and curve[-1] < curve[0]
    assert tuned["chosen"]["a"]["target_inside_grid"] and not tuned["chosen"]["b"]["target_inside_grid"]
    assert tuned["chosen"]["b"]["temperature"] == 10.0                                # closest available
    m = db.damaged_measures(zero)
    assert np.all(m["distinct"] == 1)
    by_hand = [ref.count[ref.candidates(d)][ref.removed[ref.candidates(d)]].sum() / 30 for d in range(len(ref))]
    assert m["return_rate"] == pytest.approx(by_hand)


def test_split_and_subset(tmp_path):
    graphs = np.arange(10, 20)
    tune, ev = db.split_graphs(graphs, 4, 3)
    assert len(tune) == 4 and len(ev) == 6 and not set(tune) & set(ev) and set(tune) | set(ev) == set(graphs)
    assert np.array_equal(tune, db.split_graphs(graphs, 4, 3)[0])
    with pytest.raises(ValueError, match="evaluation graphs"):
        db.split_graphs(graphs, 10, 3)
    ref = _reference(tmp_path)
    sub = db.subset_graphs(ref, [1, 4])
    assert set(sub.graph_index.tolist()) == {1, 4} and len(sub) == 4


def test_calibration_table_by_hand(tmp_path):
    ref = _reference(tmp_path)
    rows = db.calibration_table(ref, (0, 1, 5))
    assert [r["bin"] for r in rows] == ["0", "1-4", "5-10"]
    top = rows[2]
    assert top["pairs"] == 12 * 3 and top["mean_count_share"] == pytest.approx(1.0)
    assert top["share_original"] == pytest.approx(ref.removed[ref.count == 10].mean())
    assert rows[1]["pairs"] == 0 and rows[1]["share_original"] is None


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_script_on_smoke_confirmation(tmp_path):
    from scripts.proteins_confirm import main as confirm
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_diverse_baseline import main as baseline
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
        "--set", "confirmation.bootstrap=30", "--set", "confirmation.reference='clamp_only_s5'",
        "--set", "confirmation.networks=['diffusion_mlp_L0_s5_t6_g0_clip1', 'diffusion_mlp_L0_s5_t6_g0_clip0']",
        "--set", "confirmation.noise_twins=['guidance_only_s5_t6_g0_clip1', 'guidance_only_s5_t6_g0_clip0']",
        "--set", "diverse_baseline.tuning_graphs=3", "--set", "diverse_baseline.calibration_bins=[0, 1, 3]"]
    confirm(["--run"] + small)
    out = run_dir / "confirmation"
    summary = baseline(["--input", str(out)])
    assert len(summary["split"]["tuning"]) == 3 and len(summary["split"]["evaluation"]) == 3
    assert set(summary["comparisons"]) == {"diffusion_mlp_L0_s5_t6_g0_clip1", "diffusion_mlp_L0_s5_t6_g0_clip0"}
    for c in summary["comparisons"].values():
        assert {"return_rate", "frequency_auc", "excess_similarity", "distinct", "stratified_auc"} <= set(
            c["baseline_minus_network"])
    assert "baseline_for:diffusion_mlp_L0_s5_t6_g0_clip1" in summary["calibration"]
    assert summary["duplicates_all_validation"]["clamp_only_s5"]["all"]["mean_distinct"] == 1.0
    assert (out / "diverse_baseline_report.txt").exists()
