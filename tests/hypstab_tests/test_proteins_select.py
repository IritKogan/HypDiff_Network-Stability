"""Tests for PROTEINS modules 6-7: selection settings, the selection rule, excess similarity, the script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hypstab.collection.measures import excess_similarity, random_jaccard
from hypstab.collection.proteins import load_proteins_config
from scripts.proteins_select import apply_rule, stage_a_settings, stage_b_settings, timing_projection, timing_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")


def test_random_jaccard_exact_small_cases_and_excess():
    # 3 candidates, choose 2: overlap is 1 or 2; P(2) = 1/3 -> J = 1; P(1) = 2/3 -> J = 1/3; E = 1/3 + 2/9 = 5/9
    assert random_jaccard(3, 2) == pytest.approx(5 / 9)
    assert random_jaccard(5, 5) == pytest.approx(1.0)
    assert random_jaccard(300, 1) == pytest.approx(1 / 300)
    assert excess_similarity(5 / 9, 3, 2) == pytest.approx(0.0)
    assert excess_similarity(1.0, 3, 2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        excess_similarity(1.0, 5, 5)


def test_stage_a_grid_and_stage_b():
    settings = stage_a_settings(CONFIG)
    methods = [s.method for s in settings]
    # 3 single baselines + 4 clamp + 4 x 5 x 2 guidance_only + 2 architectures x 4 x 5 x 2 diffusion = 127
    assert len(settings) == 127 and len({s.name for s in settings}) == 127
    assert methods.count("diffusion") == 80 and methods.count("guidance_only") == 40
    assert all(s.guidance == 0 for s in settings)
    winner = {"architecture": "attention", "attention_layers": 2, "k": 10, "t_star": 250, "clip_x0": True,
              "community_rule": "per_size"}
    b = stage_b_settings(CONFIG, winner)
    assert len(b) == 6 and {s.guidance for s in b} == {0.001, 0.01, 0.1}
    assert {s.method for s in b} == {"diffusion", "guidance_only"} and all(s.t_star == 250 for s in b)


def _row(method, mmd, freq, excess, t=100, k=5):
    return dict(setting=f"{method}_{mmd}_{freq}", method=method, community_rule="per_size", k=k, t_star=t,
                guidance=0.0, clip_x0=True, mmd_degree=mmd, mmd_clustering=mmd, mmd_spectre=mmd,
                frequency_auc=freq, score_auc=freq, return_rate=0.1, excess_similarity=excess)


def test_rule_realism_vs_matching_noise_only_then_diversity_then_frequency():
    rows = [_row("guidance_only", 0.05, 0.6, 0.2),
            _row("diffusion", 0.04, 0.70, 0.3),          # passes
            _row("diffusion", 0.06, 0.90, 0.3),          # worse MMD than noise only -> out
            _row("diffusion", 0.03, 0.95, 0.7),          # too similar -> out
            _row("diffusion", 0.01, 0.99, 0.1, t=250),   # no matching guidance_only row -> out
            _row("no_diffusion", 0.2, 0.5, 1.0)]
    choice = apply_rule(rows, 0.6)
    assert choice["winner"]["frequency_auc"] == 0.70 and choice["passing"] == 1
    assert [r.get("passes_realism") for r in rows[1:5]] == [True, False, True, False]
    assert [r.get("passes_diversity") for r in rows[1:5]] == [True, True, False, True]
    assert "no_diffusion_0.2_0.5" in choice["baselines"]
    assert apply_rule([_row("guidance_only", 0.05, 0.6, 0.2)], 0.6)["winner"] is None


def test_timing_projection_scales_chains_with_t_star():
    rows = [dict(setting=s.name, method=s.method, architecture=s.architecture, seconds_per_damaged_graph=sec)
            for s, sec in zip(timing_settings(CONFIG), (0.5, 0.1, 0.1, 0.2, 10.0, 100.0, 30.0))]
    result = timing_projection(CONFIG, rows, 104)
    mean_factor = np.mean(CONFIG.repair.t_star_candidates) / 999
    expected = (0.5 + 0.1 + 0.1 + 4 * 0.2 + 40 * 10 * mean_factor + 40 * (100 + 30) * mean_factor) * 103
    assert result["stage_a_hours"] == pytest.approx(expected / 3600)
    assert result["test_run_hours_at_t999_per_method"] == pytest.approx(100 * 104 * 50 / 3600)


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_select_script_on_smoke_models(tmp_path):
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_encoder_sweep import main as sweep
    from scripts.proteins_select import main as select

    sweep(["--smoke", "--run-dir", str(tmp_path / "sweep"), "--log-every", "0"])
    trained = ["--set", "features.pe_dim=2", "--set", "encoder.max_epochs=5", "--set", "denoiser.epochs=20",
               "--set", "community.per_size_candidates=[5]", "--set", "community.fixed_candidates=[]"]
    run_dir = tmp_path / "den"
    denoisers(["--smoke", "--encoder-dir", str(tmp_path / "sweep" / "variants" / "lap_tags_pe2_r0"),
               "--run-dir", str(run_dir), "--log-every", "0"] + trained)
    small = ["--run-dir", str(run_dir)] + trained + [
        "--set", "selection.reconstructions=3", "--set", "selection.frequency_bins=[0, 1, 2]",
        "--set", "repair.t_star_candidates=[3, 6]", "--set", "selection.validation_graphs=4",
        "--set", "selection.graphs_per_batch=3", "--set", "repair.guidance_candidates=[0.0, 0.01]"]
    timing = select(["--time", "2"] + small)
    assert timing["stage_a_hours"] > 0 and (run_dir / "selection_timing" / "timing.json").exists()

    choice = select(["--stage", "a"] + small)
    out = run_dir / "selection"
    rows = list(out.glob("diffusion_*.json"))
    assert len(rows) == 2 * 2 * 2                                     # 2 architectures x 2 t* x 2 clip
    assert choice["diffusion_settings"] == 8 and (out / "choice_a.json").exists()
    assert (out / "selection_summary_a.csv").exists() and (out / "damaged_graph_no_repair.json").exists()
    row = json.loads(rows[0].read_text())
    assert row["graphs"] == 4 and row["excess_similarity"] <= 1      # < 0 = more diverse than random
    # resumable: a second run recomputes nothing and gives the same choice
    assert select(["--stage", "a"] + small)["passing"] == choice["passing"]
    print("stage a winner", choice["winner"] and choice["winner"]["setting"])
    if choice["winner"] is not None:
        b = select(["--stage", "b"] + small)
        assert b["diffusion_settings"] == 9                           # 8 from stage a + 1 with guidance 0.01
    else:
        with pytest.raises(SystemExit, match="no passing"):
            select(["--stage", "b"] + small)
    # counts mode: same damaged graphs / seeds as stage A -> the same pooled measures, plus per-pair counts
    names = ["diffusion_mlp_L0_s5_t6_g0_clip1", "guidance_only_s5_t6_g0_clip1", "clamp_only_s5"]
    select(["--counts"] + names + small)
    for name in names:
        counts = np.load(run_dir / "selection_counts" / f"{name}.npz")
        stage_a = json.loads((out / f"{name}.json").read_text())
        again = json.loads((run_dir / "selection_counts" / f"{name}.json").read_text())
        assert again["frequency_auc"] == pytest.approx(stage_a["frequency_auc"])
        assert again["score_auc"] == pytest.approx(stage_a["score_auc"])
        assert counts["count"].min() >= 0 and counts["count"].max() <= 3 and int(counts["reconstructions"]) == 3
        assert len(np.unique(counts["graph_index"])) == 4
        assert counts["removed"].sum() > 0 and (~counts["removed"]).sum() > 0
    with pytest.raises(SystemExit, match="not stage-A"):
        select(["--counts", "nonsense"] + small)
    # a different config in the same run dir is refused
    with pytest.raises(SystemExit, match="DIFFERENT config"):
        select(["--stage", "a"] + small + ["--set", "selection.excess_similarity_max=0.5"])
