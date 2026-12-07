"""Tests for the PROTEINS guidance pilot (config [guidance_pilot], scripts/proteins_guidance_pilot.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hypstab.collection import confirmation as cf
from hypstab.collection.proteins import load_proteins_config, proteins_config_from_dict
from hypstab.config import ConfigError, config_to_dict
from scripts.proteins_guidance_pilot import names_for, pilot_settings, series_batches

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_proteins_config(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml")


def test_config_and_rejections():
    gp = CONFIG.guidance_pilot
    assert gp.strengths == (0.0, 0.001, 0.01, 0.1) and gp.series_ids == CONFIG.confirmation.series_ids
    assert gp.network == CONFIG.test_run.primary
    raw = {k: dict(v) for k, v in config_to_dict(CONFIG).items()}
    raw["guidance_pilot"]["strengths"] = [0.01, 0.1]
    with pytest.raises(ConfigError, match="start with 0"):
        proteins_config_from_dict(raw)


def test_settings_names_and_twins():
    s = pilot_settings(CONFIG)
    nets, twins = names_for(CONFIG)
    assert nets[0] == CONFIG.guidance_pilot.network and nets[-1] == "diffusion_mlp_L0_s20_t999_g0.1_clip0"
    assert twins[1] == "guidance_only_s20_t999_g0.001_clip0" and len(s) == 1 + 2 * 4
    assert all(s[n].clip_x0 is False and s[n].t_star == 999 for n in nets + twins)
    bad = replace(CONFIG, guidance_pilot=replace(CONFIG.guidance_pilot, twin="guidance_only_s20_t999_g0_clip1"))
    with pytest.raises(SystemExit, match="twin"):
        pilot_settings(bad)


def test_batches_same_for_every_setting_and_as_confirmation():
    from types import SimpleNamespace
    from scripts.proteins_select import build_batches

    rng = np.random.default_rng(0)
    graphs = []
    for index, n in enumerate((9, 12, 15)):
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
        graphs.append(SimpleNamespace(index=index, node_count=n,
                                      edges=pairs[np.sort(rng.choice(len(pairs), 2 * n, replace=False))]))
    ours = series_batches(CONFIG, graphs, 3)
    confirmation = build_batches(CONFIG, graphs, [3])           # what the confirmation run used for series 3
    assert [b["seed"] for b in ours] == [b["seed"] for b in confirmation]
    assert all(np.array_equal(x, y) for a, b in zip(ours, confirmation) for x, y in zip(a["removed"], b["removed"]))
    assert all(b["series"] == 3 for b in ours)


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_time_run_resume_and_analysis(tmp_path):
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_encoder_sweep import main as sweep
    from scripts.proteins_guidance_pilot import main as pilot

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
        "--set", "selection.graphs_per_batch=3", "--set", "confirmation.bootstrap=30",
        "--set", "guidance_pilot.reference='clamp_only_s5'",
        "--set", "guidance_pilot.network='diffusion_mlp_L0_s5_t6_g0_clip0'",
        "--set", "guidance_pilot.twin='guidance_only_s5_t6_g0_clip0'",
        "--set", "guidance_pilot.series=2", "--set", "guidance_pilot.timing_graphs=6"]
    estimate = pilot(["--time"] + small)
    assert estimate["projected_run_hours"] > 0 and len(estimate["seconds_per_damaged_graph"]) == 4
    pilot(["--run"] + small)
    out = run_dir / "guidance_pilot"
    files = sorted((out / "repairs").glob("*.npz"))
    assert len(files) == 9 * 2
    victim = files[5]
    before = dict(np.load(victim))
    victim.unlink()
    pilot(["--run"] + small)
    after = dict(np.load(victim))
    assert all(np.array_equal(before[k], after[k]) for k in before)
    # every setting saw the same damaged graphs and noise seeds (align refuses otherwise)
    names = sorted({p.name.split("__")[0] for p in files})
    aligned = cf.align({n: cf.load_repairs(sorted((out / "repairs").glob(f"{n}__*.npz"))) for n in names})
    assert len({len(d) for d in aligned.values()}) == 1
    summary = pilot(["--analyse", str(out)])
    assert set(summary["by_strength"]) == {"0", "0.001", "0.01", "0.1"}
    assert "vs_unguided_PRIMARY" not in summary["by_strength"]["0"]
    for g in ("0.001", "0.01", "0.1"):
        row = summary["by_strength"][g]
        assert {"vs_unguided_PRIMARY", "vs_twin", "vs_baseline"} <= set(row)
        assert isinstance(row["meets_diversity_threshold"], bool)
    assert (out / "guidance_pilot_report.txt").exists()
