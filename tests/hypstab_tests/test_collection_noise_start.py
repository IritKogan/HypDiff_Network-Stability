"""Tests for hypstab/collection/noise_start.py (pilot 2026-12-01: chain started from noise only)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection.config import load_collection_config
from hypstab.collection.data import generate_sbm_collection
from hypstab.collection.diffusion import build_denoiser, coefficients, schedule_of
from hypstab.collection.noise_start import (
    PilotConfigError,
    block_separation_auc,
    build_frames,
    frame_provenance,
    generation_measures,
    load_pilot_config,
    repair_measures,
    run_chain,
    start_state,
    top_m_from_points,
)
from hypstab.collection.repair import (
    RepairSetting,
    damage_series_for_graph,
    reverse_chain,
    split_damage,
)
from hypstab.data.split import pair_keys
from hypstab.training.autoencoder import build_autoencoder

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_FILE = REPO_ROOT / "configs" / "hypstab" / "noise_start_pilot.toml"
BASE = load_collection_config(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml")
CPU = torch.device("cpu")
CONFIG = replace(BASE, encoder=replace(BASE.encoder, dim=16), denoiser=replace(BASE.denoiser, widths=(16, 16)))
PILOT, _ = load_pilot_config(PILOT_FILE, BASE)
SMALL = replace(PILOT, reconstructions=3, t_start=40, current_t_star=20, k_values=(3,))


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    graphs = generate_sbm_collection(replace(CONFIG.collection, graphs=2))
    encoder = build_autoencoder(CONFIG.features.pe_dim + 1, CONFIG).eval()
    denoiser = build_denoiser("attention", CONFIG.encoder.dim, CONFIG, 1).eval()
    damage = [damage_series_for_graph(g, (0.3,), ("random",), 1, CONFIG.perturbation.seed)["random"][0]
              for g in graphs]
    visible, removed = zip(*[split_damage(g, d, 0) for g, d in zip(graphs, damage)])
    return graphs, encoder, denoiser, list(visible), list(removed)


def test_shipped_pilot_config_loads_and_is_strict(tmp_path):
    assert PILOT.t_start == 999 and PILOT.reconstructions == 100 and PILOT.series == 1
    text = PILOT_FILE.read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace("series = 1", "series = 1\nextra = 2"), encoding="utf-8")
    with pytest.raises(PilotConfigError, match="unknown"):
        load_pilot_config(bad, BASE)
    bad.write_text(text.replace('architecture = "attention"', 'architecture = "gcn"'), encoding="utf-8")
    with pytest.raises(PilotConfigError, match="architecture"):
        load_pilot_config(bad, BASE)
    bad.write_text(text.replace("k_values = [3, 5]", "k_values = [7]"), encoding="utf-8")
    with pytest.raises(PilotConfigError, match="k_values"):
        load_pilot_config(bad, BASE)


def test_start_puts_every_node_at_its_centre(world):
    graphs, encoder, _, _, _ = world
    frame = build_frames(encoder, graphs, [g.edges for g in graphs], 3, 2, CONFIG, CPU)
    st = frame.start
    # x0_start maps back exactly to the node's community centre
    assert torch.allclose(st.to_ball(st.x0, CONFIG), st.node_centers, atol=1e-5)
    # the frame (centres, mean, std, signs) is the one of the encoded graph; only x0 differs
    for name in ("node_centers", "mean", "std", "signs"):
        assert torch.equal(getattr(st, name), getattr(frame.stacked, name))
    assert not torch.equal(st.x0, frame.stacked.x0)


def test_start_state_is_the_chain_start(world):
    graphs, encoder, _, _, _ = world
    frame = build_frames(encoder, graphs, [g.edges for g in graphs], 3, 2, CONFIG, CPU)
    x = start_state(frame.start, 1, 5, CONFIG, CPU)
    # a chain of ONE step without network from t = 1 returns x_1 / a_1 at t = 1, then the DDIM step to t = 0
    schedule = schedule_of(CONFIG)
    a1, _ = coefficients(schedule, torch.tensor([1]), x.dtype)
    a0, _ = coefficients(schedule, torch.tensor([0]), x.dtype)
    setting = RepairSetting("guidance_only", "", 0, 3, 1, 0.0, False)
    x0_hat = reverse_chain(frame.start, None, setting, [g.edges for g in graphs], 5, CONFIG, CPU)
    # step t=1: x0_hat = x_1 / a_1; x_0 = a_0 x0_hat (noise part cancels); step t=0: x0_hat = x_0 / a_0 = x_1 / a_1
    assert torch.allclose(x0_hat, x / a1, atol=1e-5)
    assert torch.allclose(a0 * x0_hat, a0 * x / a1, atol=1e-5)


def test_with_and_without_network_share_frame_and_noise(world):
    graphs, encoder, denoiser, visible, _ = world
    frame = build_frames(encoder, graphs, visible, 3, SMALL.reconstructions, CONFIG, CPU)
    no_net_a = run_chain(frame, None, SMALL, 3, 0.0, visible, 11, CONFIG, CPU, from_noise=True)
    no_net_b = run_chain(frame, None, SMALL, 3, 0.0, visible, 11, CONFIG, CPU, from_noise=True)
    assert torch.equal(no_net_a, no_net_b)                         # deterministic given the seed
    net = run_chain(frame, denoiser, SMALL, 3, 0.0, visible, 11, CONFIG, CPU, from_noise=True)
    assert not torch.allclose(net, no_net_a)
    current = run_chain(frame, None, SMALL, 3, 0.0, visible, 11, CONFIG, CPU, from_noise=False,
                        t_star=SMALL.current_t_star)
    assert not torch.allclose(current, no_net_a)                   # the current method starts elsewhere
    assert torch.isfinite(net).all() and torch.isfinite(current).all()


def test_provenance_worked_example_is_consistent(world):
    graphs, encoder, _, visible, _ = world
    frame = build_frames(encoder, graphs, visible, 3, 2, CONFIG, CPU)
    prov = frame_provenance(frame, graphs, visible, "damaged graph", SMALL, 7, CONFIG, CPU, 3)
    ex = prov["worked_example"]
    a, s = prov["a_t"], prov["s_t"]
    expected = [a * x0 + s * fn for x0, fn in zip(ex["x0_start"], ex["folded_noise"])]
    assert np.allclose(ex["x_start"], expected, atol=1e-5)
    assert np.allclose(ex["folded_noise"], np.abs(ex["noise_e"]) * np.array(ex["sign_of_logmap0_centre"]))
    g0 = prov["graphs"][0]
    assert g0["visible_edges"] == len(visible[0]) and sum(g0["community_sizes"]) == graphs[0].node_count
    assert np.isclose(g0["x0_start_value"], ex["x0_start"][0], atol=1e-6)


def test_repair_measures_by_hand(world):
    graphs, _, _, visible, removed = world
    g, v, r = graphs[0], visible[0], removed[0]
    n = g.node_count
    rk = pair_keys(r, n)
    non_edges = np.setdiff1d(np.arange(n * n), np.concatenate([pair_keys(g.edges, n), rk]))
    non_edges = non_edges[(non_edges // n) < (non_edges % n)]
    m = len(r)
    # repair 0 = all removed edges back, repair 1 = half back + wrong pairs
    half = m // 2
    rows = np.stack([rk, np.concatenate([rk[:half], non_edges[:m - half]])])
    measures, adjacency = repair_measures([g], [v], [r], [rows])
    assert np.isclose(measures["return_rate"], (m + half) / (2 * m))
    assert np.isclose(measures["recovered_per_repair"], (m + half) / 2)
    assert np.isclose(measures["wrong_per_repair"], (m - half) / 2)
    wrong = non_edges[:m - half]
    assert np.isclose(measures["wrong_share_between_block"],
                      np.mean(g.blocks[wrong // n] != g.blocks[wrong % n]))
    assert np.isclose(adjacency[0].sum() / 2, len(g.edges))       # repair 0 = the original graph


def test_generation_and_top_m_shapes(world):
    graphs, encoder, denoiser, visible, removed = world
    frame = build_frames(encoder, graphs, [g.edges for g in graphs], 3, SMALL.reconstructions, CONFIG, CPU)
    points = run_chain(frame, denoiser, SMALL, 3, 0.0, [g.edges for g in graphs], 3, CONFIG, CPU, from_noise=True)
    measures, adjacency = generation_measures(points, graphs, SMALL.reconstructions, CONFIG)
    assert measures["edges_per_sample"] == np.mean([len(g.edges) for g in graphs])
    assert len(adjacency) == len(graphs) * SMALL.reconstructions
    assert 0 <= measures["share_of_original_edges"] <= 1 and 0 <= measures["block_separation_auc"] <= 1
    added = top_m_from_points(points, visible, removed, SMALL.reconstructions, CONFIG)
    for v, r, rows in zip(visible, removed, added):
        assert rows.shape == (SMALL.reconstructions, len(r))
        assert not np.isin(rows, pair_keys(v, graphs[0].node_count)).any()     # never a visible edge


def test_block_separation_auc_perfect_and_reversed():
    blocks = np.array([0, 0, 1, 1])
    near = torch.tensor([[0.1, 0.0], [0.11, 0.0], [-0.1, 0.0], [-0.11, 0.0]])
    assert block_separation_auc(near, blocks, CONFIG) == 1.0
    assert block_separation_auc(near, np.array([0, 1, 0, 1]), CONFIG) < 0.5


def test_pilot_script_smoke_and_resume(tmp_path, world):
    """End to end on a tiny run dir (untrained encoder / denoiser): rows, provenance, summary, resume."""
    import importlib.util

    from hypstab.collection.config import collection_config_to_toml
    from hypstab.collection.data import save_collection, split_graphs

    config = replace(CONFIG, run=replace(CONFIG.run, device="cpu"),
                     collection=replace(CONFIG.collection, graphs=6),
                     split=replace(CONFIG.split, train_graphs=2, validation_graphs=3, test_graphs=1),
                     selection=replace(CONFIG.selection, validation_graphs=2),
                     denoiser=replace(CONFIG.denoiser, attention_layers=(1,)))
    run_dir = tmp_path / "run"
    (run_dir / "denoisers").mkdir(parents=True)
    (run_dir / "config.toml").write_text(collection_config_to_toml(config), encoding="utf-8")
    graphs = generate_sbm_collection(config.collection)
    save_collection(run_dir / "collection.npz", graphs, split_graphs(len(graphs), config.split))
    _, encoder, denoiser, _, _ = world
    torch.save(encoder.state_dict(), run_dir / "encoder.pt")
    torch.save(denoiser.state_dict(), run_dir / "denoisers" / "attention_L1_k3.pt")
    pilot_file = tmp_path / "pilot.toml"
    pilot_file.write_text(PILOT_FILE.read_text(encoding="utf-8")
                          .replace("validation_graphs = 10", "validation_graphs = 2")
                          .replace("real_reference_graphs = 10", "real_reference_graphs = 1")
                          .replace("reconstructions = 100", "reconstructions = 3")
                          .replace("t_start = 999", "t_start = 30")
                          .replace("attention_layers = 2", "attention_layers = 1")
                          .replace("k_values = [3, 5]", "k_values = [3]")
                          .replace("current_t_star = 100", "current_t_star = 10"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("pilot_script", REPO_ROOT / "scripts" / "collection_noise_start_pilot.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = script.main(["--run-dir", str(run_dir), "--pilot-config", str(pilot_file)])
    names = {r["row"] for r in rows}
    assert {"A_real_vs_real", "A_complete_decoded", "A_noise_start_network_k3", "A_noise_start_no_network_k3",
            "B_s0_damaged_no_repair", "B_s0_no_diffusion", "B_s0_clamp_only_k3",
            "B_s0_noise_start_network_k3_g0", "B_s0_noise_start_no_network_k3_g0.01",
            "B_s0_current_network_k3_g0", "B_s0_current_no_network_k3_g0.01"} <= names
    out = run_dir / "noise_start_pilot"
    assert (out / "summary.csv").exists() and (out / "provenance_A_k3.json").exists()
    assert (out / "provenance_B_s0_k3.json").exists()
    again = script.main(["--run-dir", str(run_dir), "--pilot-config", str(pilot_file)])   # resumed from rows/
    assert [r["row"] for r in again] == [r["row"] for r in rows]
    pilot_file.write_text(pilot_file.read_text(encoding="utf-8").replace("series = 1", "series = 2"), encoding="utf-8")
    with pytest.raises(SystemExit):
        script.main(["--run-dir", str(run_dir), "--pilot-config", str(pilot_file)])


# ---------------------------------------------------------------- pilot 2

from hypstab.collection.noise_start import frequency_measures, load_frequency_pilot_config, pair_counts  # noqa: E402
from hypstab.collection.repair import candidate_pairs  # noqa: E402

PILOT2_FILE = REPO_ROOT / "configs" / "hypstab" / "noise_start_pilot2.toml"


def test_pilot2_config_loads_and_is_strict(tmp_path):
    pilot, text = load_frequency_pilot_config(PILOT2_FILE, BASE)
    assert pilot.k == 5 and pilot.t_values == (100, 999) and pilot.starts == ("damaged", "centres")
    assert pilot.guidance == (0.0, 0.01, 0.1, 0.3, 1.0) and pilot.frequency_bins == (0, 1, 10, 50, 90)
    bad = tmp_path / "bad.toml"
    for old, new, match in (("series = 1", "series = 1\nextra = 1", "unknown"),
                            ('starts = ["damaged", "centres"]', 'starts = ["noise"]', "starts"),
                            ("frequency_bins = [0, 1, 10, 50, 90]", "frequency_bins = [1, 10]", "frequency_bins"),
                            ("k = 5", "k = 7", "k must")):
        bad.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(PilotConfigError, match=match):
            load_frequency_pilot_config(bad, BASE)


def test_pair_counts_by_hand():
    keys = np.array([3, 7, 9, 12])
    added = np.array([[7, 9], [9, 12], [9, 3]])
    assert pair_counts(added, keys).tolist() == [1, 1, 3, 1]
    with pytest.raises(ValueError):
        pair_counts(np.array([[8]]), keys)


def test_frequency_measures_by_hand(world):
    graphs, _, _, visible, removed = world
    g, v, r = graphs[0], visible[0], removed[0]
    n = g.node_count
    cand = candidate_pairs(v, n)
    is_removed = np.isin(cand[:, 0] * n + cand[:, 1], pair_keys(r, n))
    perfect = np.where(is_removed, 95, 0)                        # removed edges always added, others never
    m = frequency_measures([g], [v], [r], [perfect], (0, 1, 10, 50, 90))
    assert m["frequency_auc"] == 1.0
    assert m["frequency_bins"]["90+"] == dict(pairs=int(is_removed.sum()), share_original=1.0)
    assert m["frequency_bins"]["0-0"]["share_original"] == 0.0 and m["frequency_bins"]["1-9"]["pairs"] == 0
    assert m["frequency_bins"]["1-9"]["share_original"] is None
    flat = frequency_measures([g], [v], [r], [np.zeros(len(cand), dtype=np.int64)], (0, 1, 10, 50, 90))
    assert flat["frequency_auc"] == 0.5
    assert 0.5 < m["reference_block_auc"] < 1.0                   # blocks separate removed edges only partly


def test_pilot2_script_smoke_and_resume(tmp_path, world):
    import importlib.util

    from hypstab.collection.config import collection_config_to_toml
    from hypstab.collection.data import save_collection, split_graphs

    config = replace(CONFIG, run=replace(CONFIG.run, device="cpu"),
                     collection=replace(CONFIG.collection, graphs=6),
                     split=replace(CONFIG.split, train_graphs=2, validation_graphs=3, test_graphs=1),
                     selection=replace(CONFIG.selection, validation_graphs=2),
                     denoiser=replace(CONFIG.denoiser, attention_layers=(1,)))
    run_dir = tmp_path / "run"
    (run_dir / "denoisers").mkdir(parents=True)
    (run_dir / "config.toml").write_text(collection_config_to_toml(config), encoding="utf-8")
    graphs = generate_sbm_collection(config.collection)
    save_collection(run_dir / "collection.npz", graphs, split_graphs(len(graphs), config.split))
    _, encoder, denoiser, _, _ = world
    torch.save(encoder.state_dict(), run_dir / "encoder.pt")
    torch.save(denoiser.state_dict(), run_dir / "denoisers" / "attention_L1_k5.pt")
    pilot_file = tmp_path / "pilot2.toml"
    pilot_file.write_text(PILOT2_FILE.read_text(encoding="utf-8")
                          .replace("validation_graphs = 10", "validation_graphs = 2")
                          .replace("reconstructions = 100", "reconstructions = 3")
                          .replace("attention_layers = 2", "attention_layers = 1")
                          .replace("t_values = [100, 999]", "t_values = [5, 20]")
                          .replace("guidance = [0.0, 0.01, 0.1, 0.3, 1.0]", "guidance = [0.0, 0.3]")
                          .replace("diagnostic_t = 999", "diagnostic_t = 20")
                          .replace("frequency_bins = [0, 1, 10, 50, 90]", "frequency_bins = [0, 1, 2]"),
                          encoding="utf-8")
    spec = importlib.util.spec_from_file_location("pilot2", REPO_ROOT / "scripts" / "collection_noise_start_pilot2.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rows = script.main(["--run-dir", str(run_dir), "--pilot-config", str(pilot_file)])
    names = [r["row"] for r in rows]
    assert len(names) == 1 + 4 + 2 * 2 * 2 * 2 + 2
    assert "s0_centres_t20_g0.3_network" in names and "s0_damaged_t5_g0_no_network" in names
    assert "s0_DIAGNOSTIC_complete_frame_centres_t20_g0_network" in names
    out = run_dir / "noise_start_pilot2"
    with np.load(out / "counts" / "s0_centres_t20_g0_network.npz") as data:
        assert data["counts"].max() <= 3 and len(data["offsets"]) == 3
        assert data["counts"].sum() == 3 * sum(r["removed_per_graph"] for r in rows[:1]) * 2
    # without network, damaged start, guidance 0 = stage A's guidance_only rule; the same noise for both starts
    by = {r["row"]: r for r in rows}
    assert by["s0_no_diffusion"]["diversity_mean_jaccard"] == 1.0
    assert (out / "provenance_s0_damaged.json").exists() and (out / "provenance_s0_complete.json").exists()
    assert (out / "summary.csv").exists()
    again = script.main(["--run-dir", str(run_dir), "--pilot-config", str(pilot_file)])
    assert [r["row"] for r in again] == names
