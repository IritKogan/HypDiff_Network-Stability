"""HepTh conditional diffusion from noise (hepth_conditional.py, scripts/hepth_conditional.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tomllib

import numpy as np
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection import hepth_conditional as HC
from hypstab.collection import hepth_diffusion as HD
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_diffusion import PILOT, SCRIPT, _run, parts_of, pilot_config, setup  # noqa: F401
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

COND, COMBINED, RANK = (PILOT.with_name(n) for n in ("hepth_conditional.toml", "hepth_direct_combined.toml", "hepth_direct_rank.toml"))
CSCRIPT = SCRIPT.with_name("hepth_conditional.py")
QUIET = lambda m: None                                                          # noqa: E731
T = 40


def config(**sections):
    raw = tomllib.loads(COND.read_text())
    small = {"denoiser": {"width": 16, "layers": 2, "max_epochs": 3, "patience": 3, "batch_max_nodes": 400},
             "diffusion": {"timesteps": T}, "epoch_choice": {"chain_steps": 5, "check_epochs": [0, 1]},
             "diagnostics": {"steps": [39, 20, 5, 0], "t_ranges": [0, 10, 40]}, "comparison": {"bootstrap_samples": 50}}
    for extra in (small, sections):
        for name, values in extra.items():
            raw[name].update(values)
    return HC.conditional_config_from_dict(raw)


def batch(setup, cfg, examples, idx, target=False):  # noqa: F811
    base, _, _, model = setup
    parts = parts_of(model, examples, cfg, base)
    lat = HD.batch_latents(model, examples, idx, parts, base, "cpu", with_target=target)
    return parts, lat, HD.visible_block_adjacency(examples, idx, lat.offsets, "cpu")


def test_config_matches_the_direct_model_and_rejects_bad_values(setup):  # noqa: F811
    cfg, direct = HC.load_conditional_config(COND), HD.load_pilot_config(COMBINED)
    assert cfg.communities == direct.communities and cfg.denoiser == direct.denoiser
    assert cfg.model.mse_weight == direct.model.mse_weight == 10 and cfg.diffusion.timesteps == direct.diffusion.timesteps
    assert (cfg.examples.train_max_centres_per_damage, cfg.examples.val_max_centres_per_damage) == (
        direct.examples.train_max_centres_per_damage, direct.examples.val_max_centres_per_damage)
    cfg.check_against(H.load_hepth_config(CONFIG))
    assert HC.conditional_config_from_dict(tomllib.loads(HD.pilot_config_to_toml(cfg))) == cfg
    a, s = HC.at(HC.schedule_of(cfg, 1.0), 999)
    assert a == pytest.approx(0.00635, abs=1e-5) and s == pytest.approx(1.0, abs=1e-4)
    for bad in ({"diffusion": {"radial_delta": 0.4}}, {"model": {"mse_weight": 0.0}}, {"model": {"loss": "x0_mse"}},
                {"diagnostics": {"steps": [5, 0]}}, {"diagnostics": {"t_ranges": [0, 10]}}, {"epoch_choice": {"chain_steps": 41}},
                {"sampling": {"extra_noise_seeds": [20261230]}}, {"communities": {"rules": ["fixed", "per_size_capped"]}}):
        with pytest.raises(ConfigError):
            config(**bad)


def test_noise_reaches_every_coordinate_and_is_folded_only_where_a_sign_exists():
    e = torch.randn(20000, 3, generator=torch.Generator().manual_seed(0))
    n = HC.shape_noise(e, torch.tensor([1.0, -1.0, 0.0]).expand_as(e))
    assert (n[:, 0] >= 0).all() and (n[:, 1] <= 0).all() and torch.equal(n[:, 2], e[:, 2])
    assert float(n[:, 0].var()) == pytest.approx(HC.FOLDED_VARIANCE, abs=0.02) and float(n[:, 2].var()) == pytest.approx(1, abs=0.04)


def test_start_noise_depends_on_the_example_and_the_seed_not_on_the_batch(setup):  # noqa: F811
    _, _, val, _ = setup
    cfg = config()
    _, both, _ = batch(setup, cfg, val, [0, 1])
    _, second, _ = batch(setup, cfg, val, [1])
    n = HC.start_noise(val, [0, 1], both, 7)
    assert torch.equal(n[both.offsets[1]:], HC.start_noise(val, [1], second, 7))
    assert not torch.equal(n, HC.start_noise(val, [0, 1], both, 8))


def test_chain_steps():
    assert HC.chain_steps(1000, 1000) == list(range(999, -1, -1))
    assert HC.chain_steps(1000, 10) == [999, 888, 777, 666, 555, 444, 333, 222, 111, 0] and HC.chain_steps(40, 1) == [39]
    with pytest.raises(ValueError):
        HC.chain_steps(40, 41)


def test_chain_starts_from_noise_alone_and_follows_ddim(setup):  # noqa: F811
    _, _, val, _ = setup
    cfg = config()
    schedule = HC.schedule_of(cfg, 1.0)
    _, lat, adj = batch(setup, cfg, val, [0])
    noise, seen = HC.start_noise(val, [0], lat, 1), []

    def net(x_t, c0, t, adjacency):
        seen.append((x_t.clone(), float(t[0])))
        return 0.5 * x_t + c0

    final, first, kept = HC.reverse_chain(net, lat, adj, noise, schedule, [39, 10, 0], keep=(10,))
    s39 = schedule.noise[39]
    assert torch.allclose(seen[0][0], s39 * noise) and [t for _, t in seen] == pytest.approx([39 / 40, 10 / 40, 0])
    x39 = s39 * noise
    h39 = 0.5 * x39 + lat.c0
    x10 = schedule.signal[10] * h39 + schedule.noise[10] * (x39 - schedule.signal[39] * h39) / s39
    assert torch.allclose(first, h39) and torch.allclose(kept[10][0], x10.float(), atol=1e-5)
    h10 = 0.5 * x10 + lat.c0
    x0 = schedule.signal[0] * h10 + schedule.noise[0] * (x10 - schedule.signal[10] * h10) / schedule.noise[10]
    assert torch.allclose(final, (0.5 * x0 + lat.c0).float(), atol=1e-4)
    _, with_target, _ = batch(setup, cfg, val, [0], target=True)
    with pytest.raises(ValueError, match="target"):
        HC.reverse_chain(net, with_target, adj, noise, schedule, [39, 0])


def test_untrained_network_gives_the_encoder_for_every_number_of_steps(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = config()
    net = HD.build_denoiser(base.encoder.dim, cfg)
    out = HC.conditional_pass(net, model, val, parts_of(model, val, cfg, base), cfg, base, "cpu", 1, log=QUIET)
    assert set(out) == set(HC.METHODS)
    for method in ("cond_diffusion", "cond_one_step", "cond_model_sized_random_direction"):
        for a, b in zip(out[method][0], HE.model_scores(model, val, base, "cpu", 400)):
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
        assert all(i["correction_ms_all"] == 0 for i in out[method][1])


def test_sampling_never_reads_the_hidden_edges(setup, monkeypatch):  # noqa: F811
    base, _, val, model = setup
    cfg = config()
    parts = parts_of(model, val, cfg, base)
    net = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(net.output.weight, std=0.1)
    expected = HC.conditional_pass(net, model, val, parts, cfg, base, "cpu", 1, log=QUIET)
    real = HD.encode_examples

    def visible_only(*args, with_removed=False, **kwargs):
        assert not with_removed, "sampling read the hidden edges"
        return real(*args, with_removed=with_removed, **kwargs)

    monkeypatch.setattr(HD, "encode_examples", visible_only)
    import dataclasses
    blind = [dataclasses.replace(e, removed_keys=e.removed_keys[:0],
                                 ex=dataclasses.replace(e.ex, label=np.zeros_like(e.ex.label))) for e in val]
    got = HC.conditional_pass(net, model, blind, parts, cfg, base, "cpu", 1, log=QUIET)
    for method in HC.METHODS:
        for a, b in zip(expected[method][0], got[method][0]):
            np.testing.assert_array_equal(a, b)


def test_partial_corrections_and_the_model_sized_random_direction(setup):  # noqa: F811
    _, _, val, _ = setup
    cfg, idx = config(), [0, 1]
    _, lat, _ = batch(setup, cfg, val, idx)
    x = lat.c0 + torch.randn(lat.c0.shape, generator=torch.Generator().manual_seed(0))
    centres = [int(lat.offsets[j]) + val[i].ex.centre_local for j, i in enumerate(idx)]
    others = [r for r in range(len(x)) if r not in centres]
    a, b = HC.only_on(x, lat, val, idx, True), HC.only_on(x, lat, val, idx, False)
    assert torch.equal(a[centres], x[centres]) and torch.equal(a[others], lat.c0[others])
    assert torch.equal(b[centres], lat.c0[centres]) and torch.equal(b[others], x[others])
    r = HC.model_sized_random_direction(x, lat, HC.normal_per_example(val, idx, lat, 3, HC.DIRECTION_STREAM))
    assert torch.allclose((r - lat.c0).norm(dim=1), (x - lat.c0).norm(dim=1), rtol=1e-4)
    assert not torch.allclose(r, x)


def test_training_loss_by_hand(setup):  # noqa: F811
    base, train, _, model = setup
    cfg = config()
    use = [e for e in train if HD.rankable(e)][:4]
    idx = [0, 1, 2, 3]
    parts, lat, adj = batch(setup, cfg, use, idx, target=True)
    net, schedule = HD.build_denoiser(base.encoder.dim, cfg), HC.schedule_of(cfg, base.geometry.curvature)
    torch.nn.init.normal_(net.output.weight, std=0.1)
    loss, records = HC.training_loss(net, model, use, idx, parts, cfg, base, schedule, np.random.default_rng(3),
                                     torch.Generator().manual_seed(4), "cpu")
    t = np.random.default_rng(3).integers(0, T, size=4)
    noise = HC.shape_noise(torch.randn(lat.x0.shape, generator=torch.Generator().manual_seed(4)), lat.signs)
    tn = torch.as_tensor(np.repeat(t, np.diff(lat.offsets)))
    x_t = torch.as_tensor(schedule.signal[tn])[:, None].float() * lat.x0 + torch.as_tensor(schedule.noise[tn])[:, None].float() * noise
    pred = net(x_t, lat.c0, tn.float() / T, adj)
    logits = HD.batch_logits(HD.to_ball(pred, lat, base), model, use, idx, lat.offsets)
    rank = np.mean([float(HD.example_ranking_loss(s, use[i].ex.label)) for s, i in zip(logits, idx)])
    mse = float(((pred - lat.x0) ** 2).mean())
    assert float(loss.detach()) == pytest.approx(rank + 10 * mse, rel=1e-5)
    assert [r["t"] for r in records] == t.tolist() and np.mean([r["rank"] for r in records]) == pytest.approx(rank, rel=1e-5)
    c = int(lat.offsets[2]) + use[2].ex.centre_local
    assert records[2]["mse_centre"] == pytest.approx(float(((pred - lat.x0)[c] ** 2).mean()), rel=1e-4)
    ranges = HC.by_t_range([{"t": 3, "rank": 1, "mse_all": 2, "mse_centre": 3}, {"t": 9, "rank": 3, "mse_all": 4, "mse_centre": 5}],
                           (0, 10, 40))
    assert ranges["train_rank_t0_9"] == 2 and ranges["train_mse_centre_t0_9"] == 4 and math.isnan(ranges["train_rank_t10_39"])


def test_training_starts_as_the_direct_model_chooses_by_the_short_chain_and_resumes(setup, tmp_path):  # noqa: F811
    base, train, val, model = setup
    cfg = config(denoiser={"max_epochs": 5, "patience": 5, "learning_rate": 0.003})
    tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)
    net, hist = HC.train_conditional(model, train, tp, val, vp, cfg, base, "cpu", QUIET, snapshot_dir=tmp_path)
    h = hist["history"]
    losses = [x["val_chain_loss"] for x in h]
    assert hist["best_epoch"] == int(np.argmin(losses)) and "5-step chain from noise" in hist["epoch_selected_by"]
    assert losses == pytest.approx([x["val_chain_rank"] + 10 * x["val_chain_mse_all"] for x in h])
    schedule = HC.schedule_of(cfg, base.geometry.curvature)
    assert HC.chain_validation(net, model, val, vp, cfg, base, schedule, "cpu", 5)["loss"] == pytest.approx(min(losses), rel=1e-5)
    assert (tmp_path / "snapshot_epoch_0.pt").exists() and (tmp_path / "snapshot_epoch_1.pt").exists()
    import dataclasses
    frozen = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, learning_rate=1e-30, max_epochs=1))
    a, _ = HC.train_conditional(model, train, tp, val, vp, frozen, base, "cpu", QUIET)
    direct = pilot_config(model={"kind": "direct", "direct_t": 999, "loss": "ranking_plus_mse", "mse_weight": 10.0},
                          denoiser={"width": 16, "layers": 2, "max_epochs": 1, "patience": 1, "batch_max_nodes": 400, "learning_rate": 1e-30,
                                    "seed": cfg.denoiser.seed})
    b, _ = HD.train_denoiser(model, train, tp, val, vp, "fixed", direct, base, "cpu", QUIET)
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.allclose(x, y, atol=1e-20)
    ck = tmp_path / "ck.pt"
    for epochs, resume in ((2, False), (5, True)):
        part = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=epochs))
        _, again = HC.train_conditional(model, train, tp, val, vp, part, base, "cpu", QUIET, ck, resume)
    assert [x["val_chain_loss"] for x in again["history"]] == pytest.approx(losses, rel=1e-4)


@pytest.mark.parametrize("best", [0, 2])
def test_patience_allows_that_many_epochs_without_improvement_as_the_direct_model(setup, monkeypatch, tmp_path, best):  # noqa: F811
    base, train, val, model = setup
    train = [e for e in train if HD.rankable(e)][:3]
    cfg = config(denoiser={"max_epochs": 12, "patience": 3})
    tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)
    losses = [5.0 - e if e <= best else 9.0 for e in range(12)]                # lowest at ``best``, never better again
    count = iter(losses)
    fake = lambda *a: {"loss": next(count), "rank": 1.0, "mse_all": 1.0, "mse_centre": 1.0, "recovery_realised": 0.0,       # noqa: E731
                       "recovery_expected": 0.0}
    monkeypatch.setattr(HC, "chain_validation", fake)
    ck = tmp_path / "ck.pt"
    _, hist = HC.train_conditional(model, train, tp, val, vp, cfg, base, "cpu", QUIET, ck)
    assert hist["best_epoch"] == best and hist["epochs_run"] == best + 1 + 3 and hist["early_stopped"]
    _, again = HC.train_conditional(model, train, tp, val, vp, cfg, base, "cpu", QUIET, ck, True)      # nothing more after a resume
    assert again["epochs_run"] == hist["epochs_run"]

    count_direct = iter(losses)
    monkeypatch.setattr(HD, "validation_metrics", lambda *a: {f"val_{k}_{n}": next(count_direct) if (k, n) == ("loss", "all") else 1.0
                                                              for k in ("loss", "identity", "correction") for n in HD.NODE_SETS})
    direct = pilot_config(model={"kind": "direct", "direct_t": 999, "loss": "x0_mse", "mse_weight": 0.0},
                          denoiser={"max_epochs": 12, "patience": 3})
    _, reference = HD.train_denoiser(model, train, tp, val, vp, "fixed", direct, base, "cpu", QUIET)
    assert len(reference["history"]) == hist["epochs_run"]
    if best == 0:                                                              # the projection's earliest stop is the real one
        cost = HC.cost_report([1.0], {}, {}, {}, cfg, False)
        assert cost["projection_full_run"]["epochs_from"] == hist["epochs_run"]


def test_training_lowers_the_chain_loss_below_the_untrained_network(setup):  # noqa: F811
    base, train, _, model = setup
    cfg = config(denoiser={"max_epochs": 40, "patience": 40, "width": 32, "learning_rate": 0.005})
    parts = parts_of(model, train, cfg, base)
    _, hist = HC.train_conditional(model, train, parts, train, parts, cfg, base, "cpu", QUIET)
    start = HC.chain_validation(HD.build_denoiser(base.encoder.dim, cfg), model, train, parts, cfg, base,
                                HC.schedule_of(cfg, base.geometry.curvature), "cpu", 5)["loss"]
    assert hist["best_val_loss"] < 0.98 * start


def test_epoch_check_compares_the_order_and_changes_nothing(setup, monkeypatch):  # noqa: F811
    base, _, val, model = setup
    cfg = config()
    table = {(0, 5): (3.0, .1), (0, T): (3.1, .1), (1, 5): (2.0, .2), (1, T): (2.9, .3), (2, 5): (1.0, .3), (2, T): (2.95, .2)}
    order = iter([(e, c) for e in (0, 1, 2) for c in (5, T)])
    monkeypatch.setattr(HC, "chain_validation", lambda *a: dict(zip(("loss", "recovery_realised"), table[next(order)])))
    state = HD.build_denoiser(base.encoder.dim, cfg).state_dict()
    out = HC.epoch_check({2: state, 0: state, 1: state}, model, val, None, cfg, base, "cpu", QUIET)
    none = {"tied_in_short_only": 0, "tied_in_full_only": 0, "tied_in_both": 0}
    assert out["pairs"] == 3 and out["short_loss_vs_full_loss"] == {"same_order": 2, "opposite_order": 1, **none}
    assert out["short_loss_vs_full_recovery"] == {"same_order": 2, "opposite_order": 1, **none}
    assert out["best_among_checked_epochs"] == {"short_loss": 2, "full_loss": 1, "full_recovery": 1}


def test_epoch_check_never_counts_a_tie_as_agreement(setup, monkeypatch):  # noqa: F811
    base, _, val, model = setup
    cfg = config()
    # the short chain cannot tell any epoch apart; the full one orders 0 and 1 and ties 1 and 2
    table = iter([(1.0, .1), (3.0, .1), (1.0, .1), (2.0, .2), (1.0, .1), (2.0, .2)])
    monkeypatch.setattr(HC, "chain_validation", lambda *a: dict(zip(("loss", "recovery_realised"), next(table))))
    state = HD.build_denoiser(base.encoder.dim, cfg).state_dict()
    out = HC.epoch_check(dict.fromkeys((0, 1, 2), state), model, val, None, cfg, base, "cpu", QUIET)["short_loss_vs_full_loss"]
    assert out == {"same_order": 0, "opposite_order": 0, "tied_in_short_only": 2, "tied_in_full_only": 0, "tied_in_both": 1}


def test_cost_separates_the_measurement_from_the_projection():
    import dataclasses
    cfg = config(denoiser={"patience": 20, "max_epochs": 3})
    evaluation, extras = {"validation__conditional": 1800.0, "holdout__conditional": 1800.0}, {"epoch_check": 3600.0}
    gpu = {"allocated_mb": 100.0, "reserved_mb": 2048.0, "device_used_mb_sampled": 3000.0, "rss_mb": 1.0}
    out = HC.cost_report([30.0, 10.0, 20.0], evaluation, extras, gpu, cfg, False)
    assert out["measured"]["mean_seconds_per_epoch"] == 20 and out["measured"]["counted_hours"] == pytest.approx(1 + 60 / 3600)
    assert out["measured"]["not_counted_extras_hours"] == {"epoch_check": 1.0}
    p = out["projection_full_run"]
    assert (p["epochs_from"], p["epochs_to"]) == (21, 200)
    assert p["hours_from"] == pytest.approx(1 + 420 / 3600) and p["hours_to"] == pytest.approx(1 + 4000 / 3600)
    assert out["time"] == "within the limit" and out["gpu_memory"] == "within the limit"
    # three short epochs fit easily, but 200 of them do not: the verdict is about the full run
    slow = HC.cost_report([200.0] * 3, evaluation, {}, gpu, cfg, False)
    assert slow["measured"]["counted_hours"] < 4 and slow["time"] == "depends on early stopping"
    assert HC.cost_report([900.0] * 3, evaluation, {}, gpu, cfg, False)["time"] == "outside the limit"
    assert HC.cost_report([1.0], evaluation, {}, {**gpu, "device_used_mb_sampled": 6000.0}, cfg, False)["gpu_memory"] == "outside the limit"
    cpu = HC.cost_report([1.0], evaluation, {}, {"reserved_mb": None, "device_used_mb_sampled": None, "rss_mb": 5.0}, cfg, False)
    assert cpu["gpu_memory"] == "not measured"
    smoke = HC.cost_report([1.0], evaluation, {}, gpu, cfg, True)
    assert smoke["projection_full_run"] is None and "smoke" in smoke["time"]
    full = HC.load_conditional_config(COND)
    assert full.limits.full_run_epochs == full.denoiser.max_epochs == 200
    assert dataclasses.asdict(full.limits)["gpu_gb"] == 5.0


def test_peaks_measured_before_an_interruption_survive_the_resume(setup, tmp_path):  # noqa: F811
    import dataclasses
    assert HC.merge_peaks({"a": 3.0, "b": None}, {"a": 2.0, "b": None, "c": 1.0}) == {"a": 3.0, "b": None, "c": 1.0}
    base, train, val, model = setup
    cfg = config()
    tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)

    class FakeMeter:
        def __init__(self, value):
            self.value, self.peak = value, {"reserved_mb": None}

        def merge(self, other):
            self.peak = HC.merge_peaks(self.peak, other)

        def sample(self):
            self.merge({"reserved_mb": self.value})

    before, after, ck = FakeMeter(900.0), FakeMeter(100.0), tmp_path / "ck.pt"
    for meter, epochs, resume in ((before, 1, False), (after, 3, True)):
        part = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=epochs))
        HC.train_conditional(model, train, tp, val, vp, part, base, "cpu", QUIET, ck, resume, None, meter)
    assert after.peak == {"reserved_mb": 900.0}


def test_step_diagnostics(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = config()
    parts = parts_of(model, val, cfg, base)
    net, schedule = HD.build_denoiser(base.encoder.dim, cfg), HC.schedule_of(cfg, base.geometry.curvature)
    torch.nn.init.normal_(net.output.weight, std=0.2)
    diag = HC.StepDiagnostics(cfg, base, schedule)
    scores = HC.conditional_pass(net, model, val, parts, cfg, base, "cpu", 1, True, diag, QUIET)
    out = diag.finish()
    primary = [e for e in val if e.level == cfg.sampling.selection_level]
    assert len(out["start"]) == len(primary)
    rows = {(r["step"], r["source"], r["attack"]): r for r in out["steps"]}
    assert len(rows) == 4 * 3 * len({e.attack for e in primary})
    for (step, source, _), r in rows.items():
        if source == "target":                                                # a training state: no gap, right side everywhere
            assert r["gap_rms_all"] == 0 and r["wrong_side_share_all"] == 0
        for part in HD.NODE_SETS:
            assert r[f"x0_mse_{part}"] >= 0 and 0 <= r[f"wrong_side_share_{part}"] <= 1
    # the last step of the own chain IS the result, the first one the one-step prediction
    ev = {m: HE.evaluate(val, scores[m][0], base.encoder_training.tie_seed, m) for m in ("cond_diffusion", "cond_one_step")}
    for step, method in ((0, "cond_diffusion"), (39, "cond_one_step")):
        for attack in {e.attack for e in primary}:
            mine = [r for r in ev[method] if r["attack"] == attack and r["level"] == cfg.sampling.selection_level]
            assert rows[step, "own", attack]["recovery_realised"] == pytest.approx(
                sum(r["realised_hits"] for r in mine) / sum(r["m"] for r in mine))
    # residual signal of the first step by hand
    i = next(i for i, e in enumerate(val) if e.level == cfg.sampling.selection_level)
    _, lat, _ = batch(setup, cfg, val, [i], target=True)
    a, s = HC.at(schedule, T - 1)
    v = torch.where(lat.signs != 0, HC.FOLDED_VARIANCE, 1.0)
    assert out["start"][0]["answer_signal_all"] == pytest.approx(float((a * a * (lat.x0 - lat.c0) ** 2 / (s * s * v)).sum()), rel=1e-3)
    check = out["start_check"]
    assert set(check["first_prediction_repairs_different_from_pure_noise_start"]) == {"target", "condition"}
    assert check["limit"] == 0.05 and isinstance(check["exceeds_limit"], bool)


def _block(diff, low, high):
    return {"realised": {"difference": diff, "window": {"low": low, "high": high}, "windows_a_higher": 3, "windows": 6}}


def test_reading_one_seed_is_screening_not_a_conclusion():
    read = lambda *x: HC.describe_difference(_block(*x), 0.01)["observed"]                              # noqa: E731
    assert read(0.02, 0.001, 0.04) == "above_zero" and read(0.02, -0.01, 0.04) == "within_practical_margin"
    assert read(-0.01, -0.03, 0.01) == "within_practical_margin" and read(-0.011, -0.03, 0.01) == "below_practical_margin"
    both = {"random|0.3": _block(0.0, -0.02, 0.02), "medium_degree|0.3": _block(-0.005, -0.02, 0.01),
            "random|0.1": _block(-0.5, -0.6, -0.4)}
    out = HC.screening(both, 0.3, 0.01)
    assert out["run_more_seeds"] and "not a conclusion" in out["meaning"]
    assert not HC.screening({**both, "random|0.3": _block(-0.02, -0.03, -0.01)}, 0.3, 0.01)["run_more_seeds"]
    with pytest.raises(ValueError, match="both attacks"):
        HC.screening({"random|0.3": both["random|0.3"]}, 0.3, 0.01)


def test_script_smoke_references_and_resume(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc = _run(SCRIPT.with_name("hepth_encoder.py"), [
        "--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
        *[a for s in (f"data.expected_papers={papers}", f"data.expected_rows={rows}", "encoder.max_epochs=1", "encoder.dim=16",
                      "split.train_share=0.6", "split.validation_share=0.2", "encoder_training.train_first_year=1995",
                      "encoder_training.max_centres_per_damage=5", "encoder_training.val_max_centres_per_damage=5",
                      "encoder_training.val_series=1", "encoder_training.holdout_val_series=1", "features.pe_dim=2", "run.device='cpu'")
          for a in ("--set", s)]])
    assert enc.returncode == 0, enc.stderr[-2000:]
    shared = ["--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--set", "denoiser.width=16", "--set",
              "denoiser.layers=2", "--set", "examples.train_max_centres_per_damage=5", "--set", "examples.val_max_centres_per_damage=5"]
    for conf, name, more in ((COMBINED, "combined", []), (RANK, "rank", []), (COMBINED, "other_seed", ["--set", "denoiser.seed=5"])):
        done = _run(SCRIPT, ["--config", str(conf), "--run-dir", str(tmp_path / name), *shared, *more])
        assert done.returncode == 0, done.stderr[-3000:]
    own = ["--config", str(COND), *shared, "--set", f"diffusion.timesteps={T}", "--set", "diagnostics.steps=[39, 20, 0]", "--set",
           "diagnostics.t_ranges=[0, 10, 40]", "--set", "epoch_choice.chain_steps=5", "--set", "comparison.bootstrap_samples=50"]
    refs = ["--reference-run", str(tmp_path / "combined"), "--reference-run", str(tmp_path / "rank")]
    go = lambda name, *more: _run(CSCRIPT, [*own, "--run-dir", str(tmp_path / name), *more])                # noqa: E731
    assert "primary comparison needs" in go("no1").stderr
    assert "[denoiser] differs" in go("no2", "--reference-run", str(tmp_path / "other_seed")).stderr
    assert "two runs of direct_combined" in go("no3", *refs[:2], *refs[:2]).stderr
    full = [a for a in own if a != "--smoke"]                                  # a full run refuses smoke references
    refused = _run(CSCRIPT, [*full, "--run-dir", str(tmp_path / "no4"), *refs])
    assert refused.returncode != 0 and "is a smoke run; a full run must be compared" in refused.stderr
    for name in ("combined", "rank"):                                          # a smoke run accepts full ones
        info = json.loads((tmp_path / name / "run_info.json").read_text())
        (tmp_path / name / "run_info.json").write_text(json.dumps({**info, "smoke": False}))
    done = go("cond", *refs)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    for tag in ("START CHECK", "NOISE SEED", "EPOCH CHECK", "COST", "SCREENING after one seed", "STEP   39 from own", "done ->"):
        assert tag in done.stdout, tag
    import pandas as pd
    run = tmp_path / "cond"
    expected = {"encoder", "adamic_adar", "random", "oracle_target", *HC.METHODS, "direct_rank", "direct_rank_centre_only",
                "direct_rank_others_only", "direct_combined", "direct_combined_centre_only", "direct_combined_others_only"}
    for name in ("evaluation", "evaluation_holdout"):
        table = pd.read_csv(run / f"{name}.csv")
        assert set(table["method"]) == expected and table.groupby("method").size().nunique() == 1
        for other, theirs, here in (("combined", "direct_combined|fixed", "direct_combined"), ("rank", "direct_rank|fixed", "direct_rank"),
                                    ("rank", "encoder", "encoder"), ("rank", "adamic_adar", "adamic_adar"), ("rank", "random", "random")):
            old = pd.read_csv(tmp_path / other / f"{name}.csv")                # the references reproduce their own runs
            a, b = old[old.method == theirs], table[table.method == here]
            assert len(a) and a[["centre", "realised_hits"]].values.tolist() == b[["centre", "realised_hits"]].values.tolist()
    prints = [pd.read_csv(tmp_path / n / "example_fingerprints.csv") for n in ("cond", "combined")]
    pd.testing.assert_frame_equal(*prints)
    summary = json.loads((run / "summary.json").read_text())
    assert "cond_diffusion minus direct_combined" in summary["paired_bootstrap"]["validation"]
    assert set(summary["screening_after_one_seed"]["per_attack"]) == set(H.ATTACKS)
    cost = summary["cost"]
    assert cost["gpu_memory"] == "not measured" and cost["projection_full_run"] is None and cost["peaks"]["rss_mb"] > 0
    assert "validation__conditional" in cost["measured"]["evaluation_seconds"]
    assert set(cost["measured"]["not_counted_extras_hours"]) == {"epoch_check", "validation_primary__noise_20261231",
                                                                 "validation_primary__noise_20261232"}
    assert len(summary["noise_seeds"]) == 6 and [r["epoch"] for r in summary["epoch_check"]["table"]] == [0, 1]
    assert {"train_mse_centre_t0_9", "val_chain_loss", "val_chain_mse_centre"} <= set(pd.read_csv(run / "history.csv").columns)
    for name in ("step_diagnostics", "start_signal", "noise_seeds", "epoch_check", "pe", "communities"):
        assert len(pd.read_csv(run / f"{name}.csv"))
    assert all(not r["smoke"] for r in summary["reference_runs"].values())
    compare = _run(SCRIPT.with_name("hepth_compare_runs.py"), ["--run-a", str(run), "--run-b", str(tmp_path / "other_seed"), "--output",
                                                               str(tmp_path / "cmp.json")])
    assert compare.returncode == 0 and "different training seeds" in compare.stdout, compare.stderr[-2000:]

    (run / "summary.json").unlink()
    (run / "eval_parts" / "holdout__conditional.pt").unlink()
    assert "--reference-run differs" in go("cond", *refs[:2], "--resume").stderr
    assert "config differs" in go("cond", *refs, "--resume", "--set", "sampling.noise_seed=1").stderr
    again = go("cond", *refs, "--resume")
    assert again.returncode == 0 and "loaded from validation__conditional.pt" in again.stdout, again.stderr[-3000:]
    second = json.loads((run / "summary.json").read_text())
    assert second["paired_bootstrap"] == summary["paired_bootstrap"] and second["seconds"]["training"] == summary["seconds"]["training"]
