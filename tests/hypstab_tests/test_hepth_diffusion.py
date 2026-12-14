"""HepTh conditional diffusion pilot (hypstab/collection/hepth_diffusion.py, scripts/hepth_diffusion.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection import hepth_diffusion as HD
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError
from hypstab.training.autoencoder import build_autoencoder

from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic, small_config, synthetic_citations

PILOT = Path(__file__).resolve().parents[2] / "configs" / "hypstab" / "hepth_diffusion.toml"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "hepth_diffusion.py"


def pilot_config(**sections):
    import tomllib
    raw = tomllib.loads(PILOT.read_text(encoding="utf-8"))
    raw["denoiser"].update({"width": 16, "layers": 2, "max_epochs": 3, "patience": 3, "batch_max_nodes": 400})
    raw["examples"].update({"train_max_centres_per_damage": 6, "val_max_centres_per_damage": 6})
    raw["sampling"]["t_stars"] = [5, 20]
    raw["communities"]["max_iter"] = 50
    for name, values in sections.items():
        raw[name].update(values)
    return HD.pilot_config_from_dict(raw)


@pytest.fixture(scope="module")
def setup():
    cit = synthetic_citations()
    base = small_config()
    split = H.chronological_split(cit.month, base.split)
    train, _ = HE.build_examples(cit, split, base, "train")
    val, _ = HE.build_examples(cit, split, base, "validation")
    torch.manual_seed(0)
    model = build_autoencoder(train[0].features.shape[1], base)
    model.eval()
    return base, train, val, model


def parts_of(model, examples, cfg, base, rule="fixed", cache=None):
    return HD.ensure_partitions(model, examples, rule, cfg, base, "enc", cache or HD.CommunityCache(None), "cpu",
                                log=lambda m: None)


def test_config_file_loads_and_checks():
    cfg = HD.load_pilot_config(PILOT)
    assert cfg.communities.max_iter == 300 and cfg.communities.accepted_failures == ()
    assert "accepted_failures" not in cfg.communities.settings() and "max_iter" in cfg.communities.settings()
    assert cfg.oracle_check.level == 0.3 and cfg.oracle_check.centres_per_damage == 10
    cfg.check_against(H.load_hepth_config(CONFIG))
    with pytest.raises(ConfigError):
        pilot_config(sampling={"t_stars": [1000]})
    with pytest.raises(ConfigError):
        pilot_config(denoiser={"output": "other"})
    with pytest.raises(ConfigError):
        pilot_config(sampling={"selection_level": 0.25}).check_against(H.load_hepth_config(CONFIG))
    assert HD.pilot_config_from_dict(__import__("tomllib").loads(HD.pilot_config_to_toml(cfg))) == cfg


def test_k_never_exceeds_distinct_points():
    sec = pilot_config().communities
    assert HD.community_k(10, 2, "fixed", sec) == 2
    assert HD.community_k(10, 10, "fixed", sec) == 3
    assert HD.community_k(400, 7, "per_size_capped", sec) == 7
    pts = torch.tensor([[0.1, 0.0]] * 5 + [[0.0, 0.2]] * 5 + [[-0.3, 0.1]], dtype=torch.float64)
    p = HD.partition(pts, "per_size_capped", dataclasses.replace(sec, per_size=1, cap=20), seed=1, curvature=1.0)
    assert p.distinct_points == 3 and p.k == 3 and p.k_rule == 11 and p.empty == 0 and p.ok


def test_cache_key_is_specific_to_example_encoder_and_settings(setup):
    base, train, val, model = setup
    sec = pilot_config().communities
    e = train[0]
    key = HD.cache_key(e, "fixed", sec, base, "enc")
    assert key == HD.cache_key(e, "fixed", sec, base, "enc")
    assert key != HD.cache_key(train[1], "fixed", sec, base, "enc")
    assert key != HD.cache_key(e, "per_size_capped", sec, base, "enc")
    assert key != HD.cache_key(e, "fixed", sec, base, "other encoder")
    assert key != HD.cache_key(e, "fixed", dataclasses.replace(sec, max_iter=7), base, "enc")
    assert key != HD.cache_key(e, "fixed", dataclasses.replace(sec, seed=1), base, "enc")
    assert key == HD.cache_key(e, "fixed", dataclasses.replace(sec, accepted_failures=("x",)), base, "enc")
    changed = dataclasses.replace(e, ex=dataclasses.replace(e.ex, edges=e.ex.edges[1:]))   # same identity, other damage
    assert key != HD.cache_key(changed, "fixed", sec, base, "enc")
    assert key != HD.cache_key(e, "fixed", sec, dataclasses.replace(base, damage=dataclasses.replace(base.damage, seed=5)),
                               "enc")


def test_failure_stops_at_once_and_only_the_checked_example_is_accepted(setup, tmp_path, monkeypatch):
    base, train, val, model = setup
    cfg = pilot_config(communities={"max_iter": 1, "rules": ["per_size_capped"], "per_size": 2})
    big = sorted(range(len(train)), key=lambda i: -len(train[i].ex.nodes))[:3]
    examples = [train[i] for i in big]
    cache = HD.CommunityCache(tmp_path / "c.pt")
    real = HD.partition
    calls = []
    monkeypatch.setattr(HD, "partition", lambda *a, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(HD.CommunityFailure) as failure:
        parts_of(model, examples, cfg, base, "per_size_capped", cache)
    assert len(calls) == 1                                                 # stopped right after the first problem
    first_key = failure.value.details["cache_key"]
    assert failure.value.details["problem"] == "did not converge" and failure.value.details["iterations"] == 1
    stored = HD.CommunityCache(tmp_path / "c.pt")
    assert list(stored.entries) == [first_key] and not HD.Partition(**stored.entries[first_key]).ok
    accept = lambda keys: dataclasses.replace(cfg, communities=dataclasses.replace(cfg.communities,   # noqa: E731
                                                                                   accepted_failures=tuple(keys)))
    with pytest.raises(HD.CommunityFailure) as second:                     # the checked one passes, the NEXT stops
        parts_of(model, examples, accept([first_key]), base, "per_size_capped", stored)
    second_key = second.value.details["cache_key"]
    assert second_key != first_key
    assert len(calls) == len(stored.entries)                               # nothing computed twice (first read back)
    assert list(stored.entries)[-1] == second_key                          # nothing computed after the problem
    keys = [HD.cache_key(e, "per_size_capped", cfg.communities, base, "enc") for e in examples]
    bad = [k for k in keys if k in stored.entries and not HD.Partition(**stored.entries[k]).ok]
    with pytest.raises(HD.CommunityFailure) as cached:                     # a cached problem stops before computing
        parts_of(model, examples, accept([first_key]), base, "per_size_capped", stored)
    assert cached.value.details["cache_key"] == second_key and len(calls) == len(stored.entries)
    records = []
    out = HD.ensure_partitions(model, examples, "per_size_capped", accept(keys), base, "enc", stored, "cpu",
                               log=lambda m: None, records=records)
    assert len(out) == 3 and len(calls) == 3 and len(bad) >= 2
    assert [r["accepted_failure"] for r in records] == [not p.ok for p in out]
    more = dataclasses.replace(cfg, communities=dataclasses.replace(cfg.communities, max_iter=2))
    try:                                                                   # other settings -> new keys, recomputed
        parts_of(model, examples, more, base, "per_size_capped", stored)
    except HD.CommunityFailure:
        pass
    assert len(calls) > 3


def test_empty_community_stops(setup, monkeypatch):
    base, train, val, model = setup
    cfg = pilot_config()
    real = HD.partition

    def with_empty(*a, **k):
        p = real(*a, **k)
        return dataclasses.replace(p, sizes=np.r_[p.sizes, 0])
    monkeypatch.setattr(HD, "partition", with_empty)
    with pytest.raises(HD.CommunityFailure) as failure:
        parts_of(model, train[:2], cfg, base)
    assert failure.value.details["problem"] == "empty community"


def test_latents_are_standardised_from_the_condition(setup):
    base, train, val, model = setup
    cfg = pilot_config()
    parts = parts_of(model, train, cfg, base)
    idx = list(range(6))
    lat = HD.batch_latents(model, train, idx, parts, base, "cpu", with_target=True)
    for j in range(len(idx)):
        sl = slice(lat.offsets[j], lat.offsets[j + 1])
        if lat.degenerate[j]:
            continue
        assert abs(float(lat.c0[sl].mean())) < 1e-4 and abs(float(lat.c0[sl].std()) - 1) < 1e-3
        same = (train[idx[j]].ex.label == 1).sum() == 0                 # nothing removed inside: target = condition
        if same:
            assert torch.allclose(lat.c0[sl], lat.x0[sl])
        else:
            assert not torch.allclose(lat.c0[sl], lat.x0[sl])
    # decoding the condition latent gives back the encoder's points (round trip) -> the encoder's scores
    points = HD.to_ball(lat.c0, lat, base)
    h, _ = HD.encode_examples(model, train, idx, base, "cpu")
    assert torch.allclose(points, h, atol=1e-4)


def test_target_adds_only_the_centres_own_removed_citations(setup):
    base, train, val, model = setup
    e = next(x for x in train if (x.ex.label == 1).any() and (x.ex.label == -1).any()) \
        if any((x.ex.label == -1).any() and (x.ex.label == 1).any() for x in train) \
        else next(x for x in train if (x.ex.label == 1).any())
    extra = HD.edges_of(e, True)[len(e.ex.edges):]
    assert len(extra) == int((e.ex.label == 1).sum())
    keys = H.undirected_keys(e.ex.nodes[extra[:, 0]], e.ex.nodes[extra[:, 1]], e.node_count)
    assert set(keys.tolist()) <= set(e.removed_keys.tolist())               # own removed citations only


def test_residual_denoiser_starts_at_the_condition():
    den = HD.ConditionalGCNDenoiser(4, 8, 2, "residual")
    x, c = torch.randn(5, 4), torch.randn(5, 4)
    from hypstab.models.hgcn import normalized_adjacency
    adj = normalized_adjacency(5, np.array([[0, 1], [1, 2]]), "cpu", "symmetric")
    assert torch.equal(den(x, c, torch.zeros(5), adj), c)


def test_sampling_is_paired_and_independent_of_batching(setup):
    base, train, val, model = setup
    cfg = pilot_config()
    parts = parts_of(model, val, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    a, info = HD.sample_scores(den, model, val, parts, cfg, base, 5, False, "cpu", log=lambda m: None)
    small = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, batch_max_nodes=1))
    b, _ = HD.sample_scores(den, model, val, parts, small, base, 5, False, "cpu", log=lambda m: None)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-4)
    clipped, cinfo = HD.sample_scores(den, model, val, parts, cfg, base, 5, True, "cpu", log=lambda m: None)
    assert all(len(s) == len(e.ex.candidates) for s, e in zip(clipped, val))
    assert all("max_abs_x0_hat_final" in i for i in info)
    assert all(i["correction_ms_all"] > 0 for i in info)               # the network changed the condition
    for kind in ("all", "centre", "candidates"):
        assert all(f"correction_ms_{kind}" in i for i in info)
    twin, _ = HD.sample_scores(None, model, val, parts, cfg, base, 5, False, "cpu", log=lambda m: None)
    assert any(not np.allclose(x, y) for x, y in zip(a, twin))


def test_training_runs_and_resume_matches(setup, tmp_path):
    base, train, val, model = setup
    cfg = pilot_config()
    tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)
    den, hist = HD.train_denoiser(model, train, tp, val, vp, "fixed", cfg, base, "cpu", log=lambda m: None)
    assert len(hist["history"]) == 3 and hist["train_examples_used"] + \
        hist["train_examples_without_candidates_skipped"] == len(train)
    short = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=2))
    ck = tmp_path / "ck.pt"
    HD.train_denoiser(model, train, tp, val, vp, "fixed", short, base, "cpu", log=lambda m: None, checkpoint_path=ck)
    resumed, hist2 = HD.train_denoiser(model, train, tp, val, vp, "fixed", cfg, base, "cpu", log=lambda m: None,
                                       checkpoint_path=ck, resume=True)
    assert [h["val_loss"] for h in hist2["history"]] == pytest.approx([h["val_loss"] for h in hist["history"]])
    for p, q in zip(den.state_dict().values(), resumed.state_dict().values()):
        assert torch.allclose(p, q)


def test_start_gap_and_oracle(setup):
    base, train, val, model = setup
    cfg = pilot_config()
    parts = parts_of(model, val, cfg, base)
    rows = HD.start_gap(model, val, parts, "fixed", cfg, base, "cpu")
    assert len(rows) == len(val)
    for r in rows:
        for part in ("centre", "candidates", "all"):
            assert f"mean_sq_condition_minus_target_{part}" in r and 0 <= r[f"zero_noise_share_{part}"] <= 1
            assert f"offset_ratio_{part}_t5" in r and f"offset_zero_noise_{part}_t5" in r
            assert f"offset_zero_noise_max_{part}_t5" in r and f"zero_noise_tangent_zero_share_{part}" in r
            assert f"zero_noise_offset_nonzero_share_{part}" in r
        if r["covered"] == 0:
            assert r["mean_sq_condition_minus_target_all"] == pytest.approx(0, abs=1e-10)
            assert r["mean_sq_condition_minus_target_centre"] == pytest.approx(0, abs=1e-10)
    covered = [r for r in rows if r["covered"] > 0]
    assert HD.noise_variance_factor("folded") == pytest.approx(1 - 2 / np.pi)
    e = torch.randn(200000).abs()
    assert float(e.var()) == pytest.approx(HD.noise_variance_factor("folded"), rel=0.02)
    assert covered and all(r["mean_sq_condition_minus_target_centre"] > 0 for r in covered)
    oracle = HD.oracle_scores(model, val, base, "cpu", 400)
    assert all(len(s) == len(e.ex.candidates) for s, e in zip(oracle, val))


def test_select_setting():
    rows = []
    for method, hits in (("diffusion|a|t1|clip0", 1), ("diffusion|b|t1|clip0", 3), ("noise_only|a|t1|clip0", 9)):
        for attack in ("random", "medium_degree"):
            rows.append({"method": method, "attack": attack, "level": 0.3, "expected_hits": hits, "m": 10})
    for r in rows:
        r["realised_hits"] = r["expected_hits"] - 1
    best, scores = HD.select_setting(rows, "diffusion|", 0.3)
    assert best == "diffusion|b|t1|clip0" and scores[best]["expected"] == pytest.approx(0.3)
    assert scores[best]["realised"] == pytest.approx(0.2) and "noise_only|a|t1|clip0" not in scores


def test_size_bins_and_oracle_summary():
    edges = (100, 500)
    assert [HD.size_bin(n, edges) for n in (5, 100, 499, 500, 9000)] == ["<100", "100-499", "100-499", ">=500",
                                                                          ">=500"]
    rows = [{"group": "validation", "method": "x", "attack": "random", "window": w, "nodes": n, "m": 4,
             "covered": 3, "expected_hits": h, "realised_hits": h} for w, n, h in ((0, 50, 1), (1, 700, 3))]
    s = {(r["split"], r["value"]): r for r in HD.oracle_summary(rows, {}, edges)}
    assert s[("all", "all")]["recovery_expected"] == pytest.approx(0.5)
    assert s[("window", 1)]["recovery_expected"] == pytest.approx(0.75)
    assert s[("size", "<100")]["examples"] == 1 and s[("size", ">=500")]["removed"] == 4


def _run(script, args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=900,
                          cwd=Path(__file__).resolve().parents[2])


def test_script_smoke_stops_on_failure_and_resumes(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc_script = Path(__file__).resolve().parents[2] / "scripts" / "hepth_encoder.py"
    enc = _run(enc_script, ["--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
                            "--set", f"data.expected_papers={papers}", "--set", f"data.expected_rows={rows}",
                            "--set", "encoder.max_epochs=1", "--set", "encoder.dim=16",
                            "--set", "split.train_share=0.6", "--set", "split.validation_share=0.2",
                            "--set", "encoder_training.train_first_year=1995",
                            "--set", "encoder_training.max_centres_per_damage=5",
                            "--set", "encoder_training.val_max_centres_per_damage=5",
                            "--set", "encoder_training.val_series=1", "--set", "encoder_training.holdout_val_series=1",
                            "--set", "features.pe_dim=2", "--set", "run.device='cpu'"])
    assert enc.returncode == 0, enc.stderr[-2000:]
    common = ["--config", str(PILOT), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke",
              "--run-dir", str(tmp_path / "d"), "--set", "denoiser.width=16", "--set", "denoiser.layers=2",
              "--set", "sampling.t_stars=[3, 10]", "--set", "communities.per_size=2",
              "--set", "examples.train_max_centres_per_damage=5", "--set", "examples.val_max_centres_per_damage=5"]
    first = _run(SCRIPT, common + ["--set", "communities.max_iter=1"])
    assert first.returncode != 0 and "STOPPED: K-means did not converge" in (first.stdout + first.stderr)
    details = json.loads((tmp_path / "d" / "community_failure.json").read_text())
    assert details["iterations"] == 1 and "seed" in details
    refused = _run(SCRIPT, common + ["--set", "communities.max_iter=2", "--resume"])
    assert refused.returncode != 0 and "diffusion config differs" in (refused.stdout + refused.stderr)
    key1 = details["cache_key"]
    again = _run(SCRIPT, common + ["--set", "communities.max_iter=1", "--set",
                                   f'communities.accepted_failures=["{key1}"]', "--resume"])
    assert again.returncode != 0 and "STOPPED: K-means" in again.stdout + again.stderr   # the NEXT example stops it
    assert json.loads((tmp_path / "d" / "community_failure.json").read_text())["cache_key"] != key1
    full = tmp_path / "d2"                                                    # a fresh run at max_iter 300
    ok = _run(SCRIPT, [x if x != str(tmp_path / "d") else str(full) for x in common])
    assert ok.returncode == 0, ok.stdout[-2000:] + ok.stderr[-3000:]
    assert "[selection]" in ok.stdout and "realised repair" in ok.stdout and "done ->" in ok.stdout
    assert "0 partitions loaded from the cache" in ok.stdout
    assert "[agreement]" in ok.stdout and "(condition " in ok.stdout
    first_summary = json.loads((full / "summary.json").read_text())
    timed = first_summary["seconds_per_method"]
    assert any(k.endswith("vs encoder") for k in first_summary["agreement_validation"])
    assert timed and all(v["seconds"] >= 0 and v["examples"] > 0 for v in timed.values())
    (full / "summary.json").unlink()                                         # stopped after the evaluation parts
    again = _run(SCRIPT, [x if x != str(tmp_path / "d") else str(full) for x in common] + ["--resume"])
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-3000:]
    assert " computed" in again.stdout and "loaded from the cache, 0 computed" in again.stdout
    assert "loaded from validation__encoder.pt" in again.stdout
    assert json.loads((full / "summary.json").read_text())["seconds_per_method"] == timed   # timing kept on resume
    tmp_path = full
    import pandas as pd
    ev = pd.read_csv(tmp_path / "evaluation.csv")
    methods = set(ev["method"])
    assert {"encoder", "adamic_adar", "common_neighbours", "random", "oracle_target"} <= methods
    assert any(m.startswith("diffusion|") for m in methods) and any(m.startswith("noise_only|") for m in methods)
    per = ev.groupby("method").size()
    assert per.nunique() == 1                                               # every method on the same examples
    hist = pd.read_csv(tmp_path / "history_fixed.csv")
    for part in ("all", "centre", "candidates"):
        assert {f"val_loss_{part}", f"val_identity_{part}", f"val_correction_{part}"} <= set(hist.columns)
    assert (hist["val_loss"] == hist["val_loss_all"]).all()
    comm = pd.read_csv(tmp_path / "communities.csv")
    assert {"seed", "iterations", "converged", "empty_communities", "k", "distinct_points"} <= set(comm.columns)
    assert (comm["k"] <= comm["distinct_points"]).all()
    assert (tmp_path / "evaluation_holdout.csv").exists() and (tmp_path / "start_gap.csv").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["communities"]["flagged_accepted"] == 0


def test_oracle_check_script(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc_script = Path(__file__).resolve().parents[2] / "scripts" / "hepth_encoder.py"
    enc = _run(enc_script, ["--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
                            "--set", f"data.expected_papers={papers}", "--set", f"data.expected_rows={rows}",
                            "--set", "encoder.max_epochs=1", "--set", "encoder.dim=16",
                            "--set", "split.train_share=0.6", "--set", "split.validation_share=0.2",
                            "--set", "encoder_training.train_first_year=1995",
                            "--set", "encoder_training.val_series=1", "--set", "encoder_training.holdout_val_series=1",
                            "--set", "features.pe_dim=2", "--set", "run.device='cpu'", "--smoke"])
    assert enc.returncode == 0, enc.stderr[-2000:]
    script = Path(__file__).resolve().parents[2] / "scripts" / "hepth_oracle_check.py"
    res = _run(script, ["--config", str(PILOT), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path),
                        "--out", str(tmp_path / "o"), "--set", "oracle_check.centres_per_damage=4"])
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    import pandas as pd
    r = pd.read_csv(tmp_path / "o" / "oracle_rows.csv")
    assert set(r["group"]) == {"train", "validation", "holdout"} and set(r["level"]) == {0.3}
    assert set(r["method"]) == {"encoder", "oracle_target", "adamic_adar", "common_neighbours", "random"}
    assert r.groupby("method").size().nunique() == 1                        # same examples for every method
    assert (r.groupby(["group", "window", "attack", "series"])["centre"].nunique() <= 4).all()
    s = pd.read_csv(tmp_path / "o" / "oracle_summary.csv")
    assert {"all", "window", "size"} == set(s["split"])
    assert (tmp_path / "o" / "oracle_check.json").exists()


def test_overall_cuda_peak_is_the_maximum_over_methods(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("hd_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    timing = {"v|a": {"seconds": 1, "cuda_peak_mb": 300.0}, "v|b": {"seconds": 1, "cuda_peak_mb": 900.0},
              "v|c": {"seconds": 1, "cuda_peak_mb": 100.0}, "v|old": {"note": "timing not recorded"}}
    assert mod.overall_cuda_peak(timing) == 900.0                      # not the last method's 100
    assert mod.overall_cuda_peak({"v|a": {"seconds": 1, "cuda_peak_mb": None}}) is None
    path = tmp_path / "p.pt"
    mod.save_part(path, [{"x": 1}], {"seconds": 2.0, "examples": 1, "cuda_peak_mb": 5.0})
    assert mod.load_part(path) == ([{"x": 1}], {"seconds": 2.0, "examples": 1, "cuda_peak_mb": 5.0})
    torch.save([{"x": 1}], path)                                       # a part written by the earlier format
    assert mod.load_part(path) == ([{"x": 1}], None)


def test_validation_metrics_identity_reference_and_correction(setup):
    base, train, val, model = setup
    cfg = pilot_config()
    parts = parts_of(model, val, cfg, base)
    schedule = HD.schedule_of(cfg)
    den = HD.build_denoiser(base.encoder.dim, cfg)                          # residual, zero output layer: returns c0
    m = HD.validation_metrics(den, model, val, parts, cfg, base, schedule, "cpu")
    for part in HD.NODE_SETS:
        assert m[f"val_loss_{part}"] == pytest.approx(m[f"val_identity_{part}"], rel=1e-6, abs=1e-12)
        assert m[f"val_correction_{part}"] == 0
    assert m["val_identity_centre"] > 0
    # identity reference = the same sum / count as computed directly from the latents
    lat = HD.batch_latents(model, val, list(range(len(val))), parts, base, "cpu", with_target=True)
    assert m["val_identity_all"] == pytest.approx(float(((lat.c0 - lat.x0) ** 2).mean()), rel=1e-5)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    m2 = HD.validation_metrics(den, model, val, parts, cfg, base, schedule, "cpu")
    assert m2["val_correction_all"] > 0 and m2["val_identity_all"] == pytest.approx(m["val_identity_all"])
    assert HD.validation_loss(den, model, val, parts, cfg, base, schedule, "cpu") == m2["val_loss_all"]


def test_agreement_distinguishes_count_from_edges():
    base_row = {"window": 0, "attack": "random", "series": 0, "level": 0.3}
    a = [{**base_row, "centre": 1, "realised_hits": 1, "added_keys": np.array([5, 7])},
         {**base_row, "centre": 2, "realised_hits": 0, "added_keys": np.array([3])}]
    b = [{**base_row, "centre": 1, "realised_hits": 1, "added_keys": np.array([7, 9])},     # same count, other edge
         {**base_row, "centre": 2, "realised_hits": 0, "added_keys": np.array([3])}]
    assert HD.agreement(a, b) == {"examples": 2, "same_correct_count": 1.0, "same_added_edges": 0.5}
