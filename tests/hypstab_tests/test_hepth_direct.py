"""HepTh direct model (model.kind = "direct"): the comparable model without diffusion (hepth_diffusion.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import tomllib

import numpy as np
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection import hepth_diffusion as HD
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_diffusion import PILOT, SCRIPT, _run, parts_of, pilot_config, setup  # noqa: F401
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

DIRECT = PILOT.with_name("hepth_direct.toml")
QUIET = lambda m: None                                                          # noqa: E731


def direct_config(**sections):
    return pilot_config(**{**sections, "model": {"kind": "direct", "direct_t": 999, "loss": "x0_mse", "mse_weight": 0.0}})


def test_direct_config_matches_the_pilot_except_the_documented_keys():
    direct, pilot = HD.load_pilot_config(DIRECT), HD.load_pilot_config(PILOT)
    direct.check_against(H.load_hepth_config(CONFIG))
    assert direct.model == HD.PilotModelSection("direct", 999, "x0_mse", 0.0) and pilot.model.kind == "diffusion"
    assert direct.communities.rules == ("fixed",)
    assert direct.examples == HD.PilotExamplesSection(10, 10, False)
    assert dataclasses.replace(direct, model=pilot.model, examples=pilot.examples, communities=dataclasses.replace(
        direct.communities, rules=pilot.communities.rules)) == pilot
    for bad in ({"kind": "other", "direct_t": 0}, {"kind": "direct", "direct_t": 1000}):
        with pytest.raises(ConfigError):
            pilot_config(model=bad)


def test_network_sees_zeros_and_the_constant_t_in_training_validation_and_repair(setup, monkeypatch):  # noqa: F811
    base, train, val, model = setup
    cfg = direct_config(denoiser={"max_epochs": 1})
    seen = []
    real = HD.ConditionalGCNDenoiser.forward

    def spy(self, x_t, c0, t_node, adjacency):
        seen.append((bool((x_t == 0).all()), t_node.unique().tolist()))
        return real(self, x_t, c0, t_node, adjacency)

    monkeypatch.setattr(HD.ConditionalGCNDenoiser, "forward", spy)
    tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)
    den, _ = HD.train_denoiser(model, train, tp, val, vp, "fixed", cfg, base, "cpu", log=QUIET)
    trained = len(seen)
    HD.direct_scores(den, model, val, vp, cfg, base, "cpu")
    assert trained > 0 and len(seen) > trained
    assert all(zero and t == [pytest.approx(0.999)] for zero, t in seen)


def test_repair_never_computes_the_target(setup, monkeypatch):  # noqa: F811
    base, _, val, model = setup
    cfg = direct_config()
    parts = parts_of(model, val, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    expected, _ = HD.direct_scores(den, model, val, parts, cfg, base, "cpu")
    real = HD.encode_examples

    def no_target(*args, with_removed=False, **kwargs):
        assert not with_removed, "repair read the hidden edges"
        return real(*args, with_removed=with_removed, **kwargs)

    monkeypatch.setattr(HD, "encode_examples", no_target)
    blind = [dataclasses.replace(e, removed_keys=e.removed_keys[:0],
                                 ex=dataclasses.replace(e.ex, label=np.zeros_like(e.ex.label))) for e in val]
    got, _ = HD.direct_scores(den, model, blind, parts, cfg, base, "cpu")
    for a, b in zip(expected, got):
        np.testing.assert_array_equal(a, b)


def test_untrained_direct_model_is_the_encoder(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = direct_config()
    parts = parts_of(model, val, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    scores, info = HD.direct_scores(den, model, val, parts, cfg, base, "cpu")
    for a, b in zip(scores, HE.model_scores(model, val, base, "cpu", 400)):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
    assert all(i["correction_ms_all"] == 0 for i in info)
    for v in HD.latent_errors(den, model, val, parts, cfg, base, "cpu").values():
        assert v["model_all"] == pytest.approx(v["condition_all"]) and v["correction_all"] == 0


def test_direct_and_diffusion_start_from_the_same_weights_and_only_the_input_differs(setup):  # noqa: F811
    base, train, val, model = setup
    states = []
    for cfg in (direct_config(denoiser={"learning_rate": 1e-30, "max_epochs": 1}),
                pilot_config(denoiser={"learning_rate": 1e-30, "max_epochs": 1})):
        tp, vp = parts_of(model, train, cfg, base), parts_of(model, val, cfg, base)
        den, hist = HD.train_denoiser(model, train, tp, val, vp, "fixed", cfg, base, "cpu", log=QUIET)
        states.append(den.state_dict())
        assert "NOT the recovery rate" in hist["epoch_selected_by"]
    assert states[0].keys() == states[1].keys()
    for k in states[0]:
        assert torch.allclose(states[0][k], states[1][k], atol=1e-20)


def test_direct_model_learns_a_correction_and_resume_matches(setup, tmp_path):  # noqa: F811
    base, train, _, model = setup
    cfg = direct_config(denoiser={"max_epochs": 40, "patience": 40, "width": 32, "learning_rate": 0.005})
    tp = parts_of(model, train, cfg, base)
    den, hist = HD.train_denoiser(model, train, tp, train, tp, "fixed", cfg, base, "cpu", log=QUIET)
    h = hist["history"]
    # fitted on its own validation set: below returning the condition = the training signal reaches the network
    assert min(x["val_loss_all"] for x in h) < 0.9 * h[0]["val_identity_all"]
    short = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=3))
    longer = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=5))
    ck = tmp_path / "ck.pt"
    HD.train_denoiser(model, train, tp, train, tp, "fixed", short, base, "cpu", log=QUIET, checkpoint_path=ck)
    _, again = HD.train_denoiser(model, train, tp, train, tp, "fixed", longer, base, "cpu", log=QUIET,
                                 checkpoint_path=ck, resume=True)
    assert [x["val_loss"] for x in again["history"]] == pytest.approx([x["val_loss"] for x in h[:5]], rel=1e-4)


def test_latent_errors_agree_with_the_validation_metrics(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = direct_config()
    parts = parts_of(model, val, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    key = (val[0].attack, val[0].level)
    idx = [i for i, e in enumerate(val) if (e.attack, e.level) == key]
    errors = HD.latent_errors(den, model, val, parts, cfg, base, "cpu")[f"{key[0]}|{key[1]}"]
    m = HD.validation_metrics(den, model, [val[i] for i in idx], [parts[i] for i in idx], cfg, base, None, "cpu")
    for part in HD.NODE_SETS:
        assert errors[f"model_{part}"] == pytest.approx(m[f"val_loss_{part}"], rel=1e-4)
        assert errors[f"condition_{part}"] == pytest.approx(m[f"val_identity_{part}"], rel=1e-4)
        assert errors[f"correction_{part}"] == pytest.approx(m[f"val_correction_{part}"], rel=1e-4)


def _row(method, series, centre, hits, m, k, added, attack="random", window=0):
    return {"method": method, "window": window, "attack": attack, "level": 0.3, "series": series, "centre": centre,
            "expected_hits": hits, "realised_hits": hits, "m": m, "k": k, "added_keys": added}


def test_repair_similarity_by_hand():
    rows = [_row("a", 0, 1, 1, 2, 2, [5, 7]), _row("b", 0, 1, 1, 2, 2, [7, 9]),       # 1 of 3 shared
            _row("a", 0, 2, 0, 1, 1, [3]), _row("b", 0, 2, 0, 1, 1, [3]),             # identical
            _row("a", 0, 3, 0, 1, 0, []), _row("b", 0, 3, 0, 1, 0, []),               # nothing to add: left out
            _row("a", 0, 1, 0, 1, 1, [4], "medium"), _row("b", 0, 1, 0, 1, 1, [8], "medium")]
    out = HD.repair_similarity(rows, "a", "b")
    assert out["random|0.3"] == {"examples": 2, "examples_k0_left_out": 1, "same_added_edges": 0.5,
                                 "mean_jaccard": pytest.approx(2 / 3)}
    assert out["medium|0.3"]["mean_jaccard"] == 0                                   # attacks reported separately
    with pytest.raises(ValueError):
        HD.repair_similarity(rows[:-1], "a", "b")


def test_paired_bootstrap_by_hand():
    sec = HD.PilotComparisonSection(500, 1, 0.95, 0.01, (1.0,))
    rows = []
    for window, gain in enumerate([2, -1]):                           # two windows, two equal damages in each
        for series in (0, 1):
            rows += [_row("a", series, 1, 1 + gain, 4, 4, [], window=window),
                     _row("b", series, 1, 1, 4, 4, [], window=window)]
    rows[0]["realised_hits"] = 1                                      # realised and expected are reported separately
    out = HD.paired_bootstrap(rows, "a", "b", sec)["random|0.3"]
    e = out["expected"]
    assert e["difference"] == pytest.approx(2 / 16) and e["per_window"] == {0: 0.5, 1: -0.25}
    assert e["windows_a_higher"] == 1 and e["windows"] == 2
    assert e["window"] == {"low": -0.25, "high": 0.5, "units": 2}     # whole windows only: both, or one of them twice
    assert e["damage"]["units"] == 4
    assert out["realised"]["difference"] == 0 and out["realised"]["per_window"] == {0: 0.25, 1: -0.25}
    assert HD.paired_bootstrap(rows, "a", "b", sec)["random|0.3"] == out             # reproducible


def test_added_edges_table_has_the_three_labels(setup):  # noqa: F811
    base, _, val, _ = setup
    neutral = [dataclasses.replace(e, ex=dataclasses.replace(e.ex, label=np.where(
        (np.arange(len(e.ex.label)) % 2 == 0) & (e.ex.label == 0), -1, e.ex.label))) for e in val]
    rows = HE.evaluate(neutral, [np.zeros(len(e.ex.candidates)) for e in neutral], 0, "random")
    table = HD.added_edges_table(rows, neutral)
    count = lambda s: sum(t["status"] == s for t in table)                              # noqa: E731
    assert len(table) == sum(r["k"] for r in rows)
    assert count("recovered") == sum(r["realised_hits"] for r in rows)
    assert count("neutral") == sum(r["neutral_added"] for r in rows) > 0
    assert count("negative") == len(table) - count("recovered") - count("neutral") > 0
    assert all(t["centre"] in (t["u"], t["v"]) for t in table)


def test_untrained_check_compares_scores_and_edges(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = direct_config()
    out = HD.untrained_check(model, val, parts_of(model, val, cfg, base), cfg, base, "cpu", 0)
    assert 0 <= out["max_abs_score_difference"] < 1e-2
    assert sum(v["examples"] for v in out["repairs"].values()) == sum(e.ex.k > 0 for e in val)
    assert all(v["same_added_edges"] >= 0.9 for v in out["repairs"].values())        # ties may break differently


def test_direct_script_smoke_and_resume(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc = _run(SCRIPT.with_name("hepth_encoder.py"), [
        "--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
        *[a for s in (f"data.expected_papers={papers}", f"data.expected_rows={rows}", "encoder.max_epochs=1",
                      "encoder.dim=16", "split.train_share=0.6", "split.validation_share=0.2",
                      "encoder_training.train_first_year=1995", "encoder_training.max_centres_per_damage=5",
                      "encoder_training.val_max_centres_per_damage=5", "encoder_training.val_series=1",
                      "encoder_training.holdout_val_series=1", "features.pe_dim=2", "run.device='cpu'")
          for a in ("--set", s)]])
    assert enc.returncode == 0, enc.stderr[-2000:]
    run = tmp_path / "direct"
    args = ["--config", str(DIRECT), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke",
            "--run-dir", str(run), "--set", "denoiser.width=16", "--set", "denoiser.layers=2",
            "--set", "examples.train_max_centres_per_damage=5", "--set", "examples.val_max_centres_per_damage=5"]
    done = _run(SCRIPT, args)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    for tag in ("[selection] direct|fixed", "BOOTSTRAP validation", "SIMILARITY holdout", "MSE validation", "UNTRAINED fixed",
                " realised: ", " expected: ", "whole windows"):
        assert tag in done.stdout, tag
    import pandas as pd
    ev, hold = pd.read_csv(run / "evaluation.csv"), pd.read_csv(run / "evaluation_holdout.csv")
    methods = {"encoder", "adamic_adar", "common_neighbours", "random", "oracle_target", "direct|fixed"}
    for table in (ev, hold):
        assert set(table["method"]) == methods and table.groupby("method").size().nunique() == 1
    added = pd.read_csv(run / "added_edges.csv.gz")
    assert set(added["group"]) == {"validation", "holdout"} and set(added["method"]) == methods
    assert len(added) == ev["k"].sum() + hold["k"].sum()
    assert set(added["status"]) <= {"recovered", "negative", "neutral"}
    assert (added["status"] == "neutral").sum() == ev["neutral_added"].sum() + hold["neutral_added"].sum()
    assert not (run / "start_gap.csv").exists()
    summary = json.loads((run / "summary.json").read_text())
    assert {k.split("|")[0] for k in summary["latent_errors"]["validation"]} == set(ev["attack"])  # separately
    assert ev["attack"].nunique() == 2
    assert set(summary["paired_bootstrap"]["validation"]) == {
        f"direct|fixed minus {b}" for b in ("encoder", "adamic_adar", "random")}
    assert "x0 MSE" in summary["training"]["fixed"]["epoch_selected_by"]
    saved = tomllib.loads((run / "config_diffusion.toml").read_text())
    assert saved["model"] == {"kind": "direct", "direct_t": 999, "loss": "x0_mse", "mse_weight": 0.0}
    (run / "summary.json").unlink()
    again = _run(SCRIPT, args + ["--resume"])
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-3000:]
    assert "loaded from validation__direct__fixed.pt" in again.stdout
    second = json.loads((run / "summary.json").read_text())
    assert second["results"] == summary["results"] and second["paired_bootstrap"] == summary["paired_bootstrap"]
