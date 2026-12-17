"""scripts/hepth_conditional_short_chains.py: new chains of three or four steps with the weights of a saved epoch."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib

import numpy as np
import pandas as pd
import pytest

from hypstab.collection import hepth as H
from hypstab.collection import hepth_conditional as HC
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_conditional import COMBINED, COND, CSCRIPT, T
from tests.hypstab_tests.test_hepth_conditional_first_step import FCONFIG, FSCRIPT
from tests.hypstab_tests.test_hepth_conditional_trajectory import TCONFIG, TSCRIPT
from tests.hypstab_tests.test_hepth_diffusion import SCRIPT, _run
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

SSCRIPT = SCRIPT.with_name("hepth_conditional_short_chains.py")
SCONFIG = COND.with_name("hepth_short_chains.toml")
SEEDS = (20261229, 20261230)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("short_chains_script", SSCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_config(script):
    raw, run = tomllib.loads(SCONFIG.read_text()), HC.load_conditional_config(COND)
    conf = script.config_from_dict(raw)
    conf.check_against(run)
    assert conf.routes == script.RoutesSection((999, 500, 0), (999, 800, 600), (999, 800, 600, 0)) and conf.epoch == 20
    for bad in ({"to_end": [999, 500]}, {"stopped": [999, 600, 800]}, {"stopped": [999, 600]}, {"stopped_then_end": [999, 700, 600, 0]},
                {"stopped": [999, 0], "stopped_then_end": [999, 0]}):
        with pytest.raises(ConfigError):
            script.config_from_dict({**raw, "routes": {**raw["routes"], **bad}})
    with pytest.raises(ConfigError):
        script.config_from_dict({**raw, "noise_seeds": [1]})
    with pytest.raises(ConfigError):
        script.config_from_dict({**raw, "noise_seeds": [20261229, 5]}).check_against(run)
    with pytest.raises(ConfigError):
        script.config_from_dict({**raw, "routes": {**raw["routes"], "to_end": [900, 0]}}).check_against(run)


def test_a_gain_needs_both_noise_seeds_and_the_first_step(script):
    rows = [{"noise_seed": seed, "attack": a, "a": route, "b": b, "low": 0.01} for seed in SEEDS for a in H.ATTACKS for route in script.ROUTES
            for b in ("first_step", "direct_combined")]
    assert all(v for per in script.gains(rows, SEEDS).values() for v in per.values())
    for r in rows:
        if (r["noise_seed"], r["attack"], r["a"], r["b"]) == (SEEDS[1], H.ATTACKS[0], "stopped", "first_step"):
            r["low"] = 0.0
        if r["b"] == "direct_combined":
            r["low"] = -1.0                                                  # another comparison: not part of this reading
    found = script.gains(rows, SEEDS)
    assert found["stopped"] == {H.ATTACKS[0]: False, H.ATTACKS[1]: True} and all(found["to_end"].values())


def test_script_on_a_finished_run(tmp_path, script, monkeypatch, capsys):
    path, papers, rows = _write_synthetic(tmp_path)
    enc = _run(SCRIPT.with_name("hepth_encoder.py"), [
        "--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
        *[a for s in (f"data.expected_papers={papers}", f"data.expected_rows={rows}", "encoder.max_epochs=1", "encoder.dim=16",
                      "split.train_share=0.6", "split.validation_share=0.2", "encoder_training.train_first_year=1995",
                      "encoder_training.max_centres_per_damage=5", "encoder_training.val_max_centres_per_damage=5",
                      "encoder_training.val_series=1", "encoder_training.holdout_val_series=1", "features.pe_dim=2", "run.device='cpu'")
          for a in ("--set", s)]])
    assert enc.returncode == 0, enc.stderr[-2000:]
    run, first, path_dir = tmp_path / "cond", tmp_path / "first", tmp_path / "path"
    sets = ("denoiser.width=16", "denoiser.layers=2", "examples.train_max_centres_per_damage=5", "examples.val_max_centres_per_damage=5",
            "denoiser.learning_rate=0.05", f"diffusion.timesteps={T}", "diagnostics.steps=[39, 20, 0]", "diagnostics.t_ranges=[0, 10, 40]",
            "epoch_choice.chain_steps=5", "comparison.bootstrap_samples=50")
    ref = _run(SCRIPT, ["--config", str(COMBINED), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                        str(tmp_path / "combined"), *[a for s in sets[:5] for a in ("--set", s)]])
    assert ref.returncode == 0, ref.stderr[-2000:]
    done = _run(CSCRIPT, ["--config", str(COND), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir", str(run),
                          "--reference-run", str(tmp_path / "combined"), *[a for s in sets for a in ("--set", s)]])
    assert done.returncode == 0, done.stderr[-3000:]
    common = ["--run", str(run), "--encoder-run", str(tmp_path / "enc"), "--allow-smoke"]
    (tmp_path / "first.toml").write_text(FCONFIG.read_text().replace("epochs = [5, 10, 20]", "epochs = [0, 1]"))
    made = _run(FSCRIPT, ["--config", str(tmp_path / "first.toml"), "--output", str(first), *common])
    assert made.returncode == 0, made.stderr[-3000:]
    text = TCONFIG.read_text()
    line = next(x for x in text.splitlines() if x.startswith("steps = "))
    (tmp_path / "path.toml").write_text(text.replace("epoch = 20 ", "epoch = 1 ").replace(line, "steps = [39, 20, 0]"))
    made = _run(TSCRIPT, ["--config", str(tmp_path / "path.toml"), "--first-step", str(first), "--output", str(path_dir), *common])
    assert made.returncode == 0, made.stderr[-3000:]
    text = SCONFIG.read_text()
    for a, b in (("epoch = 20", "epoch = 1"), ("[999, 500, 0]", "[39, 20, 0]"), ("[999, 800, 600, 0]", "[39, 30, 20, 0]"),
                 ("[999, 800, 600]", "[39, 30, 20]")):
        assert text.count(a) == 1
        text = text.replace(a, b)
    (tmp_path / "short.toml").write_text(text)
    files = lambda: {p: (p.stat().st_size, p.stat().st_mtime_ns) for d in (run, first, path_dir) for p in d.rglob("*") if p.is_file()}  # noqa: E731
    before = files()
    argv = lambda name: ["x", "--config", str(tmp_path / "short.toml"), "--first-step", str(first), "--trajectory", str(path_dir),      # noqa: E731
                         "--output", str(tmp_path / name), *common]
    original, seen = script.route_scores, {}

    def checked(net, model, examples, parts, cfg, base, device, seed, routes):
        out, info = original(net, model, examples, parts, cfg, base, device, seed, routes)
        for name in script.ROUTES:                                           # each route = an independent chain over exactly its steps
            alone_first, alone = script.FS.chain_scores(net, model, examples, parts, cfg, base, device, seed, list(getattr(routes, name)))
            for x, y, u, v in zip(out[name], alone, out["first_step"], alone_first, strict=True):
                assert x == pytest.approx(y, rel=1e-5, abs=1e-6) and u == pytest.approx(v, rel=1e-5, abs=1e-6)
        seen[seed] = {name: np.concatenate(x) for name, x in out.items()}
        return out, info
    monkeypatch.setattr(script, "route_scores", checked)
    monkeypatch.setattr(sys, "argv", [a for a in argv("no") if a != "--allow-smoke"])
    with pytest.raises(SystemExit, match="smoke run"):
        script.main()
    monkeypatch.setattr(sys, "argv", argv("a"))
    script.main()
    shown = capsys.readouterr().out
    assert before == files() and "0 computed" in shown and "EXPLORATORY" in shown and set(seen) == set(SEEDS)
    for x in seen.values():                                                  # four different predictions, not one copied
        assert all(np.abs(x[a] - x[b]).max() > 1e-6 for a, b in (("first_step", "to_end"), ("first_step", "stopped"),
                                                                 ("stopped", "stopped_then_end"), ("to_end", "stopped_then_end")))
    s, table = json.loads((tmp_path / "a" / "summary.json").read_text()), pd.read_csv(tmp_path / "a" / "table.csv")
    assert s["steps_chosen_after_seeing_validation"] is True and all(c["ok"] for c in s["consistency"]["first_step"])
    assert len(table) == 2 * 5 * 2 and len(pd.read_csv(tmp_path / "a" / "differences.csv")) == 2 * 2 * 8
    each = pd.read_csv(tmp_path / "a" / "examples.csv").groupby(["noise_seed", "method", "attack"])[["realised_hits", "m"]].sum()
    evaluation = pd.read_csv(run / "evaluation.csv")
    for r in table.to_dict("records"):
        if r["method"] == "direct_combined":
            x = evaluation[(evaluation.method == "direct_combined") & (evaluation.level == 0.3) & (evaluation.attack == r["attack"])]
            assert r["recovery_realised"] == pytest.approx(x.realised_hits.sum() / x.m.sum())
        else:
            x = each.loc[(r["noise_seed"], r["method"], r["attack"])]
            assert r["recovery_realised"] == pytest.approx(x.realised_hits / x.m) and r["correction_ms_all"] > 0
    with pytest.raises(SystemExit, match="exists"):
        script.main()

    # the earlier mark of a noise seed is reported and does not exclude it here
    summary = json.loads((path_dir / "summary.json").read_text())
    (path_dir / "summary.json").write_text(json.dumps({**summary, "seeds_not_valid": [20261229]}))
    monkeypatch.setattr(sys, "argv", argv("b"))
    script.main()
    assert capsys.readouterr().out.count("marked NOT VALID in the earlier trajectory check") == 1
    b = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert b["marked_not_valid_in_the_trajectory_check"] == [20261229] and b["table"] == s["table"]

    # another saved first step, an incomplete one, other weights: stop before any route is evaluated
    saved = pd.read_csv(first / "first_step.csv")
    for name, changed, message in (("c", saved.assign(realised_hits=saved.realised_hits + 1), "no route was evaluated"),
                                   ("d", saved.drop(saved.index[saved.method == "first_step_epoch_1"][0]), "nothing was computed")):
        changed.to_csv(first / "first_step.csv", index=False)
        monkeypatch.setattr(sys, "argv", argv(name))
        with pytest.raises(SystemExit, match=message):
            script.main()
        assert not (tmp_path / name / "table.csv").exists() and "minus first_step" not in capsys.readouterr().out
    (path_dir / "summary.json").write_text(json.dumps({**summary, "weights_sha256": "0"}))
    monkeypatch.setattr(sys, "argv", argv("e"))
    with pytest.raises(SystemExit, match="are not those of"):
        script.main()
