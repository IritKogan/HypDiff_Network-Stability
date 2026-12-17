"""scripts/hepth_conditional_trajectory.py: recovery, MSE and correction along the chain of a saved epoch."""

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
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_conditional import COMBINED, COND, CSCRIPT, T
from tests.hypstab_tests.test_hepth_conditional_first_step import FCONFIG, FSCRIPT
from tests.hypstab_tests.test_hepth_diffusion import SCRIPT, _run
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

TSCRIPT = SCRIPT.with_name("hepth_conditional_trajectory.py")
TCONFIG = COND.with_name("hepth_trajectory.toml")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("trajectory_script", TSCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_config(script):
    raw, run = tomllib.loads(TCONFIG.read_text()), HC.load_conditional_config(COND)
    conf = script.config_from_dict(raw)
    conf.check_against(run)
    assert conf.epoch in run.epoch_choice.check_epochs and set(run.diagnostics.steps) <= set(conf.steps)
    for bad in ({"steps": [999, 0]}, {"steps": [999, 100, 50]}, {"steps": [0, 100, 999]}, {"noise_seeds": [1]}, {"noise_seeds": [1, 1]},
                {"consistency": {**raw["consistency"], "min_same_hits": 2.0}}):
        with pytest.raises(ConfigError):
            script.config_from_dict({**raw, **bad})
    for bad in ({"steps": [900, 100, 0]}, {"noise_seeds": [20261229, 5]}):
        with pytest.raises(ConfigError):
            script.config_from_dict({**raw, **bad}).check_against(run)


def test_reading_needs_both_seeds_and_a_drop_that_lasts(script):
    steps, seeds = (9, 6, 3, 1, 0), (1, 2)
    rows = lambda values: [{"noise_seed": seed, "attack": a, "step": s, "difference": d, "low": d - 0.005}          # noqa: E731
                           for a in H.ATTACKS for seed, ds in zip(seeds, values) for s, d in zip(steps[1:], ds)]
    both = script.reading(rows([(0.02, -0.02, -0.03, -0.05), (0.01, -0.02, -0.02, -0.05)]), steps, seeds, 0.01)
    assert all(v == {"early_rise": [6], "lasting_drop": 3} for v in both.values())
    one = script.reading(rows([(0.02, -0.02, 0.0, -0.05), (0.0, -0.02, -0.02, -0.05)]), steps, seeds, 0.01)
    assert all(v == {"early_rise": [], "lasting_drop": 0} for v in one.values())                    # back up at step 1 with one seed
    none = script.reading(rows([(0.0, -0.02, -0.03, 0.0), (0.0, -0.02, -0.03, -0.05)]), steps, seeds, 0.01)
    assert all(v["lasting_drop"] is None for v in none.values())


def test_end_check_compares_edge_sets_by_example(script):
    row = {"window": 0, "attack": "random", "level": 0.3, "series": 0, "centre": 3, "m": 2, "added_keys": [10, 20]}
    other = {**row, "centre": 4, "added_keys": [30, 40]}
    reordered = [{**other, "added_keys": [40, 30]}, {**row, "added_keys": [20, 10]}]
    result = script.compare_final_repairs([row, other], reordered)
    assert result["different_sets"] == 0 and result["order_only"] == 2
    changed = script.compare_final_repairs([row], [{**row, "added_keys": [10, 21]}], [{10: 5.0, 20: 3.0001, 21: 3.0, 22: 0.0}],
                                           [{10: 5.0, 20: 2.9999, 21: 3.0, 22: 0.0}])
    assert changed["different_sets"] == changed["exchanged_edges"] == 1 and changed["max_abs_score_difference"] == pytest.approx(0.0002)
    d = changed["differences"][0]
    assert d["only_in_step_0"] == [20] and d["only_in_final"] == [21] and d["score_range_of_the_candidates"] == 5
    assert d["scores_in_step_0"] == {"20": 3.0001, "21": 3.0} and d["scores_in_final"] == {"20": 2.9999, "21": 3.0}
    with pytest.raises(ValueError, match="examples differ"):
        script.compare_final_repairs([row], [{**row, "centre": 999}])
    with pytest.raises(ValueError, match="different candidates"):
        script.compare_final_repairs([row], [row], [{10: 1.0}], [{11: 1.0}])


def test_example_lists_must_be_identical(script):
    rows = [{"window": w, "attack": a, "level": 0.3, "series": 0, "centre": c, "m": 4} for a in H.ATTACKS for w in range(6) for c in range(20)]
    assert script.same_examples(rows, rows[::-1]) is None
    assert "1 examples missing" in script.same_examples(rows, rows[1:])                     # 119 of 120 would pass a 99 % share
    assert "duplicates" in script.same_examples(rows, [*rows, rows[0]])
    assert "duplicates" in script.same_examples(rows, [*rows[1:], rows[1]])                 # same length, one missing and one twice
    assert "1 only among the saved" in script.same_examples(rows, [{**rows[0], "m": 5}, *rows[1:]])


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
    run, first = tmp_path / "cond", tmp_path / "first"
    sets = ("denoiser.width=16", "denoiser.layers=2", "examples.train_max_centres_per_damage=5", "examples.val_max_centres_per_damage=5",
            "denoiser.learning_rate=0.05", f"diffusion.timesteps={T}", "diagnostics.steps=[39, 20, 0]", "diagnostics.t_ranges=[0, 10, 40]",
            "epoch_choice.chain_steps=5", "comparison.bootstrap_samples=50")
    ref = _run(SCRIPT, ["--config", str(COMBINED), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                        str(tmp_path / "combined"), *[a for s in sets[:5] for a in ("--set", s)]])
    assert ref.returncode == 0, ref.stderr[-2000:]
    done = _run(CSCRIPT, ["--config", str(COND), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir", str(run),
                          "--reference-run", str(tmp_path / "combined"), *[a for s in sets for a in ("--set", s)]])
    assert done.returncode == 0, done.stderr[-3000:]
    fconf = tmp_path / "first.toml"
    fconf.write_text(FCONFIG.read_text().replace("epochs = [5, 10, 20]", "epochs = [0, 1]"))
    made = _run(FSCRIPT, ["--config", str(fconf), "--run", str(run), "--encoder-run", str(tmp_path / "enc"), "--output", str(first),
                          "--allow-smoke"])
    assert made.returncode == 0, made.stderr[-3000:]
    chosen = json.loads((run / "training.json").read_text())["best_epoch"]
    text = TCONFIG.read_text()
    steps_line = next(x for x in text.splitlines() if x.startswith("steps = "))
    files = lambda: {p: (p.stat().st_size, p.stat().st_mtime_ns) for d in (run, first) for p in d.rglob("*") if p.is_file()}   # noqa: E731
    before = files()

    def go(epoch, name, *more):
        conf = tmp_path / f"{name}.toml"
        conf.write_text(text.replace("epoch = 20 ", f"epoch = {epoch} ").replace(steps_line, "steps = [39, 20, 10, 0]"))
        return _run(TSCRIPT, ["--config", str(conf), "--run", str(run), "--first-step", str(first), "--encoder-run", str(tmp_path / "enc"),
                              "--output", str(tmp_path / name), *more])

    assert "smoke run" in go(chosen, "a").stderr
    out = {}
    for epoch in (0, 1):
        result = go(epoch, f"e{epoch}", "--allow-smoke")
        assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-3000:]
        s = out[epoch] = json.loads((tmp_path / f"e{epoch}" / "summary.json").read_text())
        assert s["epoch"] == epoch and s["consistency"]["chain_end"]["consistent"] is True
        assert all(c["ok"] for c in s["consistency"]["first_step"]) and len(s["consistency"]["first_step"]) == 4
        assert s["consistency"]["chain_end"]["new_pooled"] == s["consistency"]["chain_end"]["saved_pooled"]
        assert "0 computed" in result.stdout
    assert before == files() and out[0]["weights_sha256"] != out[1]["weights_sha256"]

    # the chosen epoch with the result seed repeats the run's own saved steps: every recovery, MSE and correction
    table, theirs = pd.read_csv(tmp_path / f"e{chosen}" / "trajectory.csv"), pd.read_csv(run / "step_diagnostics.csv")
    assert set(table["step"]) == {39, 20, 10, 0} and set(table["source"]) == {"own", "target", "condition"}
    mine = table[table.noise_seed == 20261230].merge(theirs, on=["step", "source", "attack"], suffixes=("", "_run"))
    assert len(mine) == 18
    for name in ("recovery_realised", "rank_loss", *(f"{k}_{n}" for k in ("x0_mse", "correction") for n in ("centre", "candidates", "all"))):
        assert mine[name].to_numpy() == pytest.approx(mine[f"{name}_run"].to_numpy(), rel=1e-4, abs=1e-9, nan_ok=True), name
    each = pd.read_csv(tmp_path / f"e{chosen}" / "examples.csv")
    g = each.groupby(["noise_seed", "step", "attack"])[["realised_hits", "m"]].sum()
    for r in table[table.source == "own"].to_dict("records"):
        x = g.loc[(r["noise_seed"], r["step"], r["attack"])]
        assert r["recovery_realised"] == pytest.approx(x.realised_hits / x.m)
    assert len(pd.read_csv(tmp_path / f"e{chosen}" / "differences.csv")) == 2 * 2 * 3

    assert "exists" in go(chosen, f"e{chosen}", "--allow-smoke").stderr
    # the saved end of the chain differs or is missing: the data are kept, no joint reading
    summary = (first / "summary.json").read_text()
    for name, value, why in (("f1", 0.99, "not consistent"), ("f2", None, "saved no full-chain value")):
        fake = json.loads(summary)
        next(c for c in fake["epoch_check_noise"] if c["epoch"] == chosen)["saved_full_chain_pooled"] = value
        (first / "summary.json").write_text(json.dumps(fake))
        result = go(chosen, name, "--allow-smoke")
        assert result.returncode == 0, result.stderr[-3000:]
        s = json.loads((tmp_path / name / "summary.json").read_text())
        assert s["reading"] is None and why in s["reading_withheld"] and s["seeds_not_valid"] == [20261229]
        assert "READING WITHHELD" in result.stdout and "early_rise" not in result.stdout and "[NOT VALID" in result.stdout
        assert len(pd.read_csv(tmp_path / name / "trajectory.csv")) == len(table)
    (first / "summary.json").write_text(summary)

    # as on a GPU: the diagnostics' own encoding gives slightly other scores at step 0 than the chain's output; h2: ONE wrong edge is
    # exchanged for another wrong one in one example, so the recovery is exactly the same
    original = HC.StepDiagnostics.batch
    for name in ("h1", "h2"):
        def batch(self, *a, name=name, **k):
            original(self, *a, **k)
            own = self.scores[0, "own"]
            if name == "h1":
                self.scores[0, "own"] = {i: x * (1 + 1e-12) for i, x in own.items()}
                return
            for i, e in enumerate(self.examples):
                added = HE.evaluate([e], [own[i]], 20261217, "x")[0]["added_keys"]
                keys = H.undirected_keys(e.ex.nodes[e.ex.candidates[:, 0]], e.ex.nodes[e.ex.candidates[:, 1]], e.node_count)
                wrong = np.flatnonzero(e.ex.label == 0)
                inside, outside = wrong[np.isin(keys[wrong], added)], wrong[~np.isin(keys[wrong], added)]
                if len(inside) and len(outside):
                    own[i] = own[i].copy()
                    own[i][inside[0]], own[i][outside[0]] = own[i].min() - 1, own[i].max() + 1
                    return
        monkeypatch.setattr(HC.StepDiagnostics, "batch", batch)
        monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / f"e{chosen}.toml"), "--run", str(run), "--first-step", str(first),
                                          "--encoder-run", str(tmp_path / "enc"), "--output", str(tmp_path / name), "--allow-smoke"])
        script.main()
        s, text_out = json.loads((tmp_path / name / "summary.json").read_text()), capsys.readouterr().out
        checks = [json.loads((tmp_path / name / f"end_check_noise_{seed}.json").read_text()) for seed in (20261229, 20261230)]
        assert all(v["step_0"] == v["final"] for c in checks for v in c["recovery"].values())                      # in both cases
        assert s["end_of_chain"] == out[chosen]["end_of_chain"]                                                    # the chain's own output
        each = [pd.read_csv(tmp_path / folder / "examples.csv") for folder in (name, f"e{chosen}")]
        assert each[0]["realised_hits"].tolist() == each[1]["realised_hits"].tolist()
        if name == "h1":
            assert s["reading"] == out[chosen]["reading"] and s["seeds_not_valid"] == [] and checks[0]["max_abs_score_difference"] > 0
        else:
            assert all(c["different_sets"] == 1 and c["exchanged_edges"] == 1 for c in checks)
            assert s["reading"] is None and "READING WITHHELD" in text_out and "early_rise" not in text_out
            assert s["seeds_not_valid"] == [20261229, 20261230] and "adds other edges" in s["reading_withheld"]

    # the diagnostics' scores are twice the chain's: the same order and edges, another ranking loss. A row of trajectory.csv must not mix
    # the two routes: its loss AND its recovery come from the diagnostics; the chain's output has its own values, unchanged
    def doubled(self, denoiser, model, *a, **k):
        plain = model.edge_logits
        model.edge_logits = lambda points, pairs: 2 * plain(points, pairs)
        try:
            original(self, denoiser, model, *a, **k)
        finally:
            del model.edge_logits
    monkeypatch.setattr(HC.StepDiagnostics, "batch", doubled)
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-2], str(tmp_path / "h3"), "--allow-smoke"])
    script.main()
    s, normal = (json.loads((tmp_path / name / "summary.json").read_text()) for name in ("h3", f"e{chosen}"))
    assert s["reading"] == normal["reading"] and s["end_of_chain"] == normal["end_of_chain"]
    h3, compared = pd.read_csv(tmp_path / "h3" / "trajectory.csv"), 0
    for seed in (20261229, 20261230):
        mine, usual = (json.loads((tmp_path / name / f"end_check_noise_{seed}.json").read_text()) for name in ("h3", f"e{chosen}"))
        assert mine["different_sets"] == mine["order_only"] == 0 and mine["max_abs_score_difference"] > 0
        for attack, v in mine["rank_loss"].items():
            row = h3[(h3.noise_seed == seed) & (h3.step == 0) & (h3.source == "own") & (h3.attack == attack)].iloc[0]
            assert row.recovery_realised == pytest.approx(mine["recovery"][attack]["step_0"])
            assert v["final"] == usual["rank_loss"][attack]["final"]
            if v["step_0"] is not None:
                compared += 1
                assert row.rank_loss == pytest.approx(v["step_0"], rel=1e-5) and abs(v["step_0"] - v["final"]) > 1e-3
                assert usual["rank_loss"][attack]["step_0"] == pytest.approx(v["final"], rel=1e-5)
    assert compared

    # the diagnostics' step 0 recovers more than the chain's output: its row must show ITS recovery, not the one of the output
    def better(self, *a, **k):
        original(self, *a, **k)
        self.scores[0, "own"] = {i: (self.examples[i].ex.label == 1).astype(float) for i in self.scores[0, "own"]}
    monkeypatch.setattr(HC.StepDiagnostics, "batch", better)
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-2], str(tmp_path / "h4"), "--allow-smoke"])
    script.main()
    h4, other = pd.read_csv(tmp_path / "h4" / "trajectory.csv"), 0
    s = json.loads((tmp_path / "h4" / "summary.json").read_text())
    assert s["end_of_chain"] == normal["end_of_chain"] and s["reading"] is None
    for seed in (20261229, 20261230):
        check = json.loads((tmp_path / "h4" / f"end_check_noise_{seed}.json").read_text())
        for attack, v in check["recovery"].items():
            row = h4[(h4.noise_seed == seed) & (h4.step == 0) & (h4.source == "own") & (h4.attack == attack)].iloc[0]
            assert row.recovery_realised == pytest.approx(v["step_0"])
            other += v["step_0"] > v["final"]
    assert other
    monkeypatch.undo()
    assert out[chosen]["reading"] is not None and out[chosen]["reading_withheld"] is None and out[chosen]["seeds_not_valid"] == []

    saved = pd.read_csv(first / "first_step.csv")
    mine = saved.index[saved.method == f"first_step_epoch_{chosen}"]
    for name, changed in (("g1", saved.drop(mine[0])), ("g2", pd.concat([saved, saved.loc[[mine[0]]]]))):
        changed.to_csv(first / "first_step.csv", index=False)
        refused = go(chosen, name, "--allow-smoke")
        assert refused.returncode != 0 and "nothing was computed" in refused.stderr and not (tmp_path / name).exists()
    # another saved first step: stop before any chain
    saved.assign(realised_hits=saved.realised_hits + 1).to_csv(first / "first_step.csv", index=False)
    stopped = go(chosen, "b", "--allow-smoke")
    assert stopped.returncode != 0 and "no chain was run" in stopped.stderr and "[sample" not in stopped.stdout
    assert not (tmp_path / "b" / "trajectory.csv").exists()
    (run / "snapshot_epoch_0.pt").write_bytes((run / "snapshot_epoch_1.pt").read_bytes())
    (run / "denoiser_fixed.pt").write_bytes(b"x")
    assert "are not those of" in go(0, "c", "--allow-smoke").stderr
