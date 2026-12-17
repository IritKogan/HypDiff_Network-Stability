"""scripts/hepth_conditional_first_step.py: first prediction of saved epochs of a finished conditional run."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib

import pandas as pd
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection import hepth_conditional as HC
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_conditional import COMBINED, COND, CSCRIPT, RANK, T
from tests.hypstab_tests.test_hepth_diffusion import SCRIPT, _run
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

FSCRIPT = SCRIPT.with_name("hepth_conditional_first_step.py")
FCONFIG = COND.with_name("hepth_first_step.toml")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("first_step_script", FSCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                              # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_config(script):
    raw = tomllib.loads(FCONFIG.read_text())
    assert script.config_from_dict(raw).epochs == (5, 10, 20)
    assert set(raw["epochs"]) <= set(HC.load_conditional_config(COND).epoch_choice.check_epochs)      # snapshots the run saves
    for bad in ({"epochs": []}, {"epochs": [5, 5]}, {"epochs": [-1]},
                {"reproduction": {**raw["reproduction"], "min_same_repairs": 1.5}}):
        with pytest.raises(ConfigError):
            script.config_from_dict({**raw, **bad})


def test_reproduction_rule(script):
    rule = script.ReproductionSection(0.001, 0.99, 0.005)
    rows = [{"method": "x", "window": 0, "attack": a, "level": 0.3, "series": 0, "centre": c, "m": 2, "k": 2, "realised_hits": 1,
             "added_keys": [c, 100 + c]} for a in H.ATTACKS for c in range(10)]
    assert script.reproduction(rows, rows, rule)["ok"]
    other_edges = [{**rows[0], "added_keys": [7, 8]}, *rows[1:]]                 # same recovery, another repair
    result = script.reproduction(other_edges, rows, rule)
    assert not result["ok"] and [v["ok"] for v in result["per_attack"].values()] == [False, True]
    assert not script.reproduction([{**rows[0], "realised_hits": 2}, *rows[1:]], rows, rule)["ok"]
    with pytest.raises(ValueError):
        script.reproduction(rows[1:], rows, rule)                                # other examples


def test_script_on_a_finished_run(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc = _run(SCRIPT.with_name("hepth_encoder.py"), [
        "--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
        *[a for s in (f"data.expected_papers={papers}", f"data.expected_rows={rows}", "encoder.max_epochs=1", "encoder.dim=16",
                      "split.train_share=0.6", "split.validation_share=0.2", "encoder_training.train_first_year=1995",
                      "encoder_training.max_centres_per_damage=5", "encoder_training.val_max_centres_per_damage=5",
                      "encoder_training.val_series=1", "encoder_training.holdout_val_series=1", "features.pe_dim=2", "run.device='cpu'")
          for a in ("--set", s)]])
    assert enc.returncode == 0, enc.stderr[-2000:]
    run = tmp_path / "cond"
    sets = ("denoiser.width=16", "denoiser.layers=2", "examples.train_max_centres_per_damage=5", "examples.val_max_centres_per_damage=5",
            f"diffusion.timesteps={T}", "diagnostics.steps=[39, 20, 0]", "diagnostics.t_ranges=[0, 10, 40]", "epoch_choice.chain_steps=5",
            "comparison.bootstrap_samples=50", "denoiser.learning_rate=0.05")                # large steps: the epochs must differ
    for conf, name in ((COMBINED, "combined"), (RANK, "rank")):
        ref = _run(SCRIPT, ["--config", str(conf), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                            str(tmp_path / name), *[a for s in (*sets[:4], sets[-1]) for a in ("--set", s)]])
        assert ref.returncode == 0, ref.stderr[-2000:]
    done = _run(CSCRIPT, ["--config", str(COND), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                          str(run), "--reference-run", str(tmp_path / "combined"), "--reference-run", str(tmp_path / "rank"),
                          *[a for s in sets for a in ("--set", s)]])
    assert done.returncode == 0, done.stderr[-3000:]
    conf = tmp_path / "first.toml"
    conf.write_text(FCONFIG.read_text().replace("epochs = [5, 10, 20]", "epochs = [0, 1]"))
    files = lambda: {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}      # noqa: E731
    before = files()
    go = lambda name, *more: _run(FSCRIPT, ["--config", str(conf), "--run", str(run), "--encoder-run", str(tmp_path / "enc"),      # noqa: E731
                                            "--output", str(tmp_path / name), *more])
    assert "smoke run" in go("a").stderr
    out = go("a", "--allow-smoke")
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-3000:]
    assert before == files() and "0 computed" in out.stdout
    s = json.loads((tmp_path / "a" / "summary.json").read_text())
    chosen = s["chosen_epoch_of_the_run"]
    assert s["epochs"] == [0, 1] and s["reproduction"]["ok"] and len(set(s["weights_sha256"].values())) == 2
    assert all(v["same_added_edges"] == 1 for v in s["reproduction"]["per_attack"].values())
    assert all(c["short_chain_reproduced"] is True for c in s["epoch_check_noise"])
    # the chosen epoch gives the run's own comparison; saved methods keep their saved recovery
    theirs = json.loads((run / "summary.json").read_text())["paired_bootstrap"]["validation"]["cond_one_step minus direct_combined"]
    for attack, v in s["comparisons"][f"first_step_epoch_{chosen} minus direct_combined"].items():
        x = theirs[f"{attack}|0.3"]["realised"]
        assert (v["difference"], v["low"], v["high"]) == (x["difference"], x["window"]["low"], x["window"]["high"])
    table, old = pd.read_csv(tmp_path / "a" / "table.csv"), pd.read_csv(run / "evaluation.csv")
    assert {"encoder", "adamic_adar", "direct_combined", "direct_rank", "cond_diffusion", "first_step_epoch_0",
            "first_step_epoch_1"} == set(table["method"])
    for r in table[table.method == "cond_diffusion"].to_dict("records"):
        mine = old[(old.method == "cond_diffusion") & (old.level == 0.3) & (old.attack == r["attack"])]
        assert r["recovery_realised"] == pytest.approx(mine.realised_hits.sum() / mine.m.sum()) and r["epoch"] == chosen
    assert "exists" in go("a", "--allow-smoke").stderr

    # other weights under the chosen epoch's name: the reproduction check stops the script before any other epoch
    weights = run / "denoiser_fixed.pt"
    good = torch.load(weights, weights_only=True)
    gen = torch.Generator().manual_seed(0)
    torch.save({k: v + 5 * torch.randn(v.shape, generator=gen) for k, v in good.items()}, weights)
    stopped = go("b", "--allow-smoke")
    assert stopped.returncode != 0 and "was not reproduced" in stopped.stderr and "[first step]" not in stopped.stdout
    assert [p.name for p in sorted((tmp_path / "b").iterdir())] == ["config_first_step.toml", "reproduction.json"]
    torch.save(good, weights)
    prints = pd.read_csv(run / "example_fingerprints.csv")
    prints.loc[prints.group == "validation", "candidates_sha256"] = "0"
    prints.to_csv(run / "example_fingerprints.csv", index=False)
    assert "fingerprints differ" in go("c", "--allow-smoke").stderr and not (tmp_path / "c").exists()
    (run / "snapshot_epoch_0.pt").unlink()
    (run / "snapshot_epoch_1.pt").unlink()
    assert "weights not found" in go("d", "--allow-smoke").stderr
