"""HepTh direct model with the combined loss ranking + mse_weight * x0 MSE, and the choice of the weight."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from hypstab.collection import hepth_diffusion as HD
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_diffusion import PILOT, SCRIPT, _run, parts_of, pilot_config, setup  # noqa: F401
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

DIRECT, RANK, COMBINED = (PILOT.with_name(f"hepth_direct{x}.toml") for x in ("", "_rank", "_combined"))
SELECT = SCRIPT.with_name("hepth_select_mse_weight.py")
QUIET = lambda m: None                                                          # noqa: E731


def config(weight=10.0, loss="ranking_plus_mse", **sections):
    return pilot_config(**{**sections, "model": {"kind": "direct", "direct_t": 999, "loss": loss, "mse_weight": weight}})


def test_config_and_weight_rules():
    combined, rank = HD.load_pilot_config(COMBINED), HD.load_pilot_config(RANK)
    assert combined.model == HD.PilotModelSection("direct", 999, "ranking_plus_mse", 10.0)
    assert combined.model.method == "direct_combined" and combined.model.ranking and combined.model.combined
    assert rank.model.ranking and not rank.model.combined and combined.comparison.max_recovery_drop == 0.01
    assert dataclasses.replace(combined, model=rank.model) == rank
    for weight, loss in ((0.0, "ranking_plus_mse"), (-1.0, "ranking_plus_mse"), (float("inf"), "ranking_plus_mse"),
                         (1.0, "candidate_ranking"), (1.0, "x0_mse")):
        with pytest.raises(ConfigError):
            config(weight, loss)
    with pytest.raises(ConfigError):
        pilot_config(model={"kind": "diffusion", "direct_t": 999, "loss": "ranking_plus_mse", "mse_weight": 1.0})


def test_combined_loss_is_the_two_existing_losses(setup):  # noqa: F811
    base, train, _, model = setup
    use = [e for e in train if HD.rankable(e)][:6]
    cfg, idx = config(7.0), list(range(6))
    parts = parts_of(model, use, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    total, rank, mse = HD.combined_loss(den, model, use, idx, parts, cfg, base, "cpu")
    assert rank == pytest.approx(float(HD.ranking_loss(den, model, use, idx, parts, cfg, base, "cpu").detach()))
    plain = config(0.0, "x0_mse")
    assert mse == pytest.approx(float(HD.diffusion_loss(den, model, use, idx, parts, plain, base, HD.schedule_of(plain),
                                                        None, None, "cpu").detach()))
    assert float(total.detach()) == pytest.approx(rank + 7 * mse)
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in den.parameters() if p.grad is not None)


def test_history_records_every_part_and_the_total_selects(setup, tmp_path):  # noqa: F811
    base, train, _, model = setup
    cfg = config(5.0, denoiser={"max_epochs": 5, "patience": 5})
    parts = parts_of(model, train, cfg, base)
    _, hist = HD.train_denoiser(model, train, parts, train, parts, "fixed", cfg, base, "cpu", log=QUIET)
    h = hist["history"]
    for x in h:
        assert x["train_loss"] == pytest.approx(x["train_rank_loss"] + 5 * x["train_mse"], rel=1e-5)
        assert x["val_loss"] == x["val_combined_loss"] == pytest.approx(x["val_rank_loss"] + 5 * x["val_mse_rankable"])
        assert x["val_combined_condition"] == pytest.approx(x["val_rank_condition"] + 5 * x["val_identity_rankable"])
        assert "val_recovery_realised" in x
    assert hist["best_epoch"] == int(np.argmin([x["val_combined_loss"] for x in h]))
    assert hist["mse_weight"] == 5 and "val_combined_loss" in hist["epoch_selected_by"]
    ck = tmp_path / "ck.pt"
    for epochs, resume in ((2, False), (5, True)):
        part = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=epochs))
        _, again = HD.train_denoiser(model, train, parts, train, parts, "fixed", part, base, "cpu", log=QUIET,
                                     checkpoint_path=ck, resume=resume)
    assert [x["val_loss"] for x in again["history"]] == pytest.approx([x["val_loss"] for x in h], rel=1e-4)


def test_both_validation_parts_use_the_same_examples(setup):  # noqa: F811
    base, train, val, model = setup
    cfg = config(5.0, denoiser={"max_epochs": 1})
    good = [e for e in val if HD.rankable(e)]
    big = max(good, key=lambda e: len(e.ex.nodes))
    # an example that cannot be ranked (no covered positive) must change only the reported all-example MSE
    odd = dataclasses.replace(big, ex=dataclasses.replace(big.ex, label=np.zeros_like(big.ex.label)))
    tp = parts_of(model, train, cfg, base)
    out = []
    for examples in (good, good + [odd]):
        vp = parts_of(model, examples, cfg, base)
        _, hist = HD.train_denoiser(model, train, tp, examples, vp, "fixed", cfg, base, "cpu", log=QUIET)
        out.append((hist["history"][0], vp))
    (a, vp), (b, _) = out
    for key in ("val_rank_loss", "val_mse_rankable", "val_identity_rankable", "val_combined_loss"):
        assert a[key] == pytest.approx(b[key], rel=1e-5)
    assert a["val_loss_all"] == pytest.approx(a["val_mse_rankable"])                      # every example rankable
    assert b["val_loss_all"] != pytest.approx(b["val_mse_rankable"], rel=1e-4)


def test_fingerprints_see_which_edges_not_only_how_many(setup):  # noqa: F811
    _, _, val, _ = setup
    e = next(x for x in val if HD.rankable(x) and len(x.ex.candidates) >= 3)
    ref = HD.example_fingerprints([e], "validation")[0]
    shuffle = np.random.default_rng(0).permutation(len(e.ex.label))
    same = dataclasses.replace(e, ex=dataclasses.replace(e.ex, candidates=e.ex.candidates[shuffle], label=e.ex.label[shuffle]))
    assert HD.example_fingerprints([same], "validation")[0] == ref                        # order does not matter
    other_removed = dataclasses.replace(e, removed_keys=np.append(e.removed_keys[1:], e.removed_keys[0] + 1))
    other_label = dataclasses.replace(e, ex=dataclasses.replace(e.ex, label=np.roll(np.sort(e.ex.label), 1)))
    other_cand = dataclasses.replace(e, ex=dataclasses.replace(e.ex, candidates=np.vstack(
        [e.ex.candidates[1:], [[0, len(e.ex.nodes) - 1]]])))
    assert len(other_removed.removed_keys) == len(e.removed_keys)
    changed = lambda x: {k for k, v in HD.example_fingerprints([x], "validation")[0].items() if v != ref[k]}  # noqa: E731
    assert changed(other_removed) == {"removed_sha256"}
    assert changed(other_cand) == {"candidates_sha256"}
    if not np.array_equal(other_label.ex.label, e.ex.label):
        assert changed(other_label) == {"candidates_sha256"}


def test_a_large_weight_keeps_the_network_closer_to_the_target(setup):  # noqa: F811
    base, train, _, model = setup
    mse = {}
    for weight in (0.01, 1000.0):
        cfg = config(weight, denoiser={"max_epochs": 25, "patience": 25, "width": 32, "learning_rate": 0.005})
        parts = parts_of(model, train, cfg, base)
        _, hist = HD.train_denoiser(model, train, parts, train, parts, "fixed", cfg, base, "cpu", log=QUIET)
        mse[weight] = hist["history"][-1]["val_loss_all"]
    assert mse[1000.0] < mse[0.01]


def _rows(medium, random, level=0.3, removed=100):
    return [{"window": w, "attack": a, "level": lv, "series": 0, "centre": 1, "m": removed, "realised_hits": h}
            for a, hits in (("medium_degree", medium), ("random", random)) for w, h in enumerate(hits)
            for lv in (level,)]


WEIGHTS = (1.0, 10.0, 100.0)


def _runs():
    ranking = _rows([30, 34], [31, 33])                                                  # 0.32 and 0.32
    return ranking, {1.0: _rows([32, 32], [40, 40]), 10.0: _rows([31, 31], [31, 31]),    # exactly one point lower: passes
                     100.0: _rows([40, 40], [30, 31])}                                   # random 1.5 points lower: fails


def test_weight_selection_rule():
    ranking, runs = _runs()
    out = HD.select_mse_weight(ranking, runs, 0.3, 0.01, WEIGHTS)
    assert out["selected"] == 10.0 and [out["weights"][w]["passes"] for w in WEIGHTS] == [True, True, False]
    assert out["weights"][100.0]["drop"]["random"] == pytest.approx(0.015)
    low = _rows([10, 10], [10, 10])
    assert HD.select_mse_weight(ranking, dict.fromkeys(WEIGHTS, low), 0.3, 0.01, WEIGHTS)["selected"] is None
    other = _rows([0, 0], [0, 0], level=0.1)                                             # only the primary level counts
    more = HD.select_mse_weight(ranking + other, {w: r + other for w, r in runs.items()}, 0.3, 0.01, WEIGHTS)
    assert more["ranking_recovery"] == out["ranking_recovery"] and more["selected"] == 10.0


def test_weight_selection_refuses_incomplete_input():
    ranking, runs = _runs()
    choose = lambda ref, r, **k: HD.select_mse_weight(ref, r, 0.3, 0.01, WEIGHTS, **k)                 # noqa: E731
    with pytest.raises(ValueError, match=r"no run for mse_weight \[100.0\]"):
        choose(ranking, {w: runs[w] for w in (1.0, 10.0)})
    with pytest.raises(ValueError, match="not among the candidates"):
        choose(ranking, {**runs, 5.0: runs[1.0]})
    one = lambda rows: [r for r in rows if r["attack"] == "random"]                                    # noqa: E731
    with pytest.raises(ValueError, match="ranking model: no results for the medium_degree attack at level 0.3"):
        choose(one(ranking), {w: one(r) for w, r in runs.items()})
    nothing = lambda rows: [{**r, "m": 0, "realised_hits": 0} if r["attack"] == "random" else r for r in rows]  # noqa: E731
    with pytest.raises(ValueError, match="no removed citations for the random attack"):
        choose(nothing(ranking), {w: nothing(r) for w, r in runs.items()})
    for bad in (float("nan"), 101, -1):
        broken = [dict(r) for r in runs[10.0]]
        broken[0]["realised_hits"] = bad
        with pytest.raises(ValueError, match="mse_weight 10: invalid counts"):
            choose(ranking, {**runs, 10.0: broken})
    with pytest.raises(ValueError, match="other examples"):
        choose(ranking, {**runs, 1.0: runs[1.0][1:]})
    partial = choose(ranking, {1.0: runs[1.0]}, partial=True)                            # a table, never a selection
    assert partial["weights"][1.0]["passes"] and partial["selected"] is None and partial["partial_check"]
    with pytest.raises(ValueError, match="no results for the medium_degree"):            # both attacks even then
        choose(one(ranking), {1.0: one(runs[1.0])}, partial=True)


def test_scripts_compare_with_both_references_and_choose_the_weight(tmp_path):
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

    def train(conf, name, *more):
        return _run(SCRIPT, ["--config", str(conf), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke",
                             "--run-dir", str(tmp_path / name), "--set", "denoiser.width=16", "--set", "denoiser.layers=2",
                             "--set", "examples.train_max_centres_per_damage=5",
                             "--set", "examples.val_max_centres_per_damage=5", *more])

    for conf, name in ((DIRECT, "mse"), (RANK, "rank")):
        done = train(conf, name)
        assert done.returncode == 0, done.stderr[-3000:]
    refs = ("--reference-run", str(tmp_path / "mse"), "--reference-run", str(tmp_path / "rank"))
    assert "two runs of direct_mse" in train(COMBINED, "no", *refs[:2], *refs[:2]).stderr
    for weight in ("1.0", "10.0", "100.0"):
        done = train(COMBINED, f"w{weight}", *refs, "--set", f"model.mse_weight={weight}")
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
        assert "combined loss (w =" in done.stdout and "[selection] direct_combined|fixed" in done.stdout
    import pandas as pd
    run = tmp_path / "w1.0"
    for name in ("evaluation", "evaluation_holdout"):                        # each reference reproduces its own run
        new = pd.read_csv(run / f"{name}.csv")
        assert new.groupby("method").size().nunique() == 1
        for other, own, here in (("mse", "direct|fixed", "direct_mse|fixed"), ("rank", "direct_rank|fixed", "direct_rank|fixed")):
            old = pd.read_csv(tmp_path / other / f"{name}.csv")
            a, b = old[old.method == own], new[new.method == here]
            assert len(a) and a[["centre", "realised_hits"]].values.tolist() == b[["centre", "realised_hits"]].values.tolist()
    summary = json.loads((run / "summary.json").read_text())
    c = "direct_combined|fixed"
    assert {f"{c} minus {b}" for b in ("encoder", "direct_rank|fixed", "direct_mse|fixed", "adamic_adar", "random")} <= set(
        summary["paired_bootstrap"]["validation"])
    assert set(summary["reference_runs"]) == {"direct_mse", "direct_rank"}
    history = pd.read_csv(run / "history_fixed.csv")
    assert {"train_rank_loss", "train_mse", "val_rank_loss", "val_loss_all", "val_combined_loss"} <= set(history.columns)

    out = tmp_path / "weight.json"
    args = ["--ranking-run", str(tmp_path / "rank"), "--combined-run", str(run), "--combined-run", str(tmp_path / "w100.0"),
            "--combined-run", str(tmp_path / "w10.0"),
            "--output", str(out)]
    (run / "evaluation_holdout.csv").unlink()                                # the choice must not need the extra series
    chosen = _run(SELECT, args)
    assert chosen.returncode == 0 and "SELECTED mse_weight" in chosen.stdout, chosen.stderr[-2000:]
    result = json.loads(out.read_text())
    incomplete = _run(SELECT, args[:6] + args[8:])
    assert incomplete.returncode != 0 and "no run for mse_weight [10.0]" in incomplete.stderr
    small = _run(SELECT, [*args[:6], "--output", str(tmp_path / "small.json"), "--partial"])
    assert small.returncode == 0 and "PARTIAL CHECK" in small.stdout and "SELECTED" not in small.stdout
    assert set(result["weights"]) == {"1.0", "10.0", "100.0"} and result["max_drop"] == 0.01
    for v in result["weights"].values():
        assert set(v["x0_mse"]) == {"medium_degree", "random"}
        assert "fingerprints of removed citations and candidates" in v["same_examples_checked_by"]
    assert "two runs with mse_weight" in _run(SELECT, args[:4] + args[2:]).stderr
    assert "expected the loss candidate_ranking" in _run(SELECT, ["--ranking-run", str(tmp_path / "mse"), *args[2:]]).stderr

    # the same identities and counts, but another removed citation in one example: refused
    import shutil
    prints = pd.read_csv(run / "example_fingerprints.csv")
    assert len(prints) == len(pd.read_csv(run / "communities.csv")) and set(prints["group"]) == {"train", "validation", "holdout"}
    changed = tmp_path / "changed"
    shutil.copytree(run, changed)
    row = prints.index[prints["group"] == "validation"][0]
    prints.loc[row, "removed_sha256"] = "0" * 64
    prints.to_csv(changed / "example_fingerprints.csv", index=False)
    refused = _run(SELECT, [*args[:2], "--combined-run", str(changed), "--output", str(out)])
    assert refused.returncode != 0 and "removed citations or candidates" in refused.stderr
    # a run without the file (older) is still checked by the visible neighbourhoods
    (changed / "example_fingerprints.csv").unlink()
    older = _run(SELECT, [*args[:2], "--combined-run", str(changed), "--output", str(out), "--partial"])
    assert older.returncode == 0 and "fingerprints" not in out.read_text()
    table = pd.read_csv(changed / "communities.csv")
    table.loc[0, "cache_key"] = "0" * 64
    table.to_csv(changed / "communities.csv", index=False)
    assert "visible damaged neighbourhoods" in _run(SELECT, [*args[:2], "--combined-run", str(changed), "--output",
                                                             str(out)]).stderr

    # the ranking model trained with ANOTHER seed: refused as --reference-run, compared after the run
    seeded = train(RANK, "seed", "--set", "denoiser.seed=5")
    assert seeded.returncode == 0, seeded.stderr[-2000:]
    assert "[denoiser] differs" in train(RANK, "no3", "--set", "denoiser.seed=5", *refs[:2]).stderr
    compare = _run(SCRIPT.with_name("hepth_compare_runs.py"), [
        "--run-a", str(tmp_path / "seed"), "--run-b", str(tmp_path / "mse"), "--output", str(out)])
    assert compare.returncode == 0 and "different training seeds" in compare.stdout, compare.stderr[-2000:]
    result = json.loads(out.read_text())
    assert (result["A"]["training_seed"], result["same_training_seed"]) == (5, False)
    # same seed: the comparison between runs = the comparison inside the run
    inside = _run(SCRIPT.with_name("hepth_compare_runs.py"), [
        "--run-a", str(tmp_path / "w100.0"), "--run-b", str(tmp_path / "mse"), "--output", str(out)])
    assert inside.returncode == 0, inside.stderr[-2000:]
    own = json.loads((tmp_path / "w100.0" / "summary.json").read_text())["paired_bootstrap"]
    for group in ("validation", "holdout"):
        assert json.loads(out.read_text())["A_minus_B"][group] == own[group][f"{c} minus direct_mse|fixed"]
