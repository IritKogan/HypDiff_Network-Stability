"""HepTh direct model trained with the candidate ranking loss (model.loss = "candidate_ranking")."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from hypstab.collection import hepth_diffusion as HD
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError

from tests.hypstab_tests.test_hepth_diffusion import PILOT, SCRIPT, _run, parts_of, pilot_config, setup  # noqa: F401
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

DIRECT, RANK = PILOT.with_name("hepth_direct.toml"), PILOT.with_name("hepth_direct_rank.toml")
MODEL = {"kind": "direct", "direct_t": 999, "loss": "candidate_ranking", "mse_weight": 0.0}
QUIET = lambda m: None                                                          # noqa: E731


def rank_config(**sections):
    return pilot_config(**{**sections, "model": MODEL})


def with_label(e, label):
    return dataclasses.replace(e, ex=dataclasses.replace(e.ex, label=np.asarray(label, dtype=e.ex.label.dtype)))


def test_config_differs_from_the_mse_model_only_in_the_loss_and_the_train_evaluation():
    rank, mse = HD.load_pilot_config(RANK), HD.load_pilot_config(DIRECT)
    assert rank.model.ranking and rank.model.method == "direct_rank" and mse.model.method == "direct"
    assert rank.examples.evaluate_train and not mse.examples.evaluate_train
    assert dataclasses.replace(rank, model=mse.model, examples=mse.examples) == mse
    with pytest.raises(ConfigError):
        pilot_config(model={**MODEL, "kind": "diffusion"})
    with pytest.raises(ConfigError):
        pilot_config(model={**MODEL, "loss": "other"})
    with pytest.raises(ConfigError):
        pilot_config(examples={"evaluate_train": True})


def test_formula_by_hand():
    # positives 1 and 0, one negative 0: [log(e + 1) - 1 + log 2] / 2; the other positive is NOT a competitor
    loss = HD.example_ranking_loss(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), np.array([1, 1, 0]))
    assert float(loss) == pytest.approx((math.log(math.e + 1) - 1 + math.log(2)) / 2) == pytest.approx(0.50320, abs=1e-5)
    # one positive 0 against negatives 0, 0: log 3
    three = HD.example_ranking_loss(torch.zeros(3, dtype=torch.float64), np.array([0, 1, 0]))
    assert float(three) == pytest.approx(math.log(3))


def test_neutral_pairs_do_not_matter_and_gradients_have_the_right_sign():
    s = torch.tensor([0.5, -1.0, 0.2, 9.0], dtype=torch.float64, requires_grad=True)
    loss = HD.example_ranking_loss(s, np.array([1, 0, 0, -1]))
    loss.backward()
    assert s.grad[0] < 0 and s.grad[1] > 0 and s.grad[2] > s.grad[1]          # the top wrong pair is pushed hardest
    assert s.grad[3] == 0
    assert float(loss.detach()) == pytest.approx(float(HD.example_ranking_loss(s.detach()[:3], np.array([1, 0, 0]))))


def test_a_positive_never_pushes_another_positive_down():
    s = torch.tensor([3.0, -3.0, -50.0], dtype=torch.float64, requires_grad=True)
    HD.example_ranking_loss(s, np.array([1, 1, 0])).backward()
    assert s.grad[0] <= 0 and s.grad[1] <= 0


def test_edge_cases_are_counted_and_refused(setup):  # noqa: F811
    _, train, _, _ = setup
    e = next(x for x in train if HD.rankable(x) and len(x.ex.label) >= 3)
    n = len(e.ex.label)
    only_neg, only_pos = with_label(e, np.zeros(n)), with_label(e, np.ones(n))
    neutral = with_label(e, np.full(n, -1))
    empty = dataclasses.replace(e, ex=dataclasses.replace(e.ex, label=e.ex.label[:0], candidates=e.ex.candidates[:0]))
    assert HD.ranking_exclusions([e, only_neg, only_pos, neutral, empty]) == {
        "used": 1, "without_candidates": 1, "without_covered_positive": 2, "without_negative": 1}
    assert [HD.rankable(x) for x in (e, only_neg, only_pos, neutral, empty)] == [True] + [False] * 4
    for label in (np.zeros(3), np.ones(3), np.full(3, -1)):
        with pytest.raises(ValueError):
            HD.example_ranking_loss(torch.zeros(3), label)


def test_batch_loss_is_the_mean_over_neighbourhoods(setup):  # noqa: F811
    base, train, _, model = setup
    cfg = rank_config()
    use = [e for e in train if HD.rankable(e)]
    parts = parts_of(model, use, cfg, base)
    den = HD.build_denoiser(base.encoder.dim, cfg)
    torch.nn.init.normal_(den.output.weight, std=0.1)
    idx = sorted(range(len(use)), key=lambda i: len(use[i].ex.label))
    idx = [idx[0], idx[-1]]                                                  # very different candidate counts
    scores, _ = HD.direct_scores(den, model, use, parts, cfg, base, "cpu")
    by_hand = []
    for i in idx:
        label, s = use[i].ex.label, scores[i]
        by_hand.append(np.mean([math.log(math.exp(p) + np.exp(s[label == 0]).sum()) - p for p in s[label == 1]]))
    loss = HD.ranking_loss(den, model, use, idx, parts, cfg, base, "cpu")
    assert float(loss) == pytest.approx(np.mean(by_hand), rel=1e-4)


def test_ranking_training_never_computes_the_target(setup, monkeypatch):  # noqa: F811
    base, train, _, model = setup
    cfg = rank_config()
    use = [e for e in train if HD.rankable(e)][:3]
    parts = parts_of(model, use, cfg, base)
    real = HD.encode_examples

    def visible_only(*args, with_removed=False, **kwargs):
        assert not with_removed
        return real(*args, with_removed=with_removed, **kwargs)

    monkeypatch.setattr(HD, "encode_examples", visible_only)
    HD.ranking_loss(HD.build_denoiser(base.encoder.dim, cfg), model, use, [0, 1, 2], parts, cfg, base, "cpu").backward()


def test_training_lowers_the_ranking_loss_selects_by_it_and_resumes(setup, tmp_path):  # noqa: F811
    base, train, _, model = setup
    cfg = rank_config(denoiser={"max_epochs": 30, "patience": 30, "width": 32, "learning_rate": 0.005})
    tp = parts_of(model, train, cfg, base)
    den, hist = HD.train_denoiser(model, train, tp, train, tp, "fixed", cfg, base, "cpu", log=QUIET)
    h = hist["history"]
    losses = [x["val_rank_loss"] for x in h]
    assert min(losses) < 0.9 * h[0]["val_rank_condition"]                    # fitted on its own validation set
    assert hist["best_epoch"] == int(np.argmin(losses)) and hist["best_val_loss"] == min(losses)
    assert all(x["val_loss"] == x["val_rank_loss"] for x in h) and "val_loss_all" in h[0]      # MSE only reported
    assert hist["loss"] == "candidate_ranking" and "val_rank_loss" in hist["epoch_selected_by"]
    counts = hist["ranking_examples"]["train"]
    assert sum(counts.values()) == len(train) and counts["used"] == hist["train_examples_used"]
    assert HD.ranking_metrics(den, model, train, tp, cfg, base, "cpu")["val_rank_loss"] == pytest.approx(min(losses))
    ck = tmp_path / "ck.pt"
    for epochs, resume in ((3, False), (5, True)):
        part = dataclasses.replace(cfg, denoiser=dataclasses.replace(cfg.denoiser, max_epochs=epochs))
        _, again = HD.train_denoiser(model, train, tp, train, tp, "fixed", part, base, "cpu", log=QUIET,
                                     checkpoint_path=ck, resume=resume)
    assert [x["val_loss"] for x in again["history"]] == pytest.approx(losses[:5], rel=1e-3)


def test_untrained_ranking_loss_equals_the_encoders(setup):  # noqa: F811
    base, _, val, model = setup
    cfg = rank_config()
    m = HD.ranking_metrics(HD.build_denoiser(base.encoder.dim, cfg), model, val, parts_of(model, val, cfg, base), cfg,
                           base, "cpu")
    assert m["val_rank_loss"] == pytest.approx(m["val_rank_condition"], rel=1e-3)
    rows = HE.evaluate(val, HE.model_scores(model, val, base, "cpu", 400), base.encoder_training.tie_seed, "encoder")
    assert m["val_recovery_expected"] == pytest.approx(HE.recovery(rows), abs=0.02)


def test_script_compares_with_the_mse_run_on_the_same_examples(tmp_path):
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

    def args(config, run, *more):
        return ["--config", str(config), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke",
                "--run-dir", str(run), "--set", "denoiser.width=16", "--set", "denoiser.layers=2",
                "--set", "examples.train_max_centres_per_damage=5", "--set", "examples.val_max_centres_per_damage=5",
                *more]

    mse, rank = tmp_path / "mse", tmp_path / "rank"
    first = _run(SCRIPT, args(DIRECT, mse))
    assert first.returncode == 0, first.stderr[-3000:]
    # a run saved before model.loss / examples.evaluate_train existed (e4ad29f) is accepted
    saved = (mse / "config_diffusion.toml").read_text()
    (mse / "config_diffusion.toml").write_text("\n".join(
        line for line in saved.splitlines() if not line.startswith(("loss =", "mse_weight =", "max_recovery_drop =",
                                                                  "mse_weight_candidates =", "evaluate_train ="))))
    ref = ("--reference-run", str(mse))
    refused = _run(SCRIPT, args(RANK, tmp_path / "no", *ref, "--set", "denoiser.layers=3"))
    assert refused.returncode != 0 and "[denoiser] differs" in refused.stderr
    assert "needs model.loss" in _run(SCRIPT, args(DIRECT, tmp_path / "no2", *ref)).stderr
    done = _run(SCRIPT, args(RANK, rank, *ref))
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    assert "ranking loss train" in done.stdout and "[selection] direct_rank|fixed" in done.stdout
    import pandas as pd
    for name in ("evaluation", "evaluation_holdout"):                        # the MSE network reproduces its own run
        old, new = pd.read_csv(mse / f"{name}.csv"), pd.read_csv(rank / f"{name}.csv")
        assert {"direct_rank|fixed", "direct_mse|fixed", "encoder", "adamic_adar"} <= set(new["method"])
        assert new.groupby("method").size().nunique() == 1
        a, b = old[old.method == "direct|fixed"], new[new.method == "direct_mse|fixed"]
        assert a["centre"].tolist() == b["centre"].tolist() and a["realised_hits"].tolist() == b["realised_hits"].tolist()
    train = pd.read_csv(rank / "evaluation_train.csv")
    assert {"direct_rank|fixed", "direct_mse|fixed", "encoder", "adamic_adar", "oracle_target"} <= set(train["method"])
    assert not (mse / "evaluation_train.csv").exists()
    summary = json.loads((rank / "summary.json").read_text())
    r, m = "direct_rank|fixed", "direct_mse|fixed"
    for group in ("validation", "holdout", "train"):
        assert {f"{r} minus encoder", f"{r} minus {m}", f"{r} minus adamic_adar", f"{m} minus adamic_adar",
                f"{m} minus encoder"} <= set(summary["paired_bootstrap"][group])
    assert summary["reference_runs"]["direct_mse"]["commit"] and summary["results_train"]
    assert set(summary["training"]["fixed"]["ranking_examples"]["train"]) == {
        "used", "without_candidates", "without_covered_positive", "without_negative"}
    (rank / "summary.json").unlink()
    assert "--reference-run differs" in _run(SCRIPT, args(RANK, rank, "--resume")).stderr
    again = _run(SCRIPT, args(RANK, rank, *ref, "--resume"))
    assert again.returncode == 0, again.stderr[-3000:]
    assert json.loads((rank / "summary.json").read_text())["paired_bootstrap"] == summary["paired_bootstrap"]
