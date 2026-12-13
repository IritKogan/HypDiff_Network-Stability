"""HepTh encoder pilot (hypstab/collection/hepth_encoder.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hypstab.collection import hepth as H
from hypstab.collection import hepth_encoder as HE
from hypstab.collection.repair import structural_scores

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "hypstab" / "hepth.toml"


def synthetic_citations(seed=0, months=24, per_month=25, refs=6) -> H.Citations:
    rng = np.random.default_rng(seed)
    ids, rows = [], []
    for m in range(months):
        year, month = 1995 + m // 12, m % 12 + 1
        for j in range(per_month):
            pid = (year % 100) * 100_000 + month * 1000 + j + 1
            if ids:
                for r in rng.choice(ids, size=min(refs, len(ids)), replace=False):
                    rows.append((pid, int(r)))
            ids.append(pid)
    return H.build_citations(np.array(rows))


def small_config(**encoder):
    import tomllib
    raw = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    raw["encoder"].update({"max_epochs": 2, "patience": 2, "dim": 16, **encoder})
    raw["encoder_training"].update({"train_series_per_combination": 1, "max_centres_per_damage": 6, "val_series": 1,
                                    "holdout_val_series": 1, "val_max_centres_per_damage": 6, "batch_max_nodes": 400,
                                    "train_first_year": 1995})
    raw["split"].update({"train_share": 0.6, "validation_share": 0.2})
    raw["features"]["pe_dim"] = 2
    raw["run"]["device"] = "cpu"
    return H.hepth_config_from_dict(raw)


@pytest.fixture(scope="module")
def setup():
    cit = synthetic_citations()
    config = small_config()
    split = H.chronological_split(cit.month, config.split)
    train, tstats = HE.build_examples(cit, split, config, "train")
    val, vstats = HE.build_examples(cit, split, config, "validation")
    return cit, config, split, train, val, tstats, vstats


def test_examples_are_built_and_counted(setup):
    cit, config, split, train, val, tstats, vstats = setup
    assert tstats["examples"] == len(train) > 0 and vstats["examples"] == len(val) > 0
    assert tstats["covered"] == sum(int((e.ex.label == 1).sum()) for e in train)
    assert tstats["no_covered_positive"] == sum(int((e.ex.label == 1).sum() == 0) for e in train)
    assert {e.level for e in val} == set(config.encoder_training.report_levels)
    assert {e.attack for e in val} == set(config.damage.attacks)
    for e in train + val:                                             # features from the visible neighbourhood
        assert e.features.shape[0] == len(e.ex.nodes)
        assert e.ex.m == len(e.removed_keys)


def test_limited_windows_keep_full_run_seeds(setup):
    cit, config, split, train, val, *_ = setup
    last, _ = HE.build_examples(cit, split, config, "train", limit_windows=1)
    full_last = [e for e in train if e.window == max(x.window for x in train)]
    assert [(e.window, e.series, e.ex.centre) for e in last] == [(e.window, e.series, e.ex.centre) for e in full_last]


def test_loss_ignores_neutral_and_needs_no_positive(setup):
    cit, config, split, train, *_ = setup
    torch.manual_seed(0)
    from hypstab.training.autoencoder import build_autoencoder
    model = build_autoencoder(train[0].features.shape[1], config)
    i = next(j for j, e in enumerate(train) if (e.ex.label == 1).any())
    points, offsets = HE.encode_batch(model, train, [i], config, "cpu")
    base = HE.batch_loss(model, points, offsets, train, [i], "cpu")
    e = train[i]
    label = e.ex.label.copy()
    zero = np.flatnonzero(label == 0)[:3]
    object.__setattr__(e.ex, "label", np.where(np.isin(np.arange(len(label)), zero), -1, label).astype(np.int8))
    changed = HE.batch_loss(model, points, offsets, train, [i], "cpu")
    pos_only = e.ex.candidates[e.ex.label == 1]
    neg_only = e.ex.candidates[e.ex.label == 0]
    lp = model.edge_logits(points, torch.as_tensor(pos_only))
    ln = model.edge_logits(points, torch.as_tensor(neg_only))
    expect = (torch.nn.functional.binary_cross_entropy_with_logits(lp, torch.ones_like(lp))
              + torch.nn.functional.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln)))
    assert torch.allclose(changed, expect)                             # the neutral pairs left the loss
    object.__setattr__(e.ex, "label", label)
    assert torch.isfinite(base)


def test_evaluate_counts_and_random_expectation():
    ex = H.CentreExample(centre=5, nodes=np.array([1, 5, 7, 9, 11]), edges=np.zeros((0, 2), np.int64),
                         centre_local=1, candidates=np.array([[0, 1], [1, 2], [1, 3], [1, 4]]),
                         label=np.array([1, -1, 0, 0], np.int8), m=2, k=2)
    e = HE.Example(0, "random", 0.3, 0, ex, torch.zeros(5, 3), np.array([1 * 100 + 5, 5 * 100 + 99]), 100)
    rows = HE.evaluate([e], [np.array([0.9, 0.8, 0.1, 0.0])], 1, "m")
    assert rows[0]["expected_hits"] == 1 and rows[0]["realised_hits"] == 1 and rows[0]["neutral_added"] == 1
    rand = HE.evaluate([e], [np.zeros(4)], 1, "random")[0]
    assert rand["expected_hits"] == pytest.approx(2 * 1 / 4)            # k * covered / candidates
    table = HE.pe_table(rows, [e])
    assert {r["edge_key"] for r in table} == {105, 599}                 # only removed citations appear
    assert {r["edge_key"]: r["recovered"] for r in table} == {105: 1, 599: 0}


def test_adamic_adar_matches_the_collection_scores(setup):
    cit, config, split, train, *_ = setup
    e = max(train, key=lambda x: len(x.ex.candidates))
    for kind in ("adamic_adar", "common_neighbours"):
        ours = HE.adamic_adar(e.ex, kind)
        ref = structural_scores(e.ex.edges, len(e.ex.nodes), e.ex.candidates, kind)
        assert np.allclose(ours, ref)


def test_training_runs_and_restores_the_best_epoch(setup):
    cit, config, split, train, val, *_ = setup
    model, history = HE.train_encoder(train, val, config, "cpu", log=lambda m: None)
    assert len(history["history"]) == 2
    assert history["train_examples_in_loss"] == sum(int((e.ex.label == 1).any()) for e in train)
    best = max(h["val_recovery_primary"] for h in history["history"])
    assert history["best_val_recovery_primary"] == best
    primary = [e for e in val if e.level == config.encoder_training.primary_level]
    rows = HE.evaluate(primary, HE.model_scores(model, primary, config, "cpu", 400), 1, "encoder")
    assert HE.recovery(rows) == pytest.approx(best)                    # the restored model is the best one


def test_balanced_damage_plan_and_counts(setup):
    cit, config, split, train, val, tstats, vstats = setup
    windows = len(tstats["windows_used"])
    expect = windows * config.encoder_training.train_series_per_combination
    assert tstats["damages_per_attack_level"] == {f"{a}|{l}": expect for a in config.damage.attacks
                                                  for l in config.damage.levels}
    for d in tstats["per_damage"]:
        assert d["sampled_centres"] == min(d["eligible_centres"], config.encoder_training.max_centres_per_damage)


def test_train_first_year_leaves_windows_out(setup):
    cit, config, split, *_ = setup
    import dataclasses
    late = dataclasses.replace(config, encoder_training=dataclasses.replace(config.encoder_training,
                                                                            train_first_year=1996))
    ex, stats = HE.build_examples(cit, split, late, "train")
    assert stats["windows_left_out"] and all(w["start"] < "1996" for w in stats["windows_left_out"])
    assert all(w["start"] >= "1996" for w in stats["windows_used"])
    assert {e.window for e in ex} <= {w["window"] for w in stats["windows_used"]}


def test_resume_gives_the_same_run(setup, tmp_path):
    cit, config, split, train, val, *_ = setup
    import dataclasses
    four = dataclasses.replace(config, encoder=dataclasses.replace(config.encoder, max_epochs=4, patience=10))
    two = dataclasses.replace(config, encoder=dataclasses.replace(config.encoder, max_epochs=2, patience=10))
    straight, h_straight = HE.train_encoder(train, val, four, "cpu", log=lambda m: None)
    ckpt = tmp_path / "checkpoint.pt"
    HE.train_encoder(train, val, two, "cpu", log=lambda m: None, checkpoint_path=ckpt)       # "interrupted"
    resumed, h_resumed = HE.train_encoder(train, val, four, "cpu", log=lambda m: None, checkpoint_path=ckpt,
                                          resume=True)
    assert [h["train_loss"] for h in h_straight["history"]] == [h["train_loss"] for h in h_resumed["history"]]
    assert h_straight["best_epoch"] == h_resumed["best_epoch"]
    for a, b in zip(straight.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)


def test_training_levels_are_nested_inside_a_series(setup):
    cit, config, split, train, val, tstats, vstats = setup
    by = {}
    for d in tstats["per_damage"]:
        by.setdefault((d["window"], d["attack"], d["series"]), set()).add(d["level"])
    assert all(levels == set(config.damage.levels) for levels in by.values())   # every level in every series
    wi = tstats["windows_used"][0]["window"]
    start = H.window_starts(split, "train", config.window.months)[wi]
    window = H.build_window(cit, start, min(start + config.window.months - 1, split.train_end))
    for attack in config.damage.attacks:
        order = H.damage_order(window, attack, config.damage, wi, 0)[0]
        masks = [H.removed_mask(window, order, lv) for lv in config.damage.levels]
        assert all((masks[i] <= masks[i + 1]).all() for i in range(len(masks) - 1))
        for e in train:                    # the examples carry exactly these removed citations
            if e.window == wi and e.attack == attack:
                mask = masks[list(config.damage.levels).index(e.level)]
                own = window.target_keys[mask & (window.target_owner == e.ex.centre)]
                assert np.array_equal(np.sort(own), np.sort(e.removed_keys))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (run on the GPU laptop)")
def test_resume_on_cuda(setup, tmp_path):
    cit, config, split, train, val, *_ = setup
    import dataclasses
    four = dataclasses.replace(config, encoder=dataclasses.replace(config.encoder, max_epochs=4, patience=10))
    two = dataclasses.replace(config, encoder=dataclasses.replace(config.encoder, max_epochs=2, patience=10))
    ckpt = tmp_path / "checkpoint.pt"
    _, h_straight = HE.train_encoder(train, val, four, "cuda", log=lambda m: None)
    HE.train_encoder(train, val, two, "cuda", log=lambda m: None, checkpoint_path=ckpt)
    _, h_resumed = HE.train_encoder(train, val, four, "cuda", log=lambda m: None, checkpoint_path=ckpt, resume=True)
    assert len(h_resumed["history"]) == len(h_straight["history"])
    # CUDA kernels are not bit-reproducible (project notes): compare losses closely, not exactly
    assert np.allclose([h["train_loss"] for h in h_straight["history"]],
                       [h["train_loss"] for h in h_resumed["history"]], rtol=1e-3)


def test_holdout_series_are_new_damages(setup):
    cit, config, split, train, val, *_ = setup
    hold, stats = HE.build_examples(cit, split, config, "validation", holdout=True)
    et = config.encoder_training
    assert {e.series for e in val} == set(range(et.val_series))
    assert {e.series for e in hold} == set(range(et.val_series, et.val_series + et.holdout_val_series))
    with pytest.raises(ValueError):
        HE.build_examples(cit, split, config, "train", holdout=True)
